"""
control_eval.py - final checks on the FROZEN win-probability controls (CS2 and Valorant).

First export each game's design matrix (frozen control + comparison covariates):
    python logit_v4.py data --export        -> out/cs2_design.parquet + .json
    python valorant_v4.py data --export     -> out/valorant_design.parquet + .json
Then:
    python control_eval.py cs2
    python control_eval.py valorant
    python control_eval.py valorant --xgb-minutes 30 --boot 1000   (defaults)

Everything uses 5-fold CV grouped by MATCH (same folds as the v4 scripts), scaler fitted
on each training fold, and out-of-fold predictions only.

  1. Calibration: reliability diagram (10 equal-count bins of out-of-fold WP, observed win
     rate with 95% Wilson intervals), Brier score, log loss, calibration slope/intercept
     (logistic regression of y on logit(WP), errors clustered by match).
  2. Learning curve: train on 10/25/50/75/100% of each fold's training MATCHES (5 random
     draws each), always test on the same held-out fold.
  3. Tuned XGBoost on the same frozen features: random search over depth, learning rate,
     min_child_weight, subsampling; number of trees by early stopping on 10% of each fold's
     training matches. Config chosen by out-of-fold log loss (slightly optimistic, see note).
  4. Match bootstrap (resample matches, 1,000 reps): difference vs the control in log loss
     and accuracy, with 95% percentile intervals, for the comparison models.

Outputs (out/): {game}_calibration.png/_bins.csv, {game}_learning_curve.png/.csv,
{game}_xgb_search.csv, {game}_bootstrap.csv, {game}_oof.parquet, {game}_eval_summary.txt
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

OUT = "out"
BLUE, GREY, INK, MUTED = "#2a78d6", "#b8b7b1", "#2b2a27", "#6f6e69"


# =============================================================================
# Export (called from the v4 scripts)
# =============================================================================
def export_design(game, Xdf, col_idx, control, variants, y, match, map_uid, def_team, half, rnd):
    os.makedirs(OUT, exist_ok=True)
    X = pd.DataFrame(np.nan_to_num(Xdf.values.astype(float)), columns=[f"x{i}" for i in range(Xdf.shape[1])])
    meta = pd.DataFrame({"_y": np.asarray(y).astype(int), "_match": np.asarray(match).astype(str),
                         "_map": np.asarray(map_uid).astype(str), "_def_team": np.asarray(def_team).astype(str),
                         "_half": np.asarray(half).astype(int), "_rnd": np.asarray(rnd).astype(int)})
    pd.concat([meta, X], axis=1).to_parquet(f"{OUT}/{game}_design.parquet", index=False)
    spec = {"col_names": list(map(str, Xdf.columns)), "col_idx": {k: list(map(int, v)) for k, v in col_idx.items()},
            "control": control, "variants": variants}
    with open(f"{OUT}/{game}_design.json", "w") as f:
        json.dump(spec, f, indent=1)
    print(f"Saved {OUT}/{game}_design.parquet ({len(meta):,} rounds, {X.shape[1]} columns) and {game}_design.json")


# =============================================================================
# Evaluation
# =============================================================================
def main():
    warnings.filterwarnings("ignore")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import statsmodels.api as sm
    from joblib import Parallel, delayed
    from scipy.special import logit
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit
    from sklearn.preprocessing import StandardScaler
    from oracle import team_on_map_oof

    args = sys.argv[1:]
    game = args[0] if args and not args[0].startswith("--") else "valorant"
    opt = lambda k, d: type(d)(args[args.index(k) + 1]) if k in args else d
    XGB_MIN, N_BOOT, SEED = opt("--xgb-minutes", 30.0), opt("--boot", 1000), 0
    skip = set(opt("--skip", "").split(","))
    label = {"cs2": "CS2", "valorant": "Valorant"}[game]

    d = pd.read_parquet(f"{OUT}/{game}_design.parquet")
    spec = json.load(open(f"{OUT}/{game}_design.json"))
    y, match = d["_y"].values, d["_match"].values
    Xall = d[[c for c in d.columns if c.startswith("x")]].values
    cols = lambda names: [i for n in names for i in spec["col_idx"][n]]
    ctrl = cols(spec["control"])
    folds = list(GroupKFold(n_splits=5).split(Xall, y, groups=match))
    print(f"{label}: {len(y):,} rounds, {pd.unique(match).size:,} matches; control = {' + '.join(spec['control'])} "
          f"({len(ctrl)} columns)\n")
    log = []
    def say(s=""):
        print(s); log.append(s)

    def fit_lr(Xtr, ytr):
        sc = StandardScaler().fit(Xtr)
        m = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), ytr)
        return lambda X: m.predict_proba(sc.transform(X))[:, 1]

    def oof_lr(idx):
        p = np.zeros(len(y))
        for tr, te in folds:
            p[te] = fit_lr(Xall[np.ix_(tr, idx)], y[tr])(Xall[np.ix_(te, idx)])
        return p

    def metrics(p, yy=y):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return {"accuracy": accuracy_score(yy, p > 0.5), "AUC": roc_auc_score(yy, p),
                "log loss": log_loss(yy, p), "Brier": np.mean((p - yy) ** 2)}

    preds = {"control": oof_lr(ctrl)}
    for name, names in spec["variants"].items():
        preds[name] = oof_lr(cols(names))

    # -------------------------------------------------------------------------
    # 1. Calibration
    # -------------------------------------------------------------------------
    p = np.clip(preds["control"], 1e-6, 1 - 1e-6)
    m = metrics(p)
    bins = pd.qcut(p, 10, labels=False, duplicates="drop")
    t = pd.DataFrame({"p": p, "y": y, "bin": bins}).groupby("bin").agg(
        n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean"), lo_p=("p", "min"), hi_p=("p", "max"))
    z = 1.96
    ph, n = t["observed"], t["n"]
    centre = (ph + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half_w = z * np.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    t["ci_lo"], t["ci_hi"] = centre - half_w, centre + half_w
    t["obs_minus_pred"] = t["observed"] - t["mean_pred"]
    t.to_csv(f"{OUT}/{game}_calibration_bins.csv")
    g = pd.factorize(match)[0]
    cal = sm.Logit(y, sm.add_constant(logit(p))).fit(disp=0, cov_type="cluster", cov_kwds={"groups": g})
    (a, b), ci = cal.params, cal.conf_int(0.05)
    say(f"=== 1. CALIBRATION ({label}, out-of-fold control) ===")
    say(f"accuracy {m['accuracy'] * 100:.2f}%  AUC {m['AUC']:.4f}  log loss {m['log loss']:.4f}  Brier {m['Brier']:.4f}")
    say(f"calibration intercept {a:+.4f} [{ci[0, 0]:+.4f}, {ci[0, 1]:+.4f}]   (ideal 0)")
    say(f"calibration slope     {b:.4f} [{ci[1, 0]:.4f}, {ci[1, 1]:.4f}]   (ideal 1; <1 = too extreme, >1 = too timid)")
    say(f"largest bin gap |observed - predicted|: {t['obs_minus_pred'].abs().max() * 100:.2f} points; "
        f"bins whose 95% CI misses the diagonal: {int(((t['ci_lo'] > t['mean_pred']) | (t['ci_hi'] < t['mean_pred'])).sum())}/10")
    say(t[["n", "mean_pred", "observed", "ci_lo", "ci_hi"]].round(4).to_string())

    fig, (ax, ah) = plt.subplots(2, 1, figsize=(5.6, 6.4), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--", zorder=1)
    ax.errorbar(t["mean_pred"], t["observed"], yerr=[t["observed"] - t["ci_lo"], t["ci_hi"] - t["observed"]],
                fmt="o", ms=6, color=BLUE, ecolor=BLUE, elinewidth=1.5, capsize=0, mec="white", mew=1.5, zorder=3)
    ax.set_ylabel("Observed win rate", color=INK)
    ax.set_title(f"{label} control: calibration (out-of-fold)", loc="left", fontweight="bold", color=INK)
    ax.text(0.03, 0.95, f"slope {b:.3f}, intercept {a:+.3f}\nBrier {m['Brier']:.4f}, log loss {m['log loss']:.4f}",
            transform=ax.transAxes, va="top", fontsize=9, color=MUTED)
    ah.hist(p, bins=50, range=(0, 1), color=BLUE, alpha=0.8, edgecolor="white", linewidth=0.5)
    ah.set_xlabel("Predicted win probability (defender / CT)", color=INK); ah.set_ylabel("Rounds", color=INK)
    for a_ in (ax, ah):
        a_.spines[["top", "right"]].set_visible(False); a_.grid(alpha=0.25); a_.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    fig.text(0.01, 0.005, "Dots: 10 equal-count bins; bars: 95% Wilson intervals; dashed: perfect calibration.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1)); fig.savefig(f"{OUT}/{game}_calibration.png", dpi=200); plt.close(fig)

    # -------------------------------------------------------------------------
    # 2. Learning curve
    # -------------------------------------------------------------------------
    if "lc" not in skip:
        FRACS, REPS = [0.10, 0.25, 0.50, 0.75, 1.00], 5

        def one(fi, frac, rep):
            tr, te = folds[fi]
            mt = match[tr]
            um = pd.unique(mt)
            rng = np.random.default_rng(1000 * fi + 10 * rep + int(frac * 100))
            keep = set(rng.choice(um, size=max(1, int(round(frac * len(um)))), replace=False)) if frac < 1 else set(um)
            sub = tr[np.isin(mt, list(keep))]
            pr = np.clip(fit_lr(Xall[np.ix_(sub, ctrl)], y[sub])(Xall[np.ix_(te, ctrl)]), 1e-6, 1 - 1e-6)
            return {"frac": frac, "rep": rep, "fold": fi, "train_rounds": len(sub), "train_matches": len(keep),
                    "accuracy": accuracy_score(y[te], pr > 0.5), "log loss": log_loss(y[te], pr)}

        jobs = [(fi, f, r) for fi in range(5) for f in FRACS for r in range(REPS if f < 1 else 1)]
        lc = pd.DataFrame(Parallel(n_jobs=4)(delayed(one)(*j) for j in jobs))
        lc.to_csv(f"{OUT}/{game}_learning_curve.csv", index=False)
        per_rep = lc.groupby(["frac", "rep"]).agg(accuracy=("accuracy", "mean"), ll=("log loss", "mean"),
                                                  rounds=("train_rounds", "mean"), matches=("train_matches", "mean"))
        s = per_rep.groupby("frac").agg(acc=("accuracy", "mean"), acc_sd=("accuracy", "std"), ll=("ll", "mean"),
                                        ll_sd=("ll", "std"), rounds=("rounds", "mean"), matches=("matches", "mean"))
        say(f"\n=== 2. LEARNING CURVE ({label}; mean over 5 folds, sd over {REPS} draws of matches) ===")
        say(s.assign(acc=s["acc"] * 100, acc_sd=s["acc_sd"] * 100).round(4).to_string())
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
        xs = s.index * 100
        for a_, col, sd, ttl, scale in [(a1, "acc", "acc_sd", "Held-out accuracy (%)", 100),
                                        (a2, "ll", "ll_sd", "Held-out log loss (lower is better)", 1)]:
            a_.errorbar(xs, s[col] * scale, yerr=s[sd].fillna(0) * scale, color=BLUE, lw=2, marker="o", ms=6,
                        mec="white", mew=1.5, capsize=0, elinewidth=1.5)
            a_.set_title(ttl, loc="left", fontweight="bold", color=INK)
            a_.set_xlabel("Share of training matches used (%)", color=INK)
            a_.set_xticks(xs); a_.spines[["top", "right"]].set_visible(False); a_.grid(alpha=0.25)
        fig.suptitle(f"{label} control: learning curve", x=0.01, ha="left", fontweight="bold", color=INK)
        fig.text(0.01, 0.01, f"100% = about {s['matches'].iloc[-1]:,.0f} matches / {s['rounds'].iloc[-1]:,.0f} rounds "
                 f"per fold. Bars: sd over {REPS} random draws of matches.", fontsize=7.5, color=MUTED)
        fig.tight_layout(rect=(0, 0.04, 1, 0.95)); fig.savefig(f"{OUT}/{game}_learning_curve.png", dpi=200); plt.close(fig)

    # -------------------------------------------------------------------------
    # 3. Tuned XGBoost on the frozen features
    # -------------------------------------------------------------------------
    if "xgb" not in skip:
        from xgboost import XGBClassifier
        try:
            XGBClassifier(n_estimators=2, device="cuda", tree_method="hist").fit(Xall[:200, ctrl], y[:200])
            device = "cuda"
        except Exception:
            device = "cpu"
        inner = []
        for tr, te in folds:
            a_, b_ = next(GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=SEED).split(tr, groups=match[tr]))
            inner.append((tr[a_], tr[b_], te))
        rng = np.random.default_rng(SEED)
        grid = dict(max_depth=[2, 3, 4, 5, 6], learning_rate=[0.02, 0.05, 0.1], min_child_weight=[1, 5, 20, 50, 100],
                    subsample=[0.7, 0.85, 1.0], colsample_bytree=[0.6, 0.8, 1.0], reg_lambda=[1.0, 5.0, 20.0])
        configs = [{"max_depth": 3, "learning_rate": 0.05, "min_child_weight": 1, "subsample": 0.8,
                    "colsample_bytree": 0.8, "reg_lambda": 1.0}]          # the v4 default first
        seen = set()
        while len(configs) < 200:
            c = {k: v[rng.integers(len(v))] for k, v in grid.items()}
            if (key := tuple(c.values())) not in seen:
                seen.add(key); configs.append(c)
        rows, best_p, t0 = [], None, time.time()
        say(f"\n=== 3. TUNED XGBOOST ({label}, device {device}, budget {XGB_MIN:.0f} min) ===")
        for ci_, c in enumerate(configs):
            if time.time() - t0 > XGB_MIN * 60:
                break
            p_ = np.zeros(len(y)); trees = []
            for tr, va, te in inner:
                mdl = XGBClassifier(n_estimators=4000, early_stopping_rounds=100, eval_metric="logloss",
                                    tree_method="hist", device=device, random_state=SEED, **c)
                mdl.fit(Xall[np.ix_(tr, ctrl)], y[tr], eval_set=[(Xall[np.ix_(va, ctrl)], y[va])], verbose=False)
                p_[te] = mdl.predict_proba(Xall[np.ix_(te, ctrl)])[:, 1]; trees.append(mdl.best_iteration + 1)
            r = {**c, "trees (mean)": np.mean(trees), **metrics(p_)}
            rows.append(r)
            if best_p is None or r["log loss"] < min(x["log loss"] for x in rows[:-1]):
                best_p = p_
            if (ci_ + 1) % 5 == 0:
                print(f"  {ci_ + 1} configs, best log loss so far {min(x['log loss'] for x in rows):.4f}, "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
        xs_ = pd.DataFrame(rows).sort_values("log loss")
        xs_.to_csv(f"{OUT}/{game}_xgb_search.csv", index=False)
        preds["tuned XGBoost"] = best_p
        say(f"{len(rows)} configs tried in {(time.time() - t0) / 60:.1f} min. Top 5 by out-of-fold log loss:")
        say(xs_.head(5).round(4).to_string(index=False))
        say("Note: the config is picked on the same out-of-fold predictions it is scored on, so the tuned "
            "XGBoost number is slightly optimistic (favours XGBoost).")

    # -------------------------------------------------------------------------
    # 4. Oracle (team on map) and match bootstrap
    # -------------------------------------------------------------------------
    if "oracle" not in skip:
        print("\nFitting oracle (team on map, round-level CV, C=0.03)...", flush=True)
        preds["oracle: team on map"] = team_on_map_oof(Xall[:, ctrl], y, d["_map"], d["_def_team"])
    pd.DataFrame({k: v for k, v in preds.items()}).assign(y=y, match=match, map=d["_map"].values,
                                                          rnd=d["_rnd"].values).to_parquet(f"{OUT}/{game}_oof.parquet")

    codes = pd.factorize(match)[0]
    nm = codes.max() + 1
    nr = np.bincount(codes, minlength=nm).astype(float)
    def per_match(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        return np.bincount(codes, ll, nm), np.bincount(codes, ((p > 0.5) == y).astype(float), nm)
    base_ll, base_acc = per_match(preds["control"])
    rng = np.random.default_rng(SEED)
    W = np.stack([np.bincount(rng.integers(0, nm, nm), minlength=nm) for _ in range(N_BOOT)]).astype(float)
    Wn = W @ nr
    rows = []
    for name, p_ in preds.items():
        if name == "control":
            continue
        ll_, acc_ = per_match(p_)
        dll, dacc = (ll_ - base_ll), (acc_ - base_acc)
        bll, bacc = (W @ dll) / Wn, (W @ dacc) / Wn
        rows.append({"model": name, "log loss": metrics(p_)["log loss"], "accuracy %": metrics(p_)["accuracy"] * 100,
                     "d log loss": dll.sum() / nr.sum(), "d LL lo": np.percentile(bll, 2.5), "d LL hi": np.percentile(bll, 97.5),
                     "d acc (pts)": dacc.sum() / nr.sum() * 100, "d acc lo": np.percentile(bacc, 2.5) * 100,
                     "d acc hi": np.percentile(bacc, 97.5) * 100})
    bt = pd.DataFrame(rows)
    bt.to_csv(f"{OUT}/{game}_bootstrap.csv", index=False)
    mc = metrics(preds["control"])
    say(f"\n=== 4. MATCH BOOTSTRAP ({label}, {N_BOOT:,} reps; difference = model minus control) ===")
    say(f"control: log loss {mc['log loss']:.4f}, accuracy {mc['accuracy'] * 100:.2f}%")
    say("negative d log loss = better than the control; 95% percentile intervals")
    say(bt.round(4).to_string(index=False))

    with open(f"{OUT}/{game}_eval_summary.txt", "w") as f:
        f.write("\n".join(log) + "\n")
    print(f"\nSaved {OUT}/{game}_calibration.png/_bins.csv, _learning_curve.png/.csv, _xgb_search.csv, "
          f"_bootstrap.csv, _oof.parquet, _eval_summary.txt")


if __name__ == "__main__":
    main()
