"""Version 4: best subset selection for the CS2 win-probability model.

Plan from the Nov 2 meeting:
  - Forward selection adds covariates one at a time, so it can miss combinations that work
    well together. Instead, test EVERY subset of covariates (best subset selection), so the
    order covariates are added in doesn't matter.
  - Look at subsets of 4 up to 10 covariates and find the best one at each size.
  - Expect diminishing returns; use the results to judge whether this dataset is good enough.

Candidates: the economy and skill covariates from v3 plus four new ones (round in half,
biggest single buy, typical player buy, typical money left). Score difference and loss
streaks are left out because they are built from earlier round results (momentum);
add --with-state to include them anyway.

Every subset is scored with 5-fold cross-validation grouped by MATCH (so maps of the same
series never sit on both sides of a split), using logistic regression. Accuracy, AUC and
log loss are averages over the 5 folds. Subsets are ranked by log loss first: it rewards
well-calibrated probabilities, which the momentum test depends on.

Changes from the previous version (same as valorant_v4.py):
  - CV folds grouped by match instead of map (uses a match ID column from full_maps.parquet
    if there is one, otherwise match date + the two teams)
  - subsets ranked by log loss (plus AUC and accuracy), fold-to-fold log loss sd reported
  - chart shows best log loss and best AUC by size
  - other models (--models) run on the top subsets by log loss

Run:  python logit_v4.py data                  (sizes 4-10, about 3,800 subsets)
      python logit_v4.py data --min 1 --max 10 (also sizes 1-3)
      python logit_v4.py data --with-state     (add score difference and loss streaks)

Other model types (optional, after the logistic regression search):
      python logit_v4.py data --models rf,xgb --gpu            (top 10 subsets per size, on the GPU)
      python logit_v4.py data --models rf,xgb --gpu --top 25   (top 25 per size)
      python logit_v4.py data --models rf,xgb --gpu --top all  (every subset: many hours)
  rf  = random forest (XGBoost's random-forest mode, so it can use the GPU)
  xgb = XGBoost gradient boosting
  --gpu needs an NVIDIA GPU; leave it off to run on the CPU.
"""
import itertools
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
args = sys.argv[1:]
VALUE_FLAGS = {"--min", "--max", "--models", "--top"}
DATA = next((a for i, a in enumerate(args) if not a.startswith("--") and (i == 0 or args[i - 1] not in VALUE_FLAGS)), "data")
def opt(name, default):
    return int(args[args.index(name) + 1]) if name in args else default
MIN_K, MAX_K = opt("--min", 4), opt("--max", 10)
WITH_STATE = "--with-state" in args
MODELS = next((args[i + 1] for i, a in enumerate(args) if a == "--models"), "")   # e.g. "rf,xgb"
TOP = next((args[i + 1] for i, a in enumerate(args) if a == "--top"), "10")       # subsets per size, or "all"
DEVICE = "cuda" if "--gpu" in args else "cpu"
OUT = "out"
os.makedirs(OUT, exist_ok=True)

# =============================================================================
# 1. Build one row per round (CT's point of view) with every candidate covariate
# =============================================================================
maps = pd.read_parquet(f"{DATA}/full_maps.parquet")
rounds = pd.read_parquet(f"{DATA}/full_rounds.parquet")
econ = pd.read_parquet(f"{DATA}/full_team_round_economy.parquet")

maps = maps[maps["analysis_eligible_v1"]]
rounds = rounds[rounds["map_uid"].isin(maps["map_uid"])]
econ = econ[econ["map_uid"].isin(maps["map_uid"])].copy()
econ["team"] = econ["team_name_resolved"].fillna(econ["roster_uid"]).astype(str)

# Per-side values, then CT and T side by side
cols = {"team_current_equip_value": "equip",            # equipment after buying (what they play with)
        "team_round_start_equip_value": "kept",         # equipment carried over from last round
        "team_spend": "spend",                           # money spent this round
        "team_balance": "money",                         # money left after buying
        "armor_players": "armor", "helmet_players": "helmet", "defuser_players": "kits",
        "max_player_spend": "maxbuy",                    # most one player spent (an AWP shows up here)
        "median_player_spend": "medbuy",                 # what a typical player spent
        "median_balance": "medmoney"}                    # what a typical player has left
side = econ[["map_uid", "round_num", "side", "team"] + list(cols)].rename(columns=cols)
wide = side.pivot_table(index=["map_uid", "round_num"], columns="side",
                        values=list(cols.values()), aggfunc="first")
wide.columns = [f"{s}_{v}" for v, s in wide.columns]
teams = side.pivot_table(index=["map_uid", "round_num"], columns="side", values="team", aggfunc="first")
teams.columns = [f"{s}_team" for s in teams.columns]
df = (rounds[["map_uid", "round_num", "map_name", "winner_side"]]
      .merge(wide.reset_index(), on=["map_uid", "round_num"])
      .merge(teams.reset_index(), on=["map_uid", "round_num"]))
df = df.dropna(subset=["ct_equip", "t_equip", "ct_team", "t_team"]).sort_values(["map_uid", "round_num"])
df["ct_win"] = (df["winner_side"] == "ct").astype(int)
df["map_name"] = df["map_name"].str.replace("de_", "").str.title()
df["half"] = np.where(df["round_num"] <= 12, 1, np.where(df["round_num"] <= 24, 2, 3))

# --- Economy covariates (known before the round starts) ---------------------
df["equip_gap"] = (df["ct_equip"] - df["t_equip"]) / 1000
df["kept_gap"] = (df["ct_kept"] - df["t_kept"]) / 1000       # carried-over gear
df["spend_gap"] = (df["ct_spend"] - df["t_spend"]) / 1000     # new purchases
df["money_gap"] = (df["ct_money"] - df["t_money"]) / 1000     # money saved for later
df["armor_gap"] = df["ct_armor"] - df["t_armor"]
df["helmet_gap"] = df["ct_helmet"] - df["t_helmet"]
df["ct_kits"] = df["ct_kits"]
df["max_buy_gap"] = (df["ct_maxbuy"] - df["t_maxbuy"]) / 1000
df["median_buy_gap"] = (df["ct_medbuy"] - df["t_medbuy"]) / 1000
df["median_money_gap"] = (df["ct_medmoney"] - df["t_medmoney"]) / 1000
df["round_in_half"] = np.where(df["round_num"] <= 12, df["round_num"], df["round_num"] - 12)
tiers = [-1, 4999, 9999, 19999, 1e9]
names = ["Eco", "SemiEco", "SemiBuy", "Full"]
df["buy_matchup"] = (pd.cut(df["ct_equip"], tiers, labels=names).astype(str) + "_v_" +
                     pd.cut(df["t_equip"], tiers, labels=names).astype(str))

# --- Game-state covariates (built from earlier round results) ---------------
# Careful: these use past results, so they could absorb momentum later on.
long = pd.concat([
    df[["map_uid", "round_num", "half", "ct_team", "ct_win"]].rename(columns={"ct_team": "team", "ct_win": "win"}),
    df[["map_uid", "round_num", "half", "t_team"]].rename(columns={"t_team": "team"}).assign(win=1 - df["ct_win"].values),
]).sort_values(["map_uid", "team", "round_num"])
long["score"] = long.groupby(["map_uid", "team"])["win"].cumsum() - long["win"]     # rounds won before this one
lost = 1 - long["win"]
# wins BEFORE this round (exclude the current result, or the model would see the answer)
grp = long.groupby(["map_uid", "team", "half"])["win"].cumsum() - long["win"]
long["loss_streak"] = (lost.groupby([long["map_uid"], long["team"], long["half"], grp]).cumsum() - lost).clip(upper=4)
# = losses since the team's last win in this half, counted before this round (capped at 4)
for s in ["ct", "t"]:
    df = df.merge(long[["map_uid", "round_num", "team", "score", "loss_streak"]]
                  .rename(columns={"team": f"{s}_team", "score": f"{s}_score", "loss_streak": f"{s}_loss_streak"}),
                  on=["map_uid", "round_num", f"{s}_team"], how="left")
df["score_diff"] = df["ct_score"] - df["t_score"]

# --- Team skill: pre-map Elo from earlier maps only --------------------------
mp = maps[["map_uid", "match_date", "map_index"]]
res = df.groupby("map_uid").agg(a=("ct_team", "first"), b=("t_team", "first")).reset_index().merge(mp, on="map_uid")
wins = long.groupby(["map_uid", "team"])["win"].sum()
res["a_wins"] = [wins.get((m, t), 0) for m, t in zip(res["map_uid"], res["a"])]
res["b_wins"] = [wins.get((m, t), 0) for m, t in zip(res["map_uid"], res["b"])]
res = res.sort_values(["match_date", "map_index", "map_uid"])
elo, K, pre = {}, 32, {}
for m, a, b, wa, wb in zip(res["map_uid"], res["a"], res["b"], res["a_wins"], res["b_wins"]):
    ra, rb = elo.get(a, 1500.0), elo.get(b, 1500.0)
    pre[(m, a)], pre[(m, b)] = ra, rb
    ea = 1 / (1 + 10 ** ((rb - ra) / 400))
    sa = 1.0 if wa > wb else 0.0
    elo[a], elo[b] = ra + K * (sa - ea), rb - K * (sa - ea)
df["elo_gap"] = [(pre.get((m, c), 1500) - pre.get((m, t), 1500)) / 100
                 for m, c, t in zip(df["map_uid"], df["ct_team"], df["t_team"])]   # per 100 Elo

# Round-share Elo (same as valorant_v4.py): result = share of the map's REGULATION rounds won,
# update K * 2 * (share - expected), rating saved before the update
reg_wins = long[long["round_num"] <= 24].groupby(["map_uid", "team"])["win"].sum()
elo_rs, pre_rs = {}, {}
for m, a, b in zip(res["map_uid"], res["a"], res["b"]):
    wa, wb = reg_wins.get((m, a), 0), reg_wins.get((m, b), 0)
    ra, rb = elo_rs.get(a, 1500.0), elo_rs.get(b, 1500.0)
    pre_rs[(m, a)], pre_rs[(m, b)] = ra, rb
    ea = 1 / (1 + 10 ** ((rb - ra) / 400))
    share = wa / (wa + wb) if wa + wb else 0.5
    elo_rs[a], elo_rs[b] = ra + 2 * K * (share - ea), rb - 2 * K * (share - ea)
df["elo_rs_gap"] = [(pre_rs.get((m, c), 1500) - pre_rs.get((m, t), 1500)) / 100
                    for m, c, t in zip(df["map_uid"], df["ct_team"], df["t_team"])]

# --- Match key for grouping CV folds -----------------------------------------
# Maps of the same series share teams, form and preparation, so they must stay in the same fold.
MATCH_COLS = ["match_uid", "match_id", "matchId", "hltv_match_id", "series_uid", "series_id"]
mid_col = next((c for c in MATCH_COLS if c in maps.columns), None)
if mid_col is not None:
    match_of = maps.set_index("map_uid")[mid_col].astype(str)
    print(f"CV folds grouped by match, using the '{mid_col}' column of full_maps.parquet")
else:
    pair = res.set_index("map_uid").apply(lambda r: "|".join(sorted([str(r["a"]), str(r["b"])])), axis=1)
    date = res.set_index("map_uid")["match_date"].astype(str).str[:10]
    match_of = date + "|" + pair
    print("CV folds grouped by match (no match ID column found, so match date + the two teams). "
          f"Columns in full_maps.parquet: {list(maps.columns)}")
df["match_key"] = df["map_uid"].map(match_of).fillna(df["map_uid"].astype(str))

# --- Same rounds as v2: non-pistol regulation rounds -------------------------
df = df[df["round_num"].between(2, 12) | df["round_num"].between(14, 24)].reset_index(drop=True)
counts = df["buy_matchup"].value_counts()
df["buy_matchup"] = df["buy_matchup"].where(df["buy_matchup"].map(counts) >= 100, "Rare")
print(f"{len(df):,} non-pistol regulation rounds from {df['map_uid'].nunique():,} maps "
      f"in {df['match_key'].nunique():,} matches\n")

# =============================================================================
# 2. Candidate covariates (each one may stand for several columns)
# =============================================================================
CANDIDATES = {
    "equipment gap":        ["equip_gap"],
    "buy matchup":          ["C:buy_matchup"],
    "map":                  ["C:map_name"],
    "armor + helmets":      ["armor_gap", "helmet_gap"],
    "defuse kits":          ["ct_kits"],
    "kept vs. bought gear": ["kept_gap"],
    "money left":           ["money_gap"],
    "team skill (Elo)":     ["elo_gap"],
    "Elo (round share)":    ["elo_rs_gap"],
    "round in half":       ["round_in_half"],
    "biggest single buy":   ["max_buy_gap"],       # new: an AWP or big rifle buy
    "typical player buy":   ["median_buy_gap"],    # new
    "typical money left":   ["median_money_gap"],  # new
}
if WITH_STATE:
    CANDIDATES["score difference *"] = ["score_diff"]
    CANDIDATES["loss streaks *"] = ["ct_loss_streak", "t_loss_streak"]
NAMES = list(CANDIDATES)

# Build every column once, and remember which columns belong to which covariate
parts, col_idx, pos = [], {}, 0
for name, cols_ in CANDIDATES.items():
    idx = []
    for c in cols_:
        block = (pd.get_dummies(df[c[2:]], prefix=c[2:], drop_first=True, dtype=float)
                 if c.startswith("C:") else df[[c]].astype(float))
        parts.append(block)
        idx += list(range(pos, pos + block.shape[1])); pos += block.shape[1]
    col_idx[name] = idx
X_all = pd.concat(parts, axis=1).fillna(0).values
y = df["ct_win"].values

# Frozen CS2 control = v4 best subset by log loss (size 8, before round-share Elo was added)
CONTROL = ["equipment gap", "buy matchup", "map", "armor + helmets", "defuse kits",
           "kept vs. bought gear", "money left", "team skill (Elo)"]

if "--export" in args:   # frozen design matrix for control_eval.py
    from control_eval import export_design
    export_design("cs2", pd.concat(parts, axis=1).fillna(0), col_idx, CONTROL,
                  {"econ only (no Elo)": [n for n in CONTROL if n != "team skill (Elo)"],
                   "control + Elo (round share)": CONTROL + ["Elo (round share)"]},
                  y, df["match_key"], df["map_uid"], df["ct_team"], df["half"], df["round_num"])
    sys.exit()

if "--oracle" in args:   # same-map strength test (see oracle.py), on the original 12 covariates
    from oracle import run_oracle
    CONTROL = [n for n in NAMES if not n.endswith("*") and n != "Elo (round share)"]
    t = run_oracle(X_all[:, [i for n in CONTROL for i in col_idx[n]]], y, df["map_uid"], df["ct_team"],
                   df["half"], df["match_key"], "CS2")
    t.to_csv(f"{OUT}/cs2_oracle.csv")
    sys.exit()

# Same 5 folds for every subset, grouped by match; scale with each fold's training rounds only
FOLDS = []
for tr, te in GroupKFold(n_splits=5).split(X_all, y, groups=df["match_key"]):
    sc = StandardScaler().fit(X_all[tr])
    FOLDS.append((sc.transform(X_all[tr]), y[tr], sc.transform(X_all[te]), y[te]))


def score(subset):
    """Mean held-out accuracy, AUC and log loss of logistic regression on this subset."""
    idx = [i for n in subset for i in col_idx[n]]
    acc, auc, ll = [], [], []
    for Xtr, ytr, Xte, yte in FOLDS:
        m = LogisticRegression(max_iter=2000).fit(Xtr[:, idx], ytr)
        p = np.clip(m.predict_proba(Xte[:, idx])[:, 1], 1e-6, 1 - 1e-6)
        acc.append(accuracy_score(yte, p > 0.5)); auc.append(roc_auc_score(yte, p)); ll.append(log_loss(yte, p))
    return {"size": len(subset), "covariates": " + ".join(subset),
            "accuracy": np.mean(acc), "AUC": np.mean(auc), "log loss": np.mean(ll),
            "accuracy sd": np.std(acc), "log loss sd": np.std(ll),
            "_subset": tuple(subset)}   # _subset: exact names, kept for step 6


# =============================================================================
# 3. Score every subset of size MIN_K..MAX_K
# =============================================================================
base = score(["equipment gap"])
subsets = [s for k in range(MIN_K, min(MAX_K, len(NAMES)) + 1) for s in itertools.combinations(NAMES, k)]
print(f"{len(NAMES)} candidate covariates, testing all {len(subsets):,} subsets of size {MIN_K}-{MAX_K} "
      f"(5 folds each, all CPU cores)...")
t0 = time.time()
results = Parallel(n_jobs=-1, batch_size=8)(delayed(score)(s) for s in subsets)
res = pd.DataFrame(results)
res.drop(columns="_subset").to_csv(f"{OUT}/v4_all_subsets.csv", index=False)
print(f"done in {time.time() - t0:.0f}s, saved {OUT}/v4_all_subsets.csv\n")

# =============================================================================
# 4. Best subset at each size
# =============================================================================
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 140)
print(f"Baseline, equipment gap only: accuracy {base['accuracy']:.4f}, AUC {base['AUC']:.4f}, "
      f"log loss {base['log loss']:.4f}\n")
for metric, asc in [("log loss", True), ("AUC", False), ("accuracy", False)]:
    best = res.sort_values(metric, ascending=asc).groupby("size").head(1).sort_values("size")
    print(f"BEST SUBSET AT EACH SIZE, ranked by {metric}:")
    print(best[["size", "accuracy", "AUC", "log loss", "covariates"]].to_string(index=False, float_format="%.4f"))
    print()
best_ll = res.sort_values("log loss").groupby("size").head(1).sort_values("size")
best_auc = res.sort_values("AUC", ascending=False).groupby("size").head(1).sort_values("size")
best_ll.drop(columns="_subset").to_csv(f"{OUT}/v4_best_by_size.csv", index=False)

# How often each covariate appears in the top 10 subsets of each size (by log loss)
top = res.sort_values("log loss").groupby("size").head(10)
freq = pd.DataFrame({n: top.groupby("size")["covariates"].apply(lambda s, n=n: s.str.contains(n, regex=False).sum())
                     for n in NAMES}).T
print("How many of the top 10 subsets (by log loss) include each covariate, per size:")
print(freq.to_string())
noise_acc, noise_ll = res["accuracy sd"].mean(), res["log loss sd"].mean()
print(f"\nNote: from fold to fold, accuracy varies by about {noise_acc * 100:.1f} points and log loss by "
      f"about {noise_ll:.4f}, so differences smaller than that between the best subsets are within noise.")
print("Look for the size where the curve flattens.")

# =============================================================================
# 5. Chart: best performance vs number of covariates (diminishing returns)
# =============================================================================
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.plot(best_ll["size"], best_ll["log loss"], marker="o", color="#2a78d6", lw=2)
    a1.axhline(base["log loss"], color="#b8b7b1", ls="--", lw=1)
    lo = best_ll["log loss"].min()
    a1.axhspan(lo - noise_ll, lo + noise_ll, color="#b8b7b1", alpha=0.2, lw=0)
    a1.set_title("Best log loss at each size (lower is better)", loc="left", fontweight="bold")
    a1.set_xlabel("Number of covariates"); a1.set_ylabel("Held-out log loss")
    a2.plot(best_auc["size"], best_auc["AUC"], marker="o", color="#eb6834", lw=2)
    a2.axhline(base["AUC"], color="#b8b7b1", ls="--", lw=1)
    a2.set_title("Best AUC at each size", loc="left", fontweight="bold")
    a2.set_xlabel("Number of covariates"); a2.set_ylabel("Held-out AUC")
    for a in (a1, a2):
        a.spines[["top", "right"]].set_visible(False); a.grid(alpha=0.3)
    fig.text(0.01, 0.01, "Dashed line = equipment gap alone; grey band = typical fold-to-fold log loss noise "
             "around the best value. Best of all subsets at each size, 5-fold CV grouped by match.",
             fontsize=8, color="#52514e")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(f"{OUT}/v4_best_by_size.png", dpi=200)
    print(f"Saved {OUT}/v4_best_by_size.csv, {OUT}/v4_best_by_size.png")
except ImportError:
    pass

# =============================================================================
# 6. Optional: random forest and XGBoost on the best subsets
#    Logistic regression is fast enough to try every subset; these are not, so by
#    default they run on the top --top subsets of each size from the search above
#    (ranked by logistic-regression log loss, plus the best by AUC).
# =============================================================================
if MODELS:
    from xgboost import XGBClassifier, XGBRFClassifier

    def make(model):
        if model == "xgb":
            return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, tree_method="hist", device=DEVICE,
                                 eval_metric="logloss", random_state=0, n_jobs=-1)
        if model == "rf":
            return XGBRFClassifier(n_estimators=300, max_depth=8, min_child_weight=10, subsample=0.8,
                                   colsample_bynode=0.8, tree_method="hist", device=DEVICE,
                                   random_state=0, n_jobs=-1)
        raise SystemExit(f"Unknown model '{model}'. Use rf and/or xgb.")

    def score_with(model, subset):
        idx = [i for n in subset for i in col_idx[n]]
        acc, auc, ll = [], [], []
        for Xtr, ytr, Xte, yte in FOLDS:
            m = make(model).fit(Xtr[:, idx], ytr)
            p = np.clip(m.predict_proba(Xte[:, idx])[:, 1], 1e-6, 1 - 1e-6)
            acc.append(accuracy_score(yte, p > 0.5)); auc.append(roc_auc_score(yte, p)); ll.append(log_loss(yte, p))
        return {"size": len(subset), "covariates": " + ".join(subset),
                "accuracy": np.mean(acc), "AUC": np.mean(auc), "log loss": np.mean(ll)}

    if TOP == "all":
        chosen = res
    else:
        n = int(TOP)
        chosen = pd.concat([res.sort_values("log loss").groupby("size").head(n),
                            res.sort_values("AUC", ascending=False).groupby("size").head(1)]).drop_duplicates("covariates")
    chosen_subsets = list(chosen["_subset"])   # exact names (some contain " + ", so never split the text)
    models = [m.strip() for m in MODELS.split(",") if m.strip()]
    print(f"\nOTHER MODELS: {', '.join(models)} on {len(chosen_subsets):,} subsets "
          f"({'all' if TOP == 'all' else 'top ' + TOP + ' per size'}), device = {DEVICE}")
    rows, t0 = [], time.time()
    for mi, model in enumerate(models):
        for j, sub in enumerate(chosen_subsets, 1):
            r = score_with(model, sub); r["model"] = model; rows.append(r)
            if j % 10 == 0 or j == len(chosen_subsets):
                done = mi * len(chosen_subsets) + j
                left = (time.time() - t0) / done * (len(models) * len(chosen_subsets) - done)
                print(f"  {model}: {j}/{len(chosen_subsets)} subsets, about {left / 60:.0f} min left", flush=True)
    other = pd.DataFrame(rows)
    lr = chosen.assign(model="logistic")[["model", "size", "covariates", "accuracy", "AUC", "log loss"]]
    allm = pd.concat([lr, other[["model", "size", "covariates", "accuracy", "AUC", "log loss"]]])
    allm.to_csv(f"{OUT}/v4_models.csv", index=False)

    print("\nBest log loss at each size, by model (same subsets for every model; lower is better):")
    print(allm.sort_values("log loss").groupby(["model", "size"]).head(1)
          .pivot(index="size", columns="model", values="log loss").to_string(float_format="%.4f"))
    print("\nBest accuracy at each size, by model:")
    piv = (allm.sort_values("accuracy", ascending=False).groupby(["model", "size"]).head(1)
           .pivot(index="size", columns="model", values="accuracy") * 100)
    print(piv.to_string(float_format=lambda v: f"{v:.2f}%"))
    print("\nBest AUC at each size, by model:")
    print(allm.sort_values("AUC", ascending=False).groupby(["model", "size"]).head(1)
          .pivot(index="size", columns="model", values="AUC").to_string(float_format="%.4f"))
    print("\nBest subset overall for each model (by log loss):")
    print(allm.sort_values("log loss").groupby("model").head(1)
          [["model", "size", "accuracy", "AUC", "log loss", "covariates"]].to_string(index=False, float_format="%.4f"))
    print(f"\nSaved {OUT}/v4_models.csv")

