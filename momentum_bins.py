"""
momentum_bins.py - momentum stage, part 1: binned plots and trend tests (no regression/simulation).

    python momentum_bins.py            both games; needs out/{game}_oof.parquet and _design.parquet

Each round gives two rows, one per team (attacker: y -> 1-y, WP -> 1-WP). For window n = 1..5 over the
team's previous n rounds of the SAME half (all n must exist; pistol rounds have no WP, so the first usable
round of a half is n+2):
    RW = sum y       ERW = sum y*WP       EW = sum (y - WP)
Rounds are binned by each metric; per bin: observed win rate (Wilson 95% CI), expected = mean WP_k, gap.

Columns beyond the basic spec:
  gap_lo/gap_hi         Wilson, treating the rows as independent (as specified)
  gap_lo_cl/gap_hi_cl   match-clustered. The two rows of a round are mirror images, so Wilson on both
                        teams' rows counts every round twice.
Trend tests use the bin gaps: Mann-Kendall (exact p) and ADF (lag 0; 'c' and 'ct').
Sensitivity runs: one row per round (defender/CT only), and WP = tuned XGBoost for both teams.
Outputs: out/momentum_{game}_{metric}.png, momentum_{game}_bins.csv, momentum_trend_tests.csv
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kendalltau
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")
OUT, NS, METRICS, MIN_BIN, N_BINS, Z = "out", range(1, 6), ["RW", "ERW", "EW"], 500, 10, 1.959964
BLUE, ORANGE, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#b8b7b1", "#2b2a27", "#6f6e69"
LABEL = {"cs2": "CS2", "valorant": "Valorant"}


def load(game, wp_col):
    """long table, two rows per round; pov 0 = defender/CT, 1 = attacker/T"""
    o = pd.read_parquet(f"{OUT}/{game}_oof.parquet")
    d = pd.read_parquet(f"{OUT}/{game}_design.parquet", columns=["_y", "_match", "_map", "_half", "_rnd"])
    assert (o["y"].values == d["_y"].values).all() and (o["map"].values == d["_map"].values).all() \
        and (o["rnd"].values == d["_rnd"].values).all()
    b = pd.DataFrame({"match": d["_match"], "map": d["_map"], "half": d["_half"], "rnd": d["_rnd"],
                      "y": d["_y"].astype(float), "wp": o[wp_col].astype(float)})
    a = b.assign(y=1 - b["y"], wp=1 - b["wp"], pov=1)
    return pd.concat([b.assign(pov=0), a]).sort_values(["map", "half", "pov", "rnd"]).reset_index(drop=True)


def add_metrics(df, n):
    keys = [df["map"], df["half"], df["pov"]]
    out = df.copy()
    for name, v in {"RW": df["y"], "ERW": df["y"] * df["wp"], "EW": df["y"] - df["wp"]}.items():
        g = v.groupby(keys, sort=False)
        out[name] = sum(g.shift(i) for i in range(1, n + 1))
    ok = df["rnd"].groupby(keys, sort=False).shift(n) == df["rnd"] - n   # n previous rounds exist, consecutive
    return out[ok].reset_index(drop=True)


def bins(x, metric):
    """bin code per row: RW by value, ERW/EW by quantile (ties stay together), then merge bins < MIN_BIN"""
    code = x.round().astype(int) if metric == "RW" else pd.qcut(x.round(10), N_BINS, labels=False, duplicates="drop")
    code = pd.factorize(code, sort=True)[0]
    while True:
        c = np.bincount(code)
        if len(c) <= 1 or c.min() >= MIN_BIN:
            return code
        i = int(c.argmin())
        j = 1 if i == 0 else i - 1 if i == len(c) - 1 or c[i - 1] <= c[i + 1] else i + 1
        code = pd.factorize(np.where(code == i, j, code), sort=True)[0]


def bin_table(r, metric):
    r = r.assign(bin=bins(r[metric], metric), res=r["y"] - r["wp"])
    rows = []
    for b, s in r.groupby("bin"):
        n, p, e = len(s), s["y"].mean(), s["wp"].mean()
        c = (p + Z**2 / (2 * n)) / (1 + Z**2 / n)
        h = Z * np.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2)) / (1 + Z**2 / n)
        gap = p - e
        se = np.sqrt(((s["res"] - gap).groupby(s["match"]).sum() ** 2).sum()) / n
        rows.append(dict(bin=b, n=n, metric_mean=s[metric].mean(), metric_min=s[metric].min(),
                         metric_max=s[metric].max(), observed=p, ci_lo=c - h, ci_hi=c + h, expected=e, gap=gap,
                         gap_lo=c - h - e, gap_hi=c + h - e, gap_lo_cl=gap - Z * se, gap_hi_cl=gap + Z * se))
    t = pd.DataFrame(rows)
    t["excl0"] = (t["gap_lo"] > 0) | (t["gap_hi"] < 0)
    t["excl0_cl"] = (t["gap_lo_cl"] > 0) | (t["gap_hi_cl"] < 0)
    return t


def trend(t):
    k, g = len(t), t["gap"].values
    r = {"bins": k, "MK_tau": np.nan, "MK_p": np.nan, "ADF_c_p": np.nan, "ADF_ct_p": np.nan,
         "ADF_c_stat": np.nan, "ADF_ct_stat": np.nan}
    if k >= 2:
        r["MK_tau"], r["MK_p"] = kendalltau(np.arange(k), g, method="exact")
    if k >= 6:                                        # fewer points: ADF cannot be estimated sensibly
        for reg in ["c", "ct"]:
            a = adfuller(g, maxlag=0, regression=reg, autolag=None)
            r[f"ADF_{reg}_stat"], r[f"ADF_{reg}_p"] = a[0], a[1]
    r.update({"gap_first": g[0] * 100, "gap_last": g[-1] * 100,
              "excl0_wilson": int(t["excl0"].sum()), "excl0_clust": int(t["excl0_cl"].sum())})
    return r


def figure(game, metric, tabs):
    fig, ax = plt.subplots(2, 5, figsize=(17, 6.6), sharey="row", gridspec_kw={"height_ratios": [1.6, 1]})
    for j, n in enumerate(NS):
        t, (a, g) = tabs[n], ax[:, j]
        x, e = t["metric_mean"], t["excl0_cl"]
        a.plot(x, t["expected"], color=ORANGE, lw=2, ls="--", marker="s", ms=4, label="Expected (mean control WP)")
        a.errorbar(x, t["observed"], yerr=[t["observed"] - t["ci_lo"], t["ci_hi"] - t["observed"]], color=BLUE,
                   lw=2, marker="o", ms=5, elinewidth=1.5, label="Observed (95% Wilson CI)")
        g.axhline(0, color=GREY, lw=1.2)
        g.errorbar(x, t["gap"] * 100, yerr=[(t["gap"] - t["gap_lo_cl"]) * 100, (t["gap_hi_cl"] - t["gap"]) * 100],
                   color=BLUE, lw=1.2, elinewidth=1.5)
        g.plot(x[e], t["gap"][e] * 100, "o", color=BLUE, ms=7)
        g.plot(x[~e], t["gap"][~e] * 100, "o", mfc="white", mec=BLUE, ms=7)
        a.set_title(f"n = {n}", loc="left", fontweight="bold", color=INK)
        g.set_xlabel(f"{metric}, last {n} round{'s' if n > 1 else ''}")
        for q in (a, g):
            q.spines[["top", "right"]].set_visible(False); q.grid(alpha=0.25); q.margins(x=0.12)
    ax[0, 0].set_ylabel("P(win next round)"); ax[1, 0].set_ylabel("Observed - expected (points)")
    h, lab = ax[0, 0].get_legend_handles_labels()
    h += [plt.Line2D([], [], color=BLUE, marker="o", ls="", ms=7),
          plt.Line2D([], [], color=BLUE, marker="o", ls="", ms=7, mfc="white")]
    fig.legend(h, lab + ["Gap: clustered 95% CI excludes 0", "Gap: CI includes 0"], loc="upper right", ncol=4,
               frameon=False, fontsize=9)
    fig.suptitle(f"{LABEL[game]}: next-round win rate by {metric}", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.text(0.01, 0.008, "Both teams' views of each round. Points at bin means. Gap bars: match-clustered 95% CI.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.025, 1, 0.95)); fig.savefig(f"{OUT}/momentum_{game}_{metric}.png", dpi=150)
    plt.close(fig)


def bh(p):
    """Benjamini-Hochberg q-values over the tests of one variant"""
    q, s = pd.Series(np.nan, index=p.index), p.dropna().sort_values()
    q[s.index] = np.minimum.accumulate((s.values * len(s) / np.arange(1, len(s) + 1))[::-1])[::-1].clip(max=1)
    return q


tests = []
for game in ["cs2", "valorant"]:
    all_bins = []
    for variant, wp_col, one_side in [("main", "control", False), ("defender only", "control", True),
                                      ("XGBoost WP", "tuned XGBoost", False)]:
        base = load(game, wp_col)
        tabs = {m: {} for m in METRICS}
        for n in NS:
            r = add_metrics(base, n)
            if one_side:
                r = r[r["pov"] == 0].reset_index(drop=True)
            for m in METRICS:
                t = bin_table(r, m)
                tabs[m][n] = t
                all_bins.append(t.assign(game=game, variant=variant, metric=m, n_window=n))
                tests.append(dict(game=game, variant=variant, metric=m, n=n, rows=len(r), **trend(t)))
        if variant == "main":
            for m in METRICS:
                figure(game, m, tabs[m])
    pd.concat(all_bins).to_csv(f"{OUT}/momentum_{game}_bins.csv", index=False)

T = pd.DataFrame(tests)
T["MK_q_BH"] = T.groupby("variant")["MK_p"].transform(bh)
T.to_csv(f"{OUT}/momentum_trend_tests.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
for v, s in T.groupby("variant", sort=False):
    print(f"\n=== {v} ===")
    print(s.drop(columns=["variant", "ADF_c_stat", "ADF_ct_stat"]).round(3).to_string(index=False))
