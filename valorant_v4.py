"""
valorant_v4.py - best subset selection for the Valorant win-probability model,
same method as the CS2 logit_v4.py.

Run valorant_pilot.py first (it writes valorant_rounds_all.csv), then:
    python valorant_v4.py data                    every subset of the candidates below
    python valorant_v4.py data --with-state       add score difference and loss streaks
    python valorant_v4.py data --vct-2023         only 2023+ (mostly top-tier VCT) maps
    python valorant_v4.py data --max 6            only subsets up to size 6

Each row = one non-pistol regulation round, from the DEFENDER's point of view
(like CT in CS2). Scored with 5-fold CV grouped by map, logistic regression.

Candidate covariates (all known before the round starts):
  loadout gap, credits gap, buy matchup, map, round in half,
  team skill (Elo)  - pre-map Elo from earlier maps only (ordered by vlr game ID)
  agent roles       - defender minus attacker count of duelists / initiators /
                      controllers / sentinels on the map
  specific agents   - for each agent: +1 defender has it, -1 attacker has it
  year              - game version changes a lot between seasons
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
DATA = next((a for i, a in enumerate(args) if not a.startswith("--")
             and (i == 0 or args[i - 1] not in {"--min", "--max"})), "data")
MIN_K = int(args[args.index("--min") + 1]) if "--min" in args else 1
MAX_K = int(args[args.index("--max") + 1]) if "--max" in args else 99
WITH_STATE = "--with-state" in args
RECENT = "--vct-2023" in args
OUT = "out"
os.makedirs(OUT, exist_ok=True)
KEY = ["year", "Tournament", "Stage", "Match Type", "Match Name", "Map"]

ROLES = {
    "duelist": ["jett", "raze", "reyna", "phoenix", "yoru", "neon", "iso", "waylay"],
    "initiator": ["sova", "breach", "skye", "kayo", "fade", "gekko", "tejo"],
    "controller": ["omen", "viper", "brimstone", "astra", "harbor", "clove"],
    "sentinel": ["cypher", "killjoy", "sage", "chamber", "deadlock", "vyse", "veto"],
}
ROLE_OF = {a: r for r, ags in ROLES.items() for a in ags}

# =============================================================================
# 1. Rounds (from valorant_pilot.py)
# =============================================================================
df = pd.read_csv("valorant_rounds_all.csv", low_memory=False)
if RECENT:
    df = df[df["year"] >= 2023]
df = df.sort_values(["map_uid", "rnd"]).reset_index(drop=True)

# --- Game state (built from earlier results; could absorb momentum) ---------
long = pd.concat([
    df[["map_uid", "rnd", "half", "Team_d", "won_d"]].set_axis(["map_uid", "rnd", "half", "team", "win"], axis=1),
    df[["map_uid", "rnd", "half", "Team_a", "won_a"]].set_axis(["map_uid", "rnd", "half", "team", "win"], axis=1),
]).sort_values(["map_uid", "team", "rnd"])
long["score"] = long.groupby(["map_uid", "team"])["win"].cumsum() - long["win"]
lost = 1 - long["win"]
grp = long.groupby(["map_uid", "team", "half"])["win"].cumsum() - long["win"]
long["loss_streak"] = (lost.groupby([long["map_uid"], long["team"], long["half"], grp]).cumsum() - lost).clip(upper=4)
for s in ["d", "a"]:
    df = df.merge(long[["map_uid", "rnd", "team", "score", "loss_streak"]]
                  .rename(columns={"team": f"Team_{s}", "score": f"score_{s}", "loss_streak": f"streak_{s}"}),
                  on=["map_uid", "rnd", f"Team_{s}"], how="left")
df["score_diff"] = df["score_d"] - df["score_a"]

# --- Team skill: Elo before each map, from earlier maps only ----------------
ids = []
for y in range(2021, 2027):
    f = f"{DATA}/vct_{y}/ids/tournaments_stages_matches_games_ids.csv"
    if os.path.exists(f):
        ids.append(pd.read_csv(f, low_memory=False).assign(year=y))
ids = pd.concat(ids).drop_duplicates(KEY)[KEY + ["Match ID", "Game ID"]]
first = df.drop_duplicates("map_uid")[["map_uid"] + KEY]
wins = long.groupby(["map_uid", "team"])["win"].sum()
teams = long.drop_duplicates(["map_uid", "team"]).groupby("map_uid")["team"].apply(list)
first = first.merge(ids, on=KEY, how="left")
order = first.sort_values(["Match ID", "Game ID", "map_uid"], na_position="last")
print(f"Elo ordering: {first['Game ID'].notna().mean() * 100:.1f}% of maps have a vlr game ID")
elo, pre, K = {}, {}, 32
for m in order["map_uid"]:
    ta, tb = teams[m]
    ra, rb = elo.get(ta, 1500.0), elo.get(tb, 1500.0)
    pre[(m, ta)], pre[(m, tb)] = ra, rb
    ea = 1 / (1 + 10 ** ((rb - ra) / 400))
    sa = 1.0 if wins[(m, ta)] > wins[(m, tb)] else 0.0
    elo[ta], elo[tb] = ra + K * (sa - ea), rb - K * (sa - ea)
df["elo_gap"] = [(pre[(m, d)] - pre[(m, a)]) / 100 for m, d, a in zip(df["map_uid"], df["Team_d"], df["Team_a"])]

# --- Agents: one line per player per map in overview.csv --------------------
ov = []
for y in range(2021, 2027):
    f = f"{DATA}/vct_{y}/matches/overview.csv"
    if os.path.exists(f):
        o = pd.read_csv(f, low_memory=False, usecols=KEY[1:] + ["Team", "Player", "Agents", "Side"])
        ov.append(o[(o["Side"] == "both") & (o["Map"] != "All Maps")].assign(year=y))
ov = pd.concat(ov).drop_duplicates(KEY + ["Team", "Player"])
ov["agent"] = ov["Agents"].astype(str).str.split(",").str[0].str.strip().str.lower()
unknown = sorted(a for a in set(ov["agent"].dropna()) - set(ROLE_OF) - {"nan", ""} if isinstance(a, str))
if unknown:
    print(f"Agents with no role assigned (left out of 'agent roles'): {unknown}")
ov = ov.merge(first[["map_uid"] + KEY], on=KEY)
agent_count = ov.groupby(["map_uid", "Team", "agent"]).size().unstack(fill_value=0)
ov["role"] = ov["agent"].map(ROLE_OF)
role_count = ov.dropna(subset=["role"]).groupby(["map_uid", "Team", "role"]).size().unstack(fill_value=0)


def gap(table, prefix):
    """defender's counts minus attacker's counts, one column per agent / role"""
    d = table.reindex(pd.MultiIndex.from_arrays([df["map_uid"], df["Team_d"]])).values
    a = table.reindex(pd.MultiIndex.from_arrays([df["map_uid"], df["Team_a"]])).values
    out = pd.DataFrame(d - a, columns=[f"{prefix}{c}" for c in table.columns], index=df.index)
    return out, ~np.isnan(d).any(axis=1) & ~np.isnan(a).any(axis=1)


ag, ok_a = gap(agent_count, "agent_")
rl, ok_r = gap(role_count, "role_")
df = pd.concat([df, ag, rl], axis=1)
df["has_agents"] = ok_a & ok_r
print(f"agents found for {df['has_agents'].mean() * 100:.1f}% of rounds")

# --- Same rounds as CS2: non-pistol regulation rounds with agents ----------
df = df[(df["rnd"].between(2, 12) | df["rnd"].between(14, 24)) & df["has_agents"]]
df = df.dropna(subset=["loadout_gap", "credits_gap"]).reset_index(drop=True)
df["round_in_half"] = np.where(df["rnd"] <= 12, df["rnd"], df["rnd"] - 12)
counts = df["buy_matchup"].value_counts()
df["buy_matchup"] = df["buy_matchup"].where(df["buy_matchup"].map(counts) >= 100, "Rare")
counts = df["Map"].value_counts()
df["Map"] = df["Map"].where(df["Map"].map(counts) >= 500, "Rare")
print(f"{len(df):,} non-pistol regulation rounds from {df['map_uid'].nunique():,} maps"
      f"{' (2023+ only)' if RECENT else ''}; defenders win {df['def_win'].mean() * 100:.1f}%\n")

# =============================================================================
# 2. Candidates and design matrix
# =============================================================================
CANDIDATES = {
    "loadout gap":      ["loadout_gap"],
    "credits gap":      ["credits_gap"],
    "buy matchup":      ["C:buy_matchup"],
    "map":              ["C:Map"],
    "round in half":    ["round_in_half"],
    "team skill (Elo)": ["elo_gap"],
    "agent roles":      list(rl.columns),
    "specific agents":  list(ag.columns),
    "year":             ["C:year"],
}
if WITH_STATE:
    CANDIDATES["score difference *"] = ["score_diff"]
    CANDIDATES["loss streaks *"] = ["streak_d", "streak_a"]
NAMES = list(CANDIDATES)

parts, col_idx, pos = [], {}, 0
for name, cols_ in CANDIDATES.items():
    idx = []
    for c in cols_:
        block = (pd.get_dummies(df[c[2:]].astype(str), prefix=c[2:], drop_first=True, dtype=float)
                 if c.startswith("C:") else df[[c]].astype(float))
        parts.append(block)
        idx += list(range(pos, pos + block.shape[1])); pos += block.shape[1]
    col_idx[name] = idx
X_all = np.nan_to_num(pd.concat(parts, axis=1).values.astype(np.float32))
y = df["def_win"].values

FOLDS = []
for tr, te in GroupKFold(n_splits=5).split(X_all, y, groups=df["map_uid"]):
    sc = StandardScaler().fit(X_all[tr])
    FOLDS.append((sc.transform(X_all[tr]), y[tr], sc.transform(X_all[te]), y[te]))


def score(subset):
    idx = [i for n in subset for i in col_idx[n]]
    acc, auc, ll = [], [], []
    for Xtr, ytr, Xte, yte in FOLDS:
        m = LogisticRegression(max_iter=2000).fit(Xtr[:, idx], ytr)
        p = np.clip(m.predict_proba(Xte[:, idx])[:, 1], 1e-6, 1 - 1e-6)
        acc.append(accuracy_score(yte, p > 0.5)); auc.append(roc_auc_score(yte, p)); ll.append(log_loss(yte, p))
    return {"size": len(subset), "covariates": " + ".join(subset), "accuracy": np.mean(acc),
            "AUC": np.mean(auc), "log loss": np.mean(ll), "accuracy sd": np.std(acc)}


# =============================================================================
# 3. Every subset
# =============================================================================
base = score(["loadout gap"])
subsets = [s for k in range(MIN_K, min(MAX_K, len(NAMES)) + 1) for s in itertools.combinations(NAMES, k)]
print(f"{len(NAMES)} candidates, testing all {len(subsets):,} subsets of size {MIN_K}-{min(MAX_K, len(NAMES))} "
      f"(5 folds each, all CPU cores)...")
t0 = time.time()
res = pd.DataFrame(Parallel(n_jobs=-1, batch_size=4)(delayed(score)(s) for s in subsets))
tag = "_2023" if RECENT else ""
res.to_csv(f"{OUT}/valorant_v4_all_subsets{tag}.csv", index=False)
print(f"done in {time.time() - t0:.0f}s\n")

# =============================================================================
# 4. Best subset at each size
# =============================================================================
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 140)
print(f"Baseline, loadout gap only: accuracy {base['accuracy']:.4f}, AUC {base['AUC']:.4f}, log loss {base['log loss']:.4f}\n")
for metric in ["accuracy", "AUC"]:
    best = res.sort_values(metric, ascending=False).groupby("size").head(1).sort_values("size")
    print(f"BEST SUBSET AT EACH SIZE, ranked by {metric}:")
    print(best[["size", "accuracy", "AUC", "log loss", "covariates"]].to_string(index=False, float_format="%.4f"))
    print()
    best.to_csv(f"{OUT}/valorant_v4_best_by_{metric}{tag}.csv", index=False)
top = res.sort_values("accuracy", ascending=False).groupby("size").head(10)
freq = pd.DataFrame({n: top.groupby("size")["covariates"].apply(lambda s, n=n: s.str.contains(n, regex=False).sum())
                     for n in NAMES}).T
print("How many of the top 10 subsets (by accuracy) include each covariate, per size:")
print(freq.to_string())
print(f"\nNote: accuracy varies by about {res['accuracy sd'].mean() * 100:.1f} points from fold to fold.")
