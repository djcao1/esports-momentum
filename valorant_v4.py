"""
valorant_v4.py - best subset selection for the Valorant win-probability model,
same method as the CS2 logit_v4.py.

Run valorant_pilot.py first (it writes valorant_rounds_all.csv), then:
    python valorant_v4.py data                    every subset of the candidates below
    python valorant_v4.py data --with-state       add score difference and loss streaks
    python valorant_v4.py data --vct-2023         only 2023+ (mostly top-tier VCT) maps
    python valorant_v4.py data --max 6            only subsets up to size 6
    python valorant_v4.py data --old-agents       old agent encoding (defender minus attacker),
                                                  for comparison with the new side-specific one

Each row = one non-pistol regulation round, from the DEFENDER's point of view
(like CT in CS2). Scored with 5-fold CV grouped by MATCH (so maps of the same
series never sit on both sides of a split), logistic regression.

Candidate covariates (all known before the round starts):
  loadout gap, credits gap, buy matchup, map, round in half,
  team skill (Elo)  - pre-map Elo from earlier maps only (ordered by vlr game ID);
                      result = won more regulation rounds (0.5 if tied)
  Elo (round share) - same loop, result = share of regulation rounds won, K doubled
  player rating     - each player's mean vlr Rating over earlier maps, shrunk toward
                      1.0 with 5 pseudo-maps; team = mean of its players; def - att
  agent roles       - role counts for the defending team and the attacking team
                      (separate columns per side; controller left out as the
                      reference, since each side's roles add up to 5)
  specific agents   - for each agent: does the defending team have it (0/1),
                      does the attacking team have it (0/1). Separate columns
                      per side, so an agent can be worth more on defense than
                      on attack. --old-agents restores the single +1/-1 column.
  year              - game version changes a lot between seasons

Changes from the previous version:
  - CV folds grouped by match instead of map
  - side-specific agent / role encoding (old one behind --old-agents)
  - miks added (controller)
  - subsets also ranked by log loss, and fold-to-fold log loss sd reported
  - prints how many rounds have an all-zero agent gap under the old encoding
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
OLD_AGENTS = "--old-agents" in args
OUT = "out"
os.makedirs(OUT, exist_ok=True)
KEY = ["year", "Tournament", "Stage", "Match Type", "Match Name", "Map"]
MATCH_KEY = KEY[:-1]

ROLES = {
    "duelist": ["jett", "raze", "reyna", "phoenix", "yoru", "neon", "iso", "waylay"],
    "initiator": ["sova", "breach", "skye", "kayo", "fade", "gekko", "tejo"],
    "controller": ["omen", "viper", "brimstone", "astra", "harbor", "clove", "miks"],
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
# Two Elo ratings, both saved BEFORE the map's update, from regulation rounds only:
#   win/loss:    result = 1 if the team won more regulation rounds (0.5 if tied)
#   round share: result = share of the map's regulation rounds won, update K * 2 * (share - expected)
reg = long[long["rnd"] <= 24]
wins = reg.groupby(["map_uid", "team"])["win"].sum()
elo, elo_rs, pre, pre_rs, K = {}, {}, {}, {}, 32
for m in order["map_uid"]:
    ta, tb = teams[m]
    wa, wb = wins.get((m, ta), 0), wins.get((m, tb), 0)
    ra, rb = elo.get(ta, 1500.0), elo.get(tb, 1500.0)
    pre[(m, ta)], pre[(m, tb)] = ra, rb
    ea = 1 / (1 + 10 ** ((rb - ra) / 400))
    sa = 1.0 if wa > wb else 0.0 if wa < wb else 0.5
    elo[ta], elo[tb] = ra + K * (sa - ea), rb - K * (sa - ea)
    qa, qb = elo_rs.get(ta, 1500.0), elo_rs.get(tb, 1500.0)
    pre_rs[(m, ta)], pre_rs[(m, tb)] = qa, qb
    ea = 1 / (1 + 10 ** ((qb - qa) / 400))
    share = wa / (wa + wb) if wa + wb else 0.5
    elo_rs[ta], elo_rs[tb] = qa + 2 * K * (share - ea), qb - 2 * K * (share - ea)
pairs = list(zip(df["map_uid"], df["Team_d"], df["Team_a"]))
df["elo_gap"] = [(pre[(m, d)] - pre[(m, a)]) / 100 for m, d, a in pairs]
df["elo_rs_gap"] = [(pre_rs[(m, d)] - pre_rs[(m, a)]) / 100 for m, d, a in pairs]

# --- Agents: one line per player per map in overview.csv --------------------
ov = []
for y in range(2021, 2027):
    f = f"{DATA}/vct_{y}/matches/overview.csv"
    if os.path.exists(f):
        o = pd.read_csv(f, low_memory=False, usecols=KEY[1:] + ["Team", "Player", "Agents", "Side", "Rating"])
        ov.append(o[(o["Side"] == "both") & (o["Map"] != "All Maps")].assign(year=y))
ov = pd.concat(ov).drop_duplicates(KEY + ["Team", "Player"])
ov["agent"] = ov["Agents"].astype(str).str.split(",").str[0].str.strip().str.lower()
unknown = sorted(a for a in set(ov["agent"].dropna()) - set(ROLE_OF) - {"nan", ""} if isinstance(a, str))
if unknown:
    print(f"Agents with no role assigned (left out of 'agent roles'): {unknown}")
ov = ov.merge(first[["map_uid"] + KEY], on=KEY)
agent_count = (ov.groupby(["map_uid", "Team", "agent"]).size().unstack(fill_value=0)
               .drop(columns=["nan", ""], errors="ignore"))
ov["role"] = ov["agent"].map(ROLE_OF)
role_count = ov.dropna(subset=["role"]).groupby(["map_uid", "Team", "role"]).size().unstack(fill_value=0)

# --- Player rating: mean vlr Rating over EARLIER maps, shrunk toward 1.0 ----
# (sum + 1.0 * 5) / (n + 5); team = mean of its players; same map order as Elo
PSEUDO = 5
ov["Rating"] = pd.to_numeric(ov["Rating"], errors="coerce")
ov["ord"] = ov["map_uid"].map(pd.Series(np.arange(len(order)), index=order["map_uid"].values))
ov = ov.sort_values(["ord", "Team", "Player"])
r = ov["Rating"].fillna(0.0)
seen = ov["Rating"].notna().astype(float)
prev_sum = r.groupby(ov["Player"]).cumsum() - r
prev_n = seen.groupby(ov["Player"]).cumsum() - seen
ov["pre_rating"] = (prev_sum + 1.0 * PSEUDO) / (prev_n + PSEUDO)
team_rating = ov.groupby(["map_uid", "Team"])["pre_rating"].mean()
rd = team_rating.reindex(pd.MultiIndex.from_arrays([df["map_uid"], df["Team_d"]])).values
ra_ = team_rating.reindex(pd.MultiIndex.from_arrays([df["map_uid"], df["Team_a"]])).values
df["rating_gap"] = (rd - ra_) * 10          # in tenths of a rating point
print(f"player rating found for {np.isfinite(df['rating_gap']).mean() * 100:.1f}% of rounds; "
      f"{ov['Rating'].notna().mean() * 100:.1f}% of player-maps have a Rating")


def lookup(table):
    """the defending team's row and the attacking team's row of `table`, for every round"""
    d = table.reindex(pd.MultiIndex.from_arrays([df["map_uid"], df["Team_d"]])).values
    a = table.reindex(pd.MultiIndex.from_arrays([df["map_uid"], df["Team_a"]])).values
    return d, a, ~np.isnan(d).any(axis=1) & ~np.isnan(a).any(axis=1)


def encode(table, prefix, drop=None):
    """
    new (default): separate defender and attacker columns, e.g. agent_def_killjoy, agent_att_killjoy
    old (--old-agents): one column per agent, defender count minus attacker count
    `drop` = column left out of the new encoding as the reference (roles add up to 5 per side)
    """
    if OLD_AGENTS:
        d, a, ok = lookup(table)
        return pd.DataFrame(d - a, columns=[f"{prefix}{c}" for c in table.columns], index=df.index), ok
    if drop is not None:
        table = table.drop(columns=[drop], errors="ignore")
    d, a, ok = lookup(table)
    cols = list(table.columns)
    out = pd.DataFrame(np.hstack([d, a]), index=df.index,
                       columns=[f"{prefix}def_{c}" for c in cols] + [f"{prefix}att_{c}" for c in cols])
    return out, ok


# how often the old (defender minus attacker) encoding carries no information at all
d_, a_, ok_ = lookup(agent_count)
zero_gap = (np.nan_to_num(d_ - a_) == 0).all(axis=1)[ok_].mean()
print(f"{zero_gap * 100:.1f}% of rounds have an all-zero agent gap under the old encoding (mirror comps)")

ag, ok_a = encode(agent_count, "agent_")
rl, ok_r = encode(role_count, "role_", drop="controller")
df = pd.concat([df, ag, rl], axis=1)
df["has_agents"] = ok_a & ok_r
print(f"agents found for {df['has_agents'].mean() * 100:.1f}% of rounds "
      f"({'OLD defender-minus-attacker' if OLD_AGENTS else 'NEW side-specific'} agent encoding)")

# --- Same rounds as CS2: non-pistol regulation rounds with agents ----------
df = df[(df["rnd"].between(2, 12) | df["rnd"].between(14, 24)) & df["has_agents"]]
df = df.dropna(subset=["loadout_gap", "credits_gap", "rating_gap"]).reset_index(drop=True)
df["round_in_half"] = np.where(df["rnd"] <= 12, df["rnd"], df["rnd"] - 12)
counts = df["buy_matchup"].value_counts()
df["buy_matchup"] = df["buy_matchup"].where(df["buy_matchup"].map(counts) >= 100, "Rare")
counts = df["Map"].value_counts()
df["Map"] = df["Map"].where(df["Map"].map(counts) >= 500, "Rare")
match_id = df[MATCH_KEY].astype(str).agg("|".join, axis=1)
print(f"{len(df):,} non-pistol regulation rounds from {df['map_uid'].nunique():,} maps "
      f"in {match_id.nunique():,} matches{' (2023+ only)' if RECENT else ''}; "
      f"defenders win {df['def_win'].mean() * 100:.1f}%\n")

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
    "Elo (round share)": ["elo_rs_gap"],
    "player rating":    ["rating_gap"],
    "agent roles":     list(rl.columns),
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

# Frozen Valorant control (66.44% acc, AUC 0.741, LL 0.5905)
CONTROL = ["loadout gap", "credits gap", "buy matchup", "map", "round in half",
           "team skill (Elo)", "Elo (round share)", "player rating"]

if "--export" in args:   # frozen design matrix for control_eval.py
    from control_eval import export_design
    export_design("valorant", pd.concat(parts, axis=1), col_idx, CONTROL,
                  {"econ only (no skill)": CONTROL[:5]},
                  y, match_id, df["map_uid"], df["Team_d"], df["half"], df["rnd"])
    sys.exit()

if "--oracle" in args:   # same-map strength test on the frozen control (see oracle.py)
    from oracle import run_oracle
    t = run_oracle(X_all[:, [i for n in CONTROL for i in col_idx[n]]], y, df["map_uid"], df["Team_d"],
                   df["half"], match_id, "Valorant" + (" 2023+" if RECENT else ""))
    t.to_csv(f"{OUT}/valorant_oracle{'_2023' if RECENT else ''}.csv")
    sys.exit()

# folds grouped by match: maps of the same series share teams, comps and form
FOLDS = []
for tr, te in GroupKFold(n_splits=5).split(X_all, y, groups=match_id):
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
            "AUC": np.mean(auc), "log loss": np.mean(ll),
            "accuracy sd": np.std(acc), "log loss sd": np.std(ll)}


# =============================================================================
# 3. Every subset
# =============================================================================
base = score(["loadout gap"])
subsets = [s for k in range(MIN_K, min(MAX_K, len(NAMES)) + 1) for s in itertools.combinations(NAMES, k)]
print(f"{len(NAMES)} candidates, testing all {len(subsets):,} subsets of size {MIN_K}-{min(MAX_K, len(NAMES))} "
      f"(5 folds each, all CPU cores)...")
t0 = time.time()
res = pd.DataFrame(Parallel(n_jobs=-1, batch_size=4)(delayed(score)(s) for s in subsets))
tag = ("_2023" if RECENT else "") + ("_oldagents" if OLD_AGENTS else "")
res.to_csv(f"{OUT}/valorant_v4_all_subsets{tag}.csv", index=False)
print(f"done in {time.time() - t0:.0f}s\n")

# =============================================================================
# 4. Best subset at each size
# =============================================================================
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 140)
print(f"Baseline, loadout gap only: accuracy {base['accuracy']:.4f}, AUC {base['AUC']:.4f}, "
      f"log loss {base['log loss']:.4f}\n")
for metric, asc in [("log loss", True), ("AUC", False), ("accuracy", False)]:
    best = res.sort_values(metric, ascending=asc).groupby("size").head(1).sort_values("size")
    print(f"BEST SUBSET AT EACH SIZE, ranked by {metric}:")
    print(best[["size", "accuracy", "AUC", "log loss", "covariates"]].to_string(index=False, float_format="%.4f"))
    print()
    best.to_csv(f"{OUT}/valorant_v4_best_by_{metric.replace(' ', '_')}{tag}.csv", index=False)

top = res.sort_values("log loss").groupby("size").head(10)
freq = pd.DataFrame({n: top.groupby("size")["covariates"].apply(lambda s, n=n: s.str.contains(n, regex=False).sum())
                     for n in NAMES}).T
print("How many of the top 10 subsets (by log loss) include each covariate, per size:")
print(freq.to_string())

agents = res[res["covariates"].str.contains("specific agents", regex=False)].sort_values("log loss")
print("\nBest subsets that include specific agents (compare this between runs with and without --old-agents):")
print(agents.head(5)[["size", "accuracy", "AUC", "log loss", "covariates"]].to_string(index=False, float_format="%.4f"))

print(f"\nNote: from fold to fold, accuracy varies by about {res['accuracy sd'].mean() * 100:.1f} points "
      f"and log loss by about {res['log loss sd'].mean():.4f}.")

# =============================================================================
# 5. Optional: what did the model learn about each agent? (--coefs)
# =============================================================================
if "--coefs" in args and not OLD_AGENTS:
    import statsmodels.api as sm
    REF, MIN_ROUNDS = "omen", 5000

    # rare agents (and Omen, the baseline) are left out of the fit: they count as "baseline"
    agent_cols = [c for c in ag.columns if not c.endswith(f"_{REF}") and df[c].sum() >= MIN_ROUNDS]
    rare = [c for c in ag.columns if not c.endswith(f"_{REF}") and df[c].sum() < MIN_ROUNDS]
    print(f"\n{len(rare)} rare agent columns (< {MIN_ROUNDS:,} rounds) merged into the {REF.title()} baseline: "
          f"{[c.replace('agent_', '') for c in rare]}")

    buy = pd.get_dummies(df["buy_matchup"].astype(str), prefix="buy", drop_first=True, dtype=float)
    X = sm.add_constant(pd.concat([df[["loadout_gap", "elo_gap"]], buy, df[agent_cols]], axis=1).astype(float))
    X = X.loc[:, X.std() > 0].assign(const=1.0)        # drop columns that never vary

    # drop any column that is an exact combination of earlier ones (checked on the small X'X matrix)
    G, keep, dependent = X.values.T @ X.values, [], []
    for j, c in enumerate(X.columns):
        idx = keep + [j]
        if np.linalg.matrix_rank(G[np.ix_(idx, idx)], tol=1e-6 * np.abs(G).max()) == len(idx):
            keep.append(j)
        else:
            dependent.append(c)
    if dependent:
        print(f"Redundant columns dropped from the fit: {dependent}")
    X = X.iloc[:, keep]

    fit = sm.Logit(df["def_win"].astype(float), X).fit(
        method="newton", maxiter=100, disp=0,
        cov_type="cluster", cov_kwds={"groups": pd.factorize(match_id)[0]})

    rows = []
    for c in agent_cols:
        if c not in fit.params:
            continue
        side, agent = c.split("_")[1], c.split("_", 2)[2]
        sign = 1 if side == "def" else -1          # express as: effect for the team playing the agent
        b, se = sign * fit.params[c], fit.bse[c]
        rows.append({"agent": agent, "side": side, "rounds": int(df[c].sum()),
                     "pp": b / 4 * 100, "lo": (b - 1.96 * se) / 4 * 100, "hi": (b + 1.96 * se) / 4 * 100})
    t = pd.DataFrame(rows)
    wide = t.pivot(index="agent", columns="side", values=["pp", "lo", "hi"])
    wide["def_minus_att"] = wide[("pp", "def")] - wide[("pp", "att")]
    print(f"\nAGENT EFFECTS, compared with {REF.title()} (and rare agents) on the same side, "
          "controlling for loadout, buy matchup and Elo.")
    print("Percentage points of round win chance for the team playing the agent (approx., near 50%).")
    print("lo/hi = 95% interval with errors clustered by match.\n")
    print(wide.sort_values("def_minus_att", ascending=False).round(2).to_string())