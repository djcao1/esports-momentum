"""
valorant_pilot.py - quick Valorant version of the CS2 control model.

Data: Kaggle "Valorant Champion Tour 2021-2026 Data" (Ryan Luong, scraped from vlr.gg),
unzipped so that <DATA>/vct_<year>/matches/*.csv exist.

Builds one row per round (DEFENDER's point of view, like CT in CS2):
  loadout value, remaining credits, buy type per team, map, winner.
The data has no per-round side, so sides are inferred from how rounds ended:
  Defused / time expired  -> the winner was defending
  Detonated               -> the winner was attacking
Sides are fixed within a half, so each half gets the majority vote; checked
against the per-map attacker/defender scores in maps_scores.csv.

Then (non-pistol regulation rounds, 5-fold CV grouped by map, logistic regression):
  1. loadout gap only (same baseline as CS2's "equipment gap")
  2. loadout + credits + buy matchup + map
  3. "won last round" odds ratio, before and after controlling for economy

Run:  python valorant_pilot.py data
"""
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
YEARS = range(2021, 2027)
KEY = ["Tournament", "Stage", "Match Type", "Match Name", "Map"]
DEF_WIN = {"Defused", "Time Expiry (No Plant)"}   # only a defender can win this way
ATK_WIN = {"Detonated"}                            # only an attacker can win this way


def money(s):
    """'3.9k' -> 3900"""
    s = s.astype(str).str.strip().str.lower()
    k = s.str.endswith("k")
    v = pd.to_numeric(s.str.rstrip("k"), errors="coerce")
    return np.where(k, v * 1000, v)


# ---------------------------------------------------------------- 1. load
eco, wl, ms = [], [], []
for y in YEARS:
    p = f"{DATA}/vct_{y}/matches"
    try:
        eco.append(pd.read_csv(f"{p}/eco_rounds.csv", low_memory=False).assign(year=y))
        wl.append(pd.read_csv(f"{p}/win_loss_methods_round_number.csv", low_memory=False).assign(year=y))
        ms.append(pd.read_csv(f"{p}/maps_scores.csv", low_memory=False).assign(year=y))
    except FileNotFoundError:
        pass
eco, wl, ms = pd.concat(eco), pd.concat(wl), pd.concat(ms)
KEY = ["year"] + KEY
eco["loadout"] = money(eco["Loadout Value"])
eco["credits"] = money(eco["Remaining Credits"])
eco["buy"] = eco["Type"].str.split(":").str[0].str.strip()
eco = eco.drop_duplicates(KEY + ["Round Number", "Team"])
wl = wl.drop_duplicates(KEY + ["Round Number", "Team"])

# keep maps with exactly two teams in the economy table
nteams = eco.groupby(KEY)["Team"].nunique()
eco = eco.merge(nteams[nteams == 2].rename("n").reset_index(), on=KEY).drop(columns="n")
eco["map_uid"] = eco.groupby(KEY).ngroup()
print(f"{eco['map_uid'].nunique():,} maps, {len(eco) // 2:,} rounds with economy data")

# ---------------------------------------------------------------- 2. sides
r = eco.merge(wl[wl["Outcome"] == "Win"][KEY + ["Round Number", "Team", "Method"]],
              on=KEY + ["Round Number", "Team"], how="left")
r["won"] = (r["Outcome"] == "Win").astype(int)
r["rnd"] = r["Round Number"].astype(int)
r["half"] = np.select([r["rnd"] <= 12, r["rnd"] <= 24], [1, 2], 3)
# +1 = this team was defending, -1 = attacking, 0 = can't tell from this round
r["vote"] = np.select([r["Method"].isin(DEF_WIN), r["Method"].isin(ATK_WIN)], [1, -1], 0)
votes = r[r["half"] < 3].groupby(["map_uid", "Team", "half"])["vote"].sum().rename("v").reset_index()
r = r.merge(votes, on=["map_uid", "Team", "half"], how="left")
# a team's two half-votes must point opposite ways; combine them (half 2 flips sign)
h1 = votes[votes["half"] == 1].set_index(["map_uid", "Team"])["v"]
h2 = votes[votes["half"] == 2].set_index(["map_uid", "Team"])["v"]
score = h1.sub(h2, fill_value=0)                # >0: defended first half
first = np.sign(score).rename("first_def").reset_index()
tot = first.merge(score.rename("s").reset_index(), on=["map_uid", "Team"])
tot["s_all"] = tot["s"] - tot.groupby("map_uid")["s"].transform("sum") + tot["s"]  # s - s_other
tot["first_def"] = np.sign(tot["s_all"])
r = r.merge(tot[["map_uid", "Team", "first_def"]], on=["map_uid", "Team"], how="left")
r = r[r["half"] < 3]                            # regulation only (OT swaps every round)
r["defending"] = np.where(r["first_def"].fillna(0) == 0, np.nan,
                         np.where(r["half"] == 1, r["first_def"] == 1, r["first_def"] == -1))

# check against maps_scores: rounds won as defender per team per map
ms_long = pd.concat([
    ms[KEY + ["Team A", "Team A Defender Score", "Team A Attacker Score"]].set_axis(KEY + ["Team", "def_score", "atk_score"], axis=1),
    ms[KEY + ["Team B", "Team B Defender Score", "Team B Attacker Score"]].set_axis(KEY + ["Team", "def_score", "atk_score"], axis=1)])
chk = (r[r["defending"] == 1].groupby(KEY + ["map_uid", "Team"])["won"].sum()
       .rename("ours").reset_index().merge(ms_long.drop_duplicates(KEY + ["Team"]), on=KEY + ["Team"]))
for col in ("def_score", "atk_score"):
    chk[col] = pd.to_numeric(chk[col], errors="coerce")
either = ((chk["ours"] == chk["def_score"]) | (chk["ours"] == chk["atk_score"])).mean() * 100
decided = r.drop_duplicates(["map_uid", "Team"])["first_def"].fillna(0).ne(0).mean() * 100
print(f"sides decided for {decided:.1f}% of team-maps")
print(f"side check: our defender-side wins equal one of the scraped half scores for {either:.2f}% of "
      f"{len(chk):,} team-maps")
print("  (the scraped 'Attacker'/'Defender' labels are swapped on about half of maps, so we")
print("   check against either one; sides come from defuses/detonations, which can't be swapped)\n")

# ---------------------------------------------------------------- 3. one row per round, defender view
d = r[r["defending"] == 1]
a = r[r["defending"] == 0]
cols = ["map_uid", "rnd"]
df = d[cols + ["Map", "Team", "loadout", "credits", "buy", "won", "half"]].merge(
    a[cols + ["Team", "loadout", "credits", "buy", "won"]], on=cols, suffixes=("_d", "_a"))
df = df[df["won_d"] + df["won_a"] == 1].sort_values(cols).reset_index(drop=True)
df["def_win"] = df["won_d"]
df["loadout_gap"] = (df["loadout_d"] - df["loadout_a"]) / 1000
df["credits_gap"] = (df["credits_d"] - df["credits_a"]) / 1000
df["buy_matchup"] = df["buy_d"] + "_v_" + df["buy_a"]

# won last round (by the defending team), within the same half
prev = r[["map_uid", "Team", "rnd", "won"]].copy()
prev["rnd"] += 1
df = df.merge(prev.rename(columns={"Team": "Team_d", "won": "def_won_last"}), on=["map_uid", "Team_d", "rnd"], how="left")

# every regulation round (pistols included) with the map's identifying columns,
# for valorant_v4.py (subset search, Elo, agents, score / streaks)
keys = eco[KEY + ["map_uid"]].drop_duplicates("map_uid")
df.drop(columns="Map").merge(keys, on="map_uid").to_csv("valorant_rounds_all.csv", index=False)

df = df[df["rnd"].between(2, 12) | df["rnd"].between(14, 24)].dropna(subset=["loadout_gap", "credits_gap"])
print(f"{len(df):,} non-pistol regulation rounds from {df['map_uid'].nunique():,} maps "
      f"(defenders win {df['def_win'].mean() * 100:.1f}%)\n")


# ---------------------------------------------------------------- 4. models
def design(cols_):
    parts = []
    for c in cols_:
        parts.append(pd.get_dummies(df[c[2:]], prefix=c[2:], drop_first=True, dtype=float)
                     if c.startswith("C:") else df[[c]].astype(float))
    return pd.concat(parts, axis=1).fillna(0)


def cv(cols_, label):
    X, y = design(cols_).values, df["def_win"].values
    acc, auc, ll = [], [], []
    for tr, te in GroupKFold(5).split(X, y, groups=df["map_uid"]):
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        p = np.clip(m.predict_proba(sc.transform(X[te]))[:, 1], 1e-6, 1 - 1e-6)
        acc.append(accuracy_score(y[te], p > .5)); auc.append(roc_auc_score(y[te], p)); ll.append(log_loss(y[te], p))
    print(f"  {label:42s} accuracy {np.mean(acc):.4f}  AUC {np.mean(auc):.4f}  log loss {np.mean(ll):.4f}")


print("Control model (held-out, 5-fold grouped by map):")
cv(["loadout_gap"], "loadout gap only")
cv(["loadout_gap", "credits_gap"], "+ credits gap")
cv(["loadout_gap", "credits_gap", "C:buy_matchup", "C:Map"], "+ buy matchup + map")


def odds_ratio(cols_):
    X = design(cols_)
    m = LogisticRegression(C=1e6, max_iter=5000).fit(X.values, df["def_win"].values)
    return float(np.exp(m.coef_[0][list(X.columns).index("def_won_last")]))


print("\n'Defender won last round' odds ratio (full data, unscaled):")
print(f"  alone:                          {odds_ratio(['def_won_last']):.2f}")
print(f"  after loadout + credits:        {odds_ratio(['def_won_last', 'loadout_gap', 'credits_gap']):.2f}")
print(f"  after + buy matchup + map:      {odds_ratio(['def_won_last', 'loadout_gap', 'credits_gap', 'C:buy_matchup', 'C:Map']):.2f}")
df.to_csv("valorant_rounds.csv", index=False)
print("\nSaved valorant_rounds.csv")
