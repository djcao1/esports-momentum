"""
validate_pilot.py - checks the demo parser against last week's sneakyzero tables
for one map: same round winners? same equipment values?

Usage:
    python validate_pilot.py data rounds_pilot.csv              (finds MOUZ NXT vs Ursa)
    python validate_pilot.py data rounds/<file>.csv mouz ursa   (any two team-name pieces)
"data" = the folder with full_rounds / full_team_round_economy / full_maps parquets.
"""
import sys
import pandas as pd

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
PILOT = sys.argv[2] if len(sys.argv) > 2 else "rounds_pilot.csv"
TEAM_A, TEAM_B = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("mouz", "ursa")

rounds = pd.read_parquet(f"{DATA}/full_rounds.parquet")
econ = pd.read_parquet(f"{DATA}/full_team_round_economy.parquet")
pilot = pd.read_csv(PILOT)

# ---- demo side: one map, sides normalized to "ct"/"t" -------------------------
if "file" in pilot and pilot["file"].nunique() > 1:
    first = pilot["file"].iloc[0]
    print(f"{PILOT} has {pilot['file'].nunique()} maps, checking the first: {first}")
    pilot = pilot[pilot["file"] == first]
side_map = {"2": "t", "3": "ct", "T": "t", "CT": "ct", "t": "t", "ct": "ct"}
pilot["winner_side"] = pilot["winner"].astype(str).str.strip().map(lambda w: side_map.get(w, side_map.get(w.upper())))
pilot_map = str(pilot.get("map", pilot.get("map_from_name", pd.Series(["?"]))).iloc[0]).replace("de_", "").lower()

# ---- sneakyzero side: find the map with both teams (and the same map name) ----
econ["team"] = econ["team_name_resolved"].fillna(econ["roster_uid"]).astype(str)
has = lambda s: econ[econ["team"].str.lower().str.contains(s.lower(), regex=False)]["map_uid"].unique()
cands = sorted(set(has(TEAM_A)) & set(has(TEAM_B)))
names = rounds.drop_duplicates("map_uid").set_index("map_uid")["map_name"]
same_map = [m for m in cands if str(names.get(m, "")).replace("de_", "").lower() == pilot_map]
print(f"sneakyzero maps with '{TEAM_A}' and '{TEAM_B}': {len(cands)}; on {pilot_map}: {len(same_map)}")
if not same_map:
    print("No match found. Team names in sneakyzero that look close:")
    print(sorted(t for t in econ["team"].unique() if TEAM_A.lower() in t.lower() or TEAM_B.lower() in t.lower()))
    sys.exit()

best = None
for uid in same_map:   # if a series played the map twice, pick the one whose winners agree best
    sz = rounds[rounds["map_uid"] == uid].sort_values("round_num")[["round_num", "winner_side"]]
    m = pilot.merge(sz, left_on="round_idx", right_on="round_num", suffixes=("_demo", "_sz"))
    agree = (m["winner_side_demo"] == m["winner_side_sz"]).mean() if len(m) else 0
    if best is None or agree > best[1]:
        best = (uid, agree, len(sz))
uid, _, n_sz = best
print(f"Using map_uid {uid}: {n_sz} rounds in sneakyzero vs {len(pilot)} in the demo\n")

# ---- 1. round winners ---------------------------------------------------------
sz = rounds[rounds["map_uid"] == uid][["round_num", "winner_side"]]
w = pilot.merge(sz, left_on="round_idx", right_on="round_num", how="outer", suffixes=("_demo", "_sz"))
w["same"] = w["winner_side_demo"] == w["winner_side_sz"]
print(f"1. ROUND WINNERS: {w['same'].sum()}/{len(w)} rounds agree")
if not w["same"].all():
    print(w.loc[~w["same"], ["round_idx", "round_num", "winner_side_demo", "winner_side_sz"]].to_string(index=False))
    print("   (if every round is off by one, the round numbering is shifted, not wrong)")

# ---- 2. economy, per side -----------------------------------------------------
pairs = [("equip_value", "team_current_equip_value", "equipment after buying"),
         ("money_left", "team_balance", "money left after buying"),
         ("carry_value", "team_round_start_equip_value", "gear carried over")]
e = econ[econ["map_uid"] == uid]
print("\n2. ECONOMY (demo minus sneakyzero, per team-round)")
for demo_col, sz_col, label in pairs:
    if sz_col not in e or f"ct_{demo_col}" not in pilot:
        print(f"   {label}: column missing on one side, skipped")
        continue
    diffs = []
    for s in ("ct", "t"):
        d = pilot[["round_idx", f"{s}_{demo_col}"]].merge(
            e[e["side"] == s][["round_num", sz_col]], left_on="round_idx", right_on="round_num")
        diffs.append(d[f"{s}_{demo_col}"] - d[sz_col])
    d = pd.concat(diffs).dropna()
    exact = (d == 0).mean() * 100
    print(f"   {label:24s} n={len(d):3d}  exact {exact:5.1f}%  "
          f"median diff {d.median():7.0f}  max |diff| {d.abs().max():7.0f}")

print("\nHow to read this: winners should agree 100%. Economy should be exact or off by a")
print("small constant (e.g. a different tick for the snapshot). Big, random gaps = a bug.")