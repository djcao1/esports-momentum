"""
pilot_parse.py - download ONE (or a few) CS2 demos from blanchon/cs2_dataset_demo,
parse them with demoparser2, and build a round-level table:
  round, winner side, win reason, and per-team (CT / T) economy at the end of
  freeze time (after buying): total equipment value, total money left, team names.

Usage (inside your .venv):
    pip install demoparser2 huggingface_hub pandas pyarrow
    python pilot_parse.py              # parse the first demo
    python pilot_parse.py 3            # parse the first 3 demos
    python pilot_parse.py 1 --keep     # keep the .dem file after parsing

Output: rounds_pilot.csv in the current folder (appends one block per map).
The script prints the raw columns it finds, so if a field name differs in your
demoparser2 version you can see what is available and adjust.
"""
import os
import sys
import shutil
import tempfile

import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from demoparser2 import DemoParser

REPO = "blanchon/cs2_dataset_demo"
OUT_CSV = "rounds_pilot.csv"

# Player-level fields we want at the end of each freeze time (after buy)
TICK_PROPS = [
    "team_num",               # 2 = T, 3 = CT
    "team_clan_name",         # team name (e.g. "MOUZ NXT")
    "current_equip_value",    # value of everything the player is holding
    "balance",                # money left after buying
    "is_alive",
]


def list_demos():
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    return sorted(f for f in files if f.endswith(".dem"))


def meta_from_path(path):
    # demos/<shard>/<match_id>/<teamA>-vs-<teamB>-m<N>-<map>.dem
    parts = path.split("/")
    name = parts[-1][:-4]
    match_id = parts[2] if len(parts) >= 4 else ""
    map_name = name.rsplit("-", 1)[-1]
    return {"file": path, "match_id": match_id, "map_from_name": map_name}


def parse_demo(local_path, meta):
    parser = DemoParser(local_path)

    header = parser.parse_header()
    print("  header map:", header.get("map_name"))

    # Round end events: who won each round and why
    rounds = parser.parse_event("round_end")
    print("  round_end columns:", list(rounds.columns))

    # End of freeze time = buying is done, economy for the round is locked in
    freeze = parser.parse_event("round_freeze_end")
    print("  round_freeze_end columns:", list(freeze.columns))

    if rounds.empty or freeze.empty:
        print("  !! no round events found, skipping")
        return pd.DataFrame()

    # Player state at every freeze-end tick
    ticks = parser.parse_ticks(TICK_PROPS, ticks=freeze["tick"].tolist())
    print("  tick columns:", list(ticks.columns))

    rows = []
    freeze_ticks = sorted(freeze["tick"].tolist())
    round_ends = rounds.sort_values("tick").reset_index(drop=True)

    for i, ft in enumerate(freeze_ticks):
        # the round that this freeze period starts = first round_end after it
        after = round_ends[round_ends["tick"] > ft]
        if after.empty:
            continue
        end = after.iloc[0]

        snap = ticks[ticks["tick"] == ft]
        row = {
            **meta,
            "round_idx": i + 1,
            "freeze_end_tick": ft,
            "round_end_tick": int(end["tick"]),
            "winner": end.get("winner"),
            "reason": end.get("reason"),
        }
        for side, num in (("t", 2), ("ct", 3)):
            team = snap[snap["team_num"] == num]
            row[f"{side}_players"] = len(team)
            row[f"{side}_equip_value"] = int(team["current_equip_value"].sum()) if len(team) else None
            row[f"{side}_money_left"] = int(team["balance"].sum()) if len(team) else None
            row[f"{side}_team"] = team["team_clan_name"].mode().iat[0] if len(team) and team["team_clan_name"].notna().any() else None
        rows.append(row)

    return pd.DataFrame(rows)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 1
    keep = "--keep" in sys.argv

    demos = list_demos()
    print(f"{len(demos)} demos in dataset; parsing first {n}")

    tmpdir = tempfile.mkdtemp(prefix="cs2demo_")
    try:
        for path in demos[:n]:
            print(f"\n== {path}")
            # local_dir downloads into our temp folder instead of the global HF cache
            local = hf_hub_download(REPO, path, repo_type="dataset", local_dir=tmpdir)
            size_mb = os.path.getsize(local) / 1e6
            print(f"  downloaded {size_mb:.0f} MB")

            df = parse_demo(local, meta_from_path(path))
            if not df.empty:
                print(df[["round_idx", "winner", "reason", "t_team", "t_equip_value",
                          "ct_team", "ct_equip_value"]].to_string(index=False))
                df.to_csv(OUT_CSV, mode="a", header=not os.path.exists(OUT_CSV), index=False)
                print(f"  -> {len(df)} rounds appended to {OUT_CSV}")

            if not keep:
                os.remove(local)
    finally:
        if not keep:
            shutil.rmtree(tmpdir, ignore_errors=True)
        else:
            print(f"\nDemos kept in {tmpdir}")


if __name__ == "__main__":
    main()