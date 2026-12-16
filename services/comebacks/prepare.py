"""Rebuild the study CSV from two local ChainCC team exports."""

import argparse
from pathlib import Path

import pandas as pd

from .study import FEATURES, TARGET


def rebuild(rows):
    if rows.gamelength.isna().any():
        raise ValueError("Missing game duration.")
    if rows["game_id"].isna().any() or not rows.side.isin(["Blue", "Red"]).all():
        raise ValueError("Missing game or invalid side.")
    teams = rows.set_index(["game_id", "side"])
    if not teams.index.is_unique:
        raise ValueError("Duplicate team snapshot.")
    blue = teams.xs("Blue", level="side").sort_index()
    red = teams.xs("Red", level="side").sort_index()
    if not blue.index.equals(red.index):
        raise ValueError("Each game needs both sides.")
    for key in ["date", "league", "patch", "gamelength"]:
        if not blue[key].equals(red[key]):
            raise ValueError(f"Team rows disagree on {key}.")
    if not rows.result.isin([True, False]).all() or (blue.result == red.result).any():
        raise ValueError("A game must have exactly one winner.")
    for minute in (10, 15):
        gold = f"goldat{minute}"
        gap = f"golddiffat{minute}"
        if not ((blue[gold] - red[gold] == blue[gap]) & (blue[gap] == -red[gap])).all():
            raise ValueError("Gold differences disagree with team totals.")
    for field in ["xpdiffat15", "csdiffat15"]:
        if (blue[field] != -red[field]).any():
            raise ValueError(f"Conflicting values for {field}.")

    # A zero score is legal. Two zero gold totals indicate a missing snapshot.
    valid = (blue.gamelength > 900) & (blue.golddiffat15 != 0)
    for team in [blue, red]:
        valid &= (team.goldat10 > 0) & (team.goldat15 > team.goldat10)
    retained = rows.game_id.isin(blue.index[valid])
    trailing = rows.loc[retained & (rows.golddiffat15 < 0)].copy()
    trailing["gold_deficit_15"] = -trailing.golddiffat15
    trailing["gold_swing_10_15"] = trailing.golddiffat15 - trailing.golddiffat10
    trailing[TARGET] = trailing.result.astype(int)
    renamed = trailing.rename(columns={
        "xpdiffat15": "xp_diff_15", "csdiffat15": "cs_diff_15",
        "killsat15": "kills_15", "deathsat15": "deaths_15",
    })
    fields = ["game_id", "date", "league", "patch", *FEATURES, TARGET]
    return renamed[fields].sort_values(["date", "game_id"], ignore_index=True)


def exports(directory):
    return pd.concat([
        pd.read_csv(directory / f"chaincc-teams-{year}.csv.gz",
                    encoding="utf-8-sig", dtype={"patch": "string"}, low_memory=False)
        for year in [2025, 2026]
    ], ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    games = rebuild(exports(args.source))
    games.to_csv(args.destination, index=False, mode="x", lineterminator="\n")
    print(f"Wrote {len(games):,} games to {args.destination}")
