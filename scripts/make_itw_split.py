"""Experiment E: make In-the-Wild usable for TRAINING without leaking into its own test set.

In-the-Wild (ITW) is the only corpus here with modern, real-world fakes. The default pipeline keeps it
evaluation-only (partition "external"). This script splits ITW **by speaker** into train / dev / test so a
model can learn from part of it and still be tested on speakers it has never heard.

  * Whole speakers go to one partition only (no speaker appears in two partitions).
  * ASVspoof rows are copied through unchanged.
  * The split is deterministic for a given --seed.

Usage:
  python scripts/make_itw_split.py --manifest data/manifest.csv --out data/manifest_itw_mixed.csv
Then train with one of configs/experiments/expE_*.yaml (they set data.never_train: [] on purpose).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.splits import assign_group_partitions  # noqa: E402


def make_itw_split(df: pd.DataFrame, fractions=(0.6, 0.15, 0.25), seed: int = 1337) -> pd.DataFrame:
    itw_mask = df["dataset"] == "InTheWild"
    if not itw_mask.any():
        raise ValueError("manifest has no InTheWild rows")
    itw = df[itw_mask].copy()
    # Group by speaker; fall back to the clip itself if a speaker id is missing.
    itw["_grp"] = itw["speaker_id"].astype(str).where(itw["speaker_id"].astype(str).str.strip() != "", itw["source_id"])
    if itw["_grp"].nunique() < 3:
        raise ValueError("need at least 3 distinct speakers/groups to make train/dev/test")
    itw = assign_group_partitions(itw, group_col="_grp", fractions=fractions,
                                  names=("train", "dev", "test"), seed=seed).drop(columns="_grp")
    out = pd.concat([df[~itw_mask], itw], ignore_index=True)
    return out


def verify(df: pd.DataFrame) -> None:
    itw = df[df["dataset"] == "InTheWild"]
    spk = itw.assign(_g=itw["speaker_id"].astype(str).where(itw["speaker_id"].astype(str).str.strip() != "", itw["source_id"]))
    per = spk.groupby("_g")["partition"].nunique()
    if (per > 1).any():
        raise AssertionError(f"{int((per > 1).sum())} speakers appear in more than one partition")
    for part in ("train", "dev", "test"):
        sub = itw[itw["partition"] == part]
        if sub.empty or sub["label"].nunique() < 2:
            raise ValueError(f"In-the-Wild {part} partition is empty or single-class; try another --seed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fractions", default="0.6,0.15,0.25", help="train,dev,test by speaker")
    ap.add_argument("--seed", type=int, default=1337)
    a = ap.parse_args()
    df = pd.read_csv(a.manifest, dtype=str, keep_default_na=False)
    fr = tuple(float(x) for x in a.fractions.split(","))
    out = make_itw_split(df, fr, a.seed)
    verify(out)
    out.to_csv(a.out, index=False)
    print(out.groupby(["dataset", "partition", "label"]).size())
    n_spk = out[out.dataset == "InTheWild"].groupby("partition")["speaker_id"].nunique()
    print("\nInTheWild speakers per partition:\n", n_spk.to_string())
    print(f"\nwritten {a.out}")
