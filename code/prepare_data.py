"""Prepare input arrays from raw CSVs in sample map order."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from data_process import preprocess_data
from raw_io import read_csv
from split_train_test import SPLIT, split_s4

MIX = ("H2S_CH4", "H2S_CO2", "H2S_CH4_CO2")
GASES = ("H2S", "CH4", "CO2", "AIR")

UNSEEN = ("20ppb", "50ppb", "50ppm", "100ppm", "150ppm")


def unseen_inputs(n_clusters, edge_sec, all_air):
    from infer_unseen_h2s import recording_inputs

    paths = [Path("data/raw_data/unseen_H2S") / f"{c}.csv" for c in UNSEEN]
    return {
        "X": np.stack([recording_inputs(read_csv(p), n_clusters, edge_sec, all_air) for p in paths]),
        "source_path": np.array([p.as_posix() for p in paths]),
        "source_sha256": np.array([hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]),
    }


def prepare_data(out, *, n_clusters=4, edge_sec=0.2, seed=42):
    source = pd.read_csv("data/sample_map.csv")
    blocks = {}
    with TemporaryDirectory() as tmp:
        for group, frame in source.groupby("group"):
            windows = {}
            for file in frame.raw_csv.unique():
                df = read_csv(file)
                # Exercise the same reader on a one-header copy, including point 1.
                single = Path(tmp) / "single.csv"
                df.to_csv(single, index=False)
                pd.testing.assert_frame_equal(read_csv(single), df, check_exact=True)
                periods = preprocess_data([df], [file], n_clusters, edge_sec, all_air=False)
                for cycle, p in enumerate(periods, 1):
                    windows[file, cycle] = p["R(OHM)_detrended"].to_numpy()
            ordered = frame.sort_values("array_index")
            blocks[group] = np.stack([windows.pop((r.raw_csv, r.cycle))
                                      for r in ordered.itertuples()]).astype("float32")
            if windows:
                raise ValueError(f"Unmapped cycles: {list(windows)}")

    def save(name, value, ref=None):
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if ref is not None:
            np.testing.assert_array_equal(value, np.load(ref))
        np.save(target, value)

    X = np.concatenate([blocks[g] for g in GASES])
    y = np.repeat(np.arange(4), [len(blocks[g]) for g in GASES])
    save("preprocessed/X.npy", X, "data/preprocessed/X.npy")
    save("preprocessed/y.npy", y, "data/preprocessed/y.npy")
    unseen = unseen_inputs(n_clusters, edge_sec, False)
    with np.load("data/preprocessed/unseen_h2s.npz") as saved:
        for key, value in unseen.items():
            np.testing.assert_array_equal(value, saved[key])
    np.savez(out / "preprocessed/unseen_h2s.npz", **unseen)
    for group in MIX:
        name = f"preprocessed_mixed/X_MIX_{group}.npy"
        save(name, blocks[group], Path("data") / name)
    target = out / ("s4" if seed == 42 else f"s4_seed{seed}")
    split_s4(blocks, source, target, seed)
    if seed == 42:
        for part in ("train", "test"):
            for key in (f"X_{part}", f"y_{part}", f"{part}_indices"):
                np.testing.assert_array_equal(np.load(target / f"{key}.npy"),
                                              np.load(SPLIT / f"{key}.npy"))
        pd.testing.assert_frame_equal(pd.read_csv(target / "manifest.csv"),
                                      pd.read_csv(SPLIT / "manifest.csv"))
        print("Matched 320 CV, 50 unseen, 90 mixture and 256+64 S4 inputs and indices.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n_clusters", type=int, default=4)
    parser.add_argument("--edge_sec", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("runs/data"))
    args = parser.parse_args()
    if args.n_clusters < 1 or not np.isfinite(args.edge_sec) or args.edge_sec < 0:
        parser.error("Expected a positive cluster count and a finite nonnegative half-window")
    prepare_data(**vars(args))


if __name__ == "__main__":
    main()
