#!/usr/bin/env python
"""Phase 4: train the forest used by the live controller and save it.

Trains on every Phase 2 session in data/ (with the same 2 dB measurement noise
as the Phase 3 evaluation) and writes models/live/forest.joblib. The live runs
use new seeds (101+), so the model never steers a walk it was trained on.

Usage:
    ~/mininet-wifi-env/bin/python models/train_live_model.py [--noise-db 2]
"""

import argparse
import os
import sys

import joblib
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import add_features, load_sessions  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="models/live/forest.joblib")
    parser.add_argument("--noise-db", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    raw, _ = load_sessions(args.data)
    df, cols = add_features(raw, noise_db=args.noise_db, seed=args.seed)
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                   random_state=args.seed, n_jobs=-1)
    model.fit(df[cols], df["target"])
    model.n_jobs = 1  # live use predicts one row per second; threads only add latency

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump({"model": model, "features": cols, "noise_db": args.noise_db,
                 "sessions": sorted(df["session"].unique())}, args.out)
    print("Trained on %d sessions (%d rows), wrote %s"
          % (df["session"].nunique(), len(df), args.out))


if __name__ == "__main__":
    main()
