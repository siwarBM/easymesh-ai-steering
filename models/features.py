"""Load Phase 2 sessions and build per-second features for steering models.

Only information an EasyMesh controller could have at time t is used:
  - sta1's signal at each AP (STA link metrics), plus its recent trend
  - which AP sta1 is on, its link RSSI and bitrate
  - clients per AP, throughput over the previous second
Position, speed and heading are *not* used by default (a controller does not
know them); pass with_motion=True to include them for comparison.

The per-AP RSSI in the CSVs comes from the simulator's propagation model and
is noise-free. noise_db adds Gaussian measurement noise before any feature is
computed, so trends are computed on noisy values, as they would be in practice.
"""

import glob
import json
import os

import numpy as np
import pandas as pd

LABEL = "best_ap_3s"

BASE_FEATURES = [
    "rssi_ap1", "rssi_ap2", "gap",            # gap = rssi_ap2 - rssi_ap1 (dB)
    "gap_d1", "gap_d3", "gap_ma3",            # gap change over 1 s / 3 s, 3 s mean
    "on_ap2", "rssi_link", "tx_bitrate_mbps",
    "clients_gap", "throughput_prev",
]
MOTION_FEATURES = ["x", "y", "speed_mps", "vx"]


def load_sessions(data_dir="data"):
    """All sNNNN.csv files as one DataFrame, plus their metadata by session."""
    paths = sorted(glob.glob(os.path.join(data_dir, "s[0-9][0-9][0-9][0-9].csv")))
    if not paths:
        raise SystemExit("No session CSVs in %s/. Run simulation/run_datagen.sh first." % data_dir)
    frames, meta = [], {}
    for p in paths:
        frames.append(pd.read_csv(p))
        with open(p[:-4] + ".json") as f:
            m = json.load(f)
        meta[m["session"]] = m
    df = pd.concat(frames, ignore_index=True).sort_values(["session", "t"])
    return df.reset_index(drop=True), meta


def session_features(s):
    """Add feature columns to one session's rows (time-ordered). No noise added here.

    Used for training (add_features) and, row by row, by the live controller
    (simulation/steer_live.py), so both compute features the same way.
    """
    s = s.copy()
    s["gap"] = s["rssi_ap2"] - s["rssi_ap1"]
    s["gap_d1"] = s["gap"].diff(1).fillna(0)
    s["gap_d3"] = s["gap"].diff(3).fillna(0)
    s["gap_ma3"] = s["gap"].rolling(3, min_periods=1).mean()
    s["on_ap2"] = (s["assoc_ap"] == "ap2").astype(int)
    s["rssi_link"] = pd.to_numeric(s["rssi_link"], errors="coerce").ffill().fillna(-90)
    s["tx_bitrate_mbps"] = pd.to_numeric(s["tx_bitrate_mbps"], errors="coerce").ffill().fillna(0)
    s["clients_gap"] = (pd.to_numeric(s["ap2_clients"], errors="coerce").fillna(0)
                        - pd.to_numeric(s["ap1_clients"], errors="coerce").fillna(0))
    thr = pd.to_numeric(s["throughput_mbps"], errors="coerce")
    s["throughput_prev"] = thr.shift(1).fillna(thr.median()).fillna(0)
    heading = pd.to_numeric(s["heading_deg"], errors="coerce")
    s["vx"] = (s["speed_mps"] * np.cos(np.radians(heading))).fillna(0)
    return s


def add_features(df, noise_db=2.0, seed=0, with_motion=False):
    """Return (frame with features and target, feature column list)."""
    rng = np.random.default_rng(seed)
    out = []
    for _, s in df.groupby("session", sort=True):
        s = s.copy()
        if noise_db > 0:
            for col in ("rssi_ap1", "rssi_ap2"):
                s[col] = s[col] + rng.normal(0, noise_db, len(s))
        out.append(session_features(s))
    full = pd.concat(out, ignore_index=True)
    full = full[full[LABEL].isin(["ap1", "ap2"])].reset_index(drop=True)
    full["target"] = (full[LABEL] == "ap2").astype(int)  # 1 = ap2 best in 3 s
    cols = BASE_FEATURES + (MOTION_FEATURES if with_motion else [])
    return full, cols
