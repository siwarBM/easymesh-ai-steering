#!/usr/bin/env python
"""Phase 4: compare steering policies on the live runs (data/live_*.csv).

Only walks that every policy completed are compared, so each policy is scored
on exactly the same walks (paired comparison).

Per policy
  thr_mean          mean sta1 throughput over all seconds (Mbit/s)
  thr_near_x        mean throughput within +/-10 s of a crossover (where the
                    stronger AP changes); this is where steering matters
  on_weaker_s       seconds on the AP that is weaker (noise-free model signal)
  sticky_s          seconds on an AP that is >= 5 dB weaker than the other
  handovers         association changes
  no_link_s         seconds with no association
  low_thr_s         seconds below 5 Mbit/s (stalls, including handover gaps)

Usage:
    ~/mininet-wifi-env/bin/python models/compare_live.py
"""

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

NEAR_S = 10
STICKY_DB = 5
LOW_MBPS = 5


def load(data_dir):
    frames = []
    for p in sorted(glob.glob(os.path.join(data_dir, "live_*_s[0-9][0-9][0-9][0-9].csv"))):
        frames.append(pd.read_csv(p))
    if not frames:
        raise SystemExit("No live runs in %s/. Run simulation/run_steering.sh first." % data_dir)
    return pd.concat(frames, ignore_index=True)


def near_crossover(s):
    best = s["best_ap_now"].tolist()
    ts = s["t"].to_numpy()
    near = np.zeros(len(s), dtype=bool)
    for i in range(1, len(best)):
        if best[i] != best[i - 1]:
            near |= np.abs(ts - ts[i]) <= NEAR_S
    return near


def metrics(s):
    thr = pd.to_numeric(s["throughput_mbps"], errors="coerce").fillna(0)
    gap = s["rssi_ap2"] - s["rssi_ap1"]
    on1, on2 = s["assoc_ap"] == "ap1", s["assoc_ap"] == "ap2"
    near = near_crossover(s)
    return {
        "seconds": len(s),
        "thr_sum": float(thr.sum()),
        "thr_near_sum": float(thr[near].sum()), "near_s": int(near.sum()),
        "on_weaker_s": int((on1 & (gap > 0)).sum() + (on2 & (gap < 0)).sum()),
        "sticky_s": int((on1 & (gap >= STICKY_DB)).sum() + (on2 & (gap <= -STICKY_DB)).sum()),
        "handovers": int(s["handover"].sum()),
        "no_link_s": int((s["assoc_ap"] == "-").sum()),
        "low_thr_s": int((thr < LOW_MBPS).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="models/results/phase4_live.json")
    args = parser.parse_args()

    df = load(args.data)
    policies = [p for p in ("baseline", "greedy_hold", "forest_hold")
                if p in set(df["policy"])]
    sessions = sorted(set.intersection(*(set(df[df["policy"] == p]["session"])
                                         for p in policies)))
    if not sessions:
        raise SystemExit("No walk was completed by every policy yet.")

    per_walk, totals = {}, {}
    for p in policies:
        acc = None
        for name in sessions:
            m = metrics(df[(df["policy"] == p) & (df["session"] == name)].sort_values("t"))
            per_walk.setdefault(name, {})[p] = round(m["thr_sum"] / m["seconds"], 2)
            acc = m if acc is None else {k: acc[k] + m[k] for k in acc}
        totals[p] = {
            "thr_mean": round(acc["thr_sum"] / acc["seconds"], 2),
            "thr_near_x": round(acc["thr_near_sum"] / acc["near_s"], 2) if acc["near_s"] else None,
            "on_weaker_s": acc["on_weaker_s"], "sticky_s": acc["sticky_s"],
            "handovers": acc["handovers"], "no_link_s": acc["no_link_s"],
            "low_thr_s": acc["low_thr_s"], "seconds": acc["seconds"],
        }

    print("\nWalks compared: %d (%s)" % (len(sessions), ", ".join(sessions)))
    print("\n%-12s %9s %11s %12s %9s %10s %8s %10s" % (
        "policy", "thr_mean", "thr_near_x", "on_weaker_s", "sticky_s",
        "handovers", "no_link", "low_thr_s"))
    for p, r in totals.items():
        print("%-12s %9.2f %11s %12d %9d %10d %8d %10d" % (
            p, r["thr_mean"], "%.2f" % r["thr_near_x"] if r["thr_near_x"] else "-",
            r["on_weaker_s"], r["sticky_s"], r["handovers"], r["no_link_s"], r["low_thr_s"]))

    print("\nMean throughput per walk (Mbit/s):")
    print("%-8s " % "walk" + " ".join("%12s" % p for p in policies))
    for name, row in per_walk.items():
        print("%-8s " % name + " ".join("%12.2f" % row[p] for p in policies))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"walks": sessions, "near_window_s": NEAR_S, "sticky_db": STICKY_DB,
                   "low_thr_mbps": LOW_MBPS, "totals": totals, "per_walk": per_walk},
                  f, indent=2)
    print("\nWrote %s" % args.out)


if __name__ == "__main__":
    main()
