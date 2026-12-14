#!/usr/bin/env python
"""Phase 4: one live session in which a steering policy decides sta1's AP.

The scenario (AP layout, load stations, sta1's walk) comes from the same
generator as Phase 2, so the same --seed gives the same walk for every policy.
Use seeds that are not in the training data (the runner uses 101+).

Policies
  baseline      wpa_supplicant roams on its own (bgscan, -60 dBm, 5 dB margin);
                the controller only watches. Same behaviour as Phase 2.
  greedy_hold   controller picks the AP with the stronger measured signal and
                switches after that choice has held for HOLD seconds.
  forest_hold   controller asks the Phase 3 forest which AP will be strongest
                in 3 s, with the same HOLD rule.

Both controller policies also keep a client at least DWELL s after a switch
unless the other AP is CLEAR_DB stronger: without it, 2 dB measurement noise
near a crossover made the forest switch 3 times in 6 s in the seed-102 test.

For the two controller policies, sta1 follows the controller only: its network
is pinned to the chosen AP's BSSID (wpa_cli bssid), so wpa_supplicant cannot
roam on its own, and a switch is `wpa_cli roam <BSSID>`. This stands in for an
802.11v BSS Transition request that the client always accepts. The controller
sees each AP's signal with 2 dB Gaussian noise, as in the Phase 3 evaluation.

Output: data/live_<policy>_sNNNN.csv (+ .json), same columns as Phase 2 plus
the measured RSSI, the controller's raw and held decision, and steering events.

Usage (needs root; normally run through run_steering.sh):
    sudo ~/mininet-wifi-env/bin/python simulation/steer_live.py --policy forest_hold --seed 101
"""

import argparse
import csv
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
from mininet.log import info, setLogLevel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "models"))
from features import session_features  # noqa: E402
from generate_data import (COLUMNS, LABEL_HORIZON, SERVER_IP, TICK, ap_clients,  # noqa: E402
                           build_network, link_info, make_layout, make_path,
                           model_rssi, parse_iperf, position_at, wait_associated)
from radio import use_margin  # noqa: E402
from topology_2ap import AP_MACS, MESH_FREQS  # noqa: E402

POLICIES = ("baseline", "greedy_hold", "forest_hold")
BSSID = {name: mac for mac, name in AP_MACS.items()}
HOLD = 2           # seconds a new choice must persist before the controller acts
DWELL = 6          # after a switch, stay at least this long (stops ping-pong near a crossover)...
CLEAR_DB = 8       # ...unless the other AP is this much stronger (3 s mean of the measured gap)
STEER_WAIT = 3     # seconds to wait for a requested switch before asking again
LIVE_COLUMNS = COLUMNS + ["policy", "rssi_ap1_meas", "rssi_ap2_meas",
                          "raw_choice", "choice", "steer"]


class Controller:
    """Turns per-second observations into an AP choice (with the hold rule)."""

    def __init__(self, policy, model_path, start_ap):
        self.policy = policy
        self.hist = []
        self.cur, self.run, self.since = start_ap, 0, DWELL
        self.model = self.features = None
        if policy == "forest_hold":
            import joblib
            bundle = joblib.load(model_path)
            self.model, self.features = bundle["model"], bundle["features"]
            self.model.n_jobs = 1

    def decide(self, obs):
        """obs: one row of observations. Returns (raw_choice, held_choice)."""
        self.hist.append(obs)
        if self.policy == "greedy_hold":
            raw = "ap2" if obs["rssi_ap2"] > obs["rssi_ap1"] else "ap1"
        else:
            row = session_features(pd.DataFrame(self.hist)).iloc[[-1]]
            raw = "ap2" if self.model.predict(row[self.features])[0] == 1 else "ap1"
        self.since += 1
        self.run = self.run + 1 if raw != self.cur else 0
        if self.run >= HOLD:
            gaps = [o["rssi_ap2"] - o["rssi_ap1"] for o in self.hist[-3:]]
            gap = sum(gaps) / len(gaps)
            clear = gap > CLEAR_DB if raw == "ap2" else gap < -CLEAR_DB
            if self.since >= DWELL or clear:
                self.cur, self.run, self.since = raw, 0, 0
        return raw, self.cur


def wpa_cli(sta, *args):
    return sta.cmd("wpa_cli -i %s-wlan0 %s" % (sta.name, " ".join(args))).strip()


def steer_to(sta, ap_name):
    """Pin sta's network to ap_name's BSSID and ask it to roam there."""
    mac = BSSID[ap_name]
    wpa_cli(sta, "bssid", "0", mac)
    out = wpa_cli(sta, "roam", mac)
    if "OK" in out:
        return "roam"
    wpa_cli(sta, "reassociate")  # BSS not in the scan table: rescan and join the pinned AP
    return "reassociate"


def run_session(args):
    rng = random.Random(args.seed)           # same draw order as generate_data.py
    noise = np.random.default_rng(args.seed)  # same noise for every policy
    session = "s%04d" % args.seed
    stem = os.path.join(args.out, "live_%s_%s" % (args.policy, session))
    os.makedirs(args.out, exist_ok=True)

    layout = make_layout(rng)
    segs = make_path(rng, args.duration)
    starts = [s[0] for s in segs]
    net, load = build_network(rng, layout, segs[0][2], args.max_load)
    rows, steers = [], []
    try:
        sta1, h1 = net.get("sta1"), net.get("h1")
        aps = {name: net.get(name) for name in ("ap1", "ap2")}
        stations = [sta1] + [net.get(l["name"]) for l in load]

        info("*** Waiting for %d station(s) to associate\n" % len(stations))
        missing = wait_associated(stations)
        if missing:
            info("*** Not associated after 25 s: %s\n" % ", ".join(missing))

        start_ap = link_info(sta1)[0]
        if start_ap == "-":
            start_ap = "ap1"
        ctrl = None
        if args.policy != "baseline":
            ctrl = Controller(args.policy, args.model, start_ap)
            info("*** Controller in charge: pinning sta1 to %s (%s)\n"
                 % (start_ap, wpa_cli(sta1, "bssid", "0", BSSID[start_ap])))

        info("*** Starting traffic\n")
        h1.cmd("iperf -s > /dev/null 2>&1 &")
        for l in load:
            net.get(l["name"]).cmd("iperf -c %s -u -b %dM -t %d > /dev/null 2>&1 &"
                                   % (SERVER_IP, l["udp_mbps"], args.duration + 30))
        sta1.cmd("iperf -c %s -t %d -i 1 -y C > %s.iperf 2>&1 &"
                 % (SERVER_IP, args.duration + 5, stem))

        info("*** %s, walking for %d s (seed %d)\n" % (args.policy, args.duration, args.seed))
        t0 = time.monotonic()
        k, prev_ap, last_steer = 0, None, -99
        while True:
            tick = time.monotonic()
            t = tick - t0
            if t > args.duration:
                break
            x, y, speed, heading = position_at(segs, starts, t)
            sta1.setPosition("%.2f,%.2f,0" % (x, y))
            if t >= k:
                ap, rssi, rate = link_info(sta1)
                r1, d1 = model_rssi(sta1, aps["ap1"])
                r2, d2 = model_rssi(sta1, aps["ap2"])
                m1 = r1 + noise.normal(0, args.noise_db)
                m2 = r2 + noise.normal(0, args.noise_db)
                row = {
                    "session": session, "t": k, "x": round(x, 2), "y": round(y, 2),
                    "speed_mps": round(speed, 2),
                    "heading_deg": "" if heading is None else round(heading, 1),
                    "assoc_ap": ap, "rssi_link": "" if rssi is None else rssi,
                    "tx_bitrate_mbps": "" if rate is None else rate,
                    "rssi_ap1": round(r1, 1), "rssi_ap2": round(r2, 1),
                    "dist_ap1": round(d1, 2), "dist_ap2": round(d2, 2),
                    "ap1_clients": ap_clients(aps["ap1"]),
                    "ap2_clients": ap_clients(aps["ap2"]),
                    "handover": int(prev_ap not in (None, "-") and ap not in ("-", prev_ap)),
                    "policy": args.policy,
                    "rssi_ap1_meas": round(m1, 1), "rssi_ap2_meas": round(m2, 1),
                    "raw_choice": "", "choice": ap, "steer": "",
                }
                if ctrl is not None:
                    thr = parse_iperf(stem + ".iperf")
                    obs = dict(row, rssi_ap1=m1, rssi_ap2=m2,
                               throughput_mbps=thr.get(k, np.nan))
                    raw, choice = ctrl.decide(obs)
                    row["raw_choice"], row["choice"] = raw, choice
                    if ap != "-" and choice != ap and k - last_steer >= STEER_WAIT:
                        row["steer"] = "%s->%s:%s" % (ap, choice, steer_to(sta1, choice))
                        steers.append({"t": k, "from": ap, "to": choice,
                                       "how": row["steer"].split(":")[1]})
                        last_steer = k
                rows.append(row)
                if ap != "-":
                    prev_ap = ap
                if k % 30 == 0:
                    info("  t=%4d s  x=%5.1f  %s %s dBm  choice=%s\n"
                         % (k, x, ap, rssi, row["choice"]))
                k += 1
            time.sleep(max(0.0, TICK - (time.monotonic() - tick)))
    finally:
        info("*** Stopping network\n")
        net.stop()
        finish(rows, steers, stem, args, layout, load)


def finish(rows, steers, stem, args, layout, load):
    thr = parse_iperf(stem + ".iperf")
    by_t = {r["t"]: r for r in rows}
    for r in rows:
        r["throughput_mbps"] = thr.get(r["t"], "")
        r["best_ap_now"] = "ap1" if r["rssi_ap1"] >= r["rssi_ap2"] else "ap2"
        ahead = by_t.get(r["t"] + LABEL_HORIZON)
        r["best_ap_3s"] = "" if ahead is None else (
            "ap1" if ahead["rssi_ap1"] >= ahead["rssi_ap2"] else "ap2")

    with open(stem + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LIVE_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    handovers = sum(r["handover"] for r in rows)
    meta = {
        "session": "s%04d" % args.seed, "seed": args.seed, "policy": args.policy,
        "duration_s": args.duration, "rows": len(rows), "handovers": handovers,
        "steer_requests": steers, "hold_s": HOLD, "dwell_s": DWELL, "clear_db": CLEAR_DB, "noise_db": args.noise_db,
        "model": args.model if args.policy == "forest_hold" else None,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "aps": {name: {"x": x, "y": y} for name, (x, y) in layout.items()},
        "load_stations": load,
        "baseline": {"bgscan": "simple:2:-60:5", "scan_freqs": MESH_FREQS},
        "columns": LIVE_COLUMNS,
    }
    with open(stem + ".json", "w") as f:
        json.dump(meta, f, indent=2)

    if os.path.exists(stem + ".iperf"):
        os.remove(stem + ".iperf")
    uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if uid and gid:
        for p in (stem + ".csv", stem + ".json"):
            os.chown(p, int(uid), int(gid))
    info("*** Wrote %s.csv (%d rows, %d handovers, %d steer requests, throughput for %d s)\n"
         % (stem, len(rows), handovers, len(steers), len(thr)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--duration", type=int, default=300)
    parser.add_argument("--max-load", type=int, default=2)
    parser.add_argument("--noise-db", type=float, default=2.0,
                        help="Gaussian noise on the per-AP RSSI the controller sees (dB)")
    parser.add_argument("--model", default=os.path.join(HERE, "..", "models", "live",
                                                        "forest.joblib"))
    parser.add_argument("--out", default="data")
    parser.add_argument("--margin-db", type=int, default=0,
                        help="receiver margin in dB (Phase 4b radio, see radio.py)")
    args = parser.parse_args()
    if os.geteuid() != 0:
        sys.exit("Mininet-WiFi needs root: run with sudo (see run_steering.sh).")
    if args.policy == "forest_hold" and not os.path.exists(args.model):
        sys.exit("No model at %s. Run models/train_live_model.py first." % args.model)
    setLogLevel("info")
    use_margin(args.margin_db)
    run_session(args)


if __name__ == "__main__":
    main()
