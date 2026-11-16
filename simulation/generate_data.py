#!/usr/bin/env python
"""Phase 2 data generator: one randomized session -> one CSV in data/.

Each session builds the 2-AP EasyMesh network with a random layout, adds a few
static "load" stations, then moves sta1 along a random-waypoint path (walks,
fast moves, pauses, turn-backs) while wpa_supplicant roams on its own (the
RSSI-threshold baseline). Once per second it records one row:

  what sta1's driver sees      assoc_ap, rssi_link, tx_bitrate_mbps
  what the mesh can see        rssi_ap1, rssi_ap2 (sta1's signal from each AP,
                               as EasyMesh STA link metrics would report it),
                               ap1_clients, ap2_clients
  how sta1 moves               x, y, speed_mps, heading_deg
  what it gets                 throughput_mbps (iperf TCP, sta1 -> h1)
  labels                       best_ap_now, best_ap_3s (AP with the strongest
                               signal now / 3 s later)

Raw values only: trends and other features are computed at training time.

Usage (needs root; normally run through run_datagen.sh):
    sudo ~/mininet-wifi-env/bin/python simulation/generate_data.py --seed 1 --duration 300
"""

import argparse
import bisect
import csv
import json
import math
import os
import random
import re
import sys
import time

from mininet.log import info, setLogLevel
from mn_wifi.link import wmediumd
from mn_wifi.net import Mininet_wifi
from mn_wifi.wmediumdConnector import interference

from topology_2ap import AP_MACS, MESH_FREQS, PASSWD, SSID

AREA = (0.0, 120.0, 30.0, 70.0)  # x_min, x_max, y_min, y_max (m)
AP_FREQ = {"ap1": "2412", "ap2": "2437"}
AP_CHANNEL = {"ap1": "1", "ap2": "6"}
SERVER_IP = "10.0.0.100"
LABEL_HORIZON = 3  # seconds ahead for best_ap_3s
TICK = 0.2         # position update period (s)

COLUMNS = ["session", "t", "x", "y", "speed_mps", "heading_deg",
           "assoc_ap", "rssi_link", "tx_bitrate_mbps",
           "rssi_ap1", "rssi_ap2", "dist_ap1", "dist_ap2",
           "ap1_clients", "ap2_clients", "throughput_mbps", "handover",
           "best_ap_now", "best_ap_3s"]


# ---------------------------------------------------------------- path

def make_path(rng, duration):
    """Random-waypoint walk as segments (t0, t1, p0, p1) covering [0, duration]."""
    x_min, x_max, y_min, y_max = AREA
    pos = (rng.uniform(5, 115), rng.uniform(40, 60))
    t, segs = 0.0, []
    while t < duration:
        if segs and segs[-1][2] != segs[-1][3] and rng.random() < 0.3:
            pause = rng.uniform(1, 6)
            segs.append((t, t + pause, pos, pos))
            t += pause
            continue
        nxt = (rng.uniform(x_min + 2, x_max - 2), rng.uniform(y_min + 2, y_max - 2))
        # mostly walking pace, sometimes a fast move
        speed = rng.uniform(3, 5) if rng.random() < 0.1 else rng.uniform(0.5, 2.0)
        dt = max(math.dist(pos, nxt) / speed, TICK)
        segs.append((t, t + dt, pos, nxt))
        t += dt
        pos = nxt
    return segs


def position_at(segs, starts, t):
    """(x, y, speed_mps, heading_deg or None) at time t."""
    i = max(bisect.bisect_right(starts, t) - 1, 0)
    t0, t1, (x0, y0), (x1, y1) = segs[i]
    f = min(max((t - t0) / (t1 - t0), 0.0), 1.0) if t1 > t0 else 1.0
    x, y = x0 + f * (x1 - x0), y0 + f * (y1 - y0)
    if (x0, y0) == (x1, y1):
        return x, y, 0.0, None
    speed = math.dist((x0, y0), (x1, y1)) / (t1 - t0)
    heading = math.degrees(math.atan2(y1 - y0, x1 - x0)) % 360
    return x, y, speed, heading


# ---------------------------------------------------------------- network

def make_layout(rng):
    """AP positions: ap1 somewhere in 20-40 m, ap2 in 80-100 m, both at y=50."""
    return {"ap1": (round(rng.uniform(20, 40), 1), 50.0),
            "ap2": (round(rng.uniform(80, 100), 1), 50.0)}


def build_network(rng, layout, start, max_load):
    net = Mininet_wifi(link=wmediumd, wmediumd_mode=interference)

    info("*** Creating nodes\n")
    aps = {}
    for i, name in enumerate(("ap1", "ap2"), 1):
        aps[name] = net.addAccessPoint(
            name, mac="00:00:00:00:00:%02x" % i, ssid=SSID, mode="g",
            channel=AP_CHANNEL[name], position="%.1f,%.1f,0" % layout[name],
            encrypt="wpa2", passwd=PASSWD, failMode="standalone")

    sta1 = net.addStation(
        "sta1", mac="00:00:00:00:00:10", ip="10.0.0.10/8",
        position="%.2f,%.2f,0" % start[:2],
        bgscan_threshold=-60, s_inverval=2, l_interval=5, bgscan_module="simple",
        scan_freq=MESH_FREQS, freq_list=MESH_FREQS)

    # Static load stations, each locked to one AP's channel so it joins that AP.
    load, n = [], 2
    for ap_name, (ax, ay) in layout.items():
        for _ in range(rng.randint(0, max_load)):
            pos = (ax + rng.choice((-1, 1)) * rng.uniform(3, 10), ay + rng.uniform(-8, 8))
            rate = rng.choice((2, 5, 10))
            net.addStation(
                "sta%d" % n, mac="00:00:00:00:01:%02x" % n, ip="10.0.0.%d/8" % (20 + n),
                position="%.1f,%.1f,0" % pos,
                bgscan_threshold=-60, s_inverval=2, l_interval=5, bgscan_module="simple",
                scan_freq=AP_FREQ[ap_name], freq_list=AP_FREQ[ap_name])
            load.append({"name": "sta%d" % n, "ap": ap_name, "x": round(pos[0], 1),
                         "y": round(pos[1], 1), "udp_mbps": rate})
            n += 1

    h1 = net.addHost("h1", ip=SERVER_IP + "/8")

    info("*** Configuring propagation model\n")
    net.setPropagationModel(model="logDistance", exp=3.5)
    info("*** Configuring nodes\n")
    net.configureNodes()
    net.addLink(aps["ap1"], aps["ap2"])  # wired backhaul
    net.addLink(h1, aps["ap1"])          # traffic sink behind the mesh

    info("*** Starting network\n")
    net.build()
    for ap in aps.values():
        ap.start([])
    return net, load


# ---------------------------------------------------------------- probes

def link_info(sta):
    """(ap_name or '-', rssi_dbm or None, tx_bitrate_mbps or None) from iw."""
    out = sta.cmd("iw dev %s-wlan0 link" % sta.name)
    bssid = re.search(r"Connected to ([0-9a-f:]{17})", out)
    signal = re.search(r"signal:\s*(-?\d+)", out)
    rate = re.search(r"tx bitrate:\s*([\d.]+)", out)
    ap = AP_MACS.get(bssid.group(1), bssid.group(1)) if bssid else "-"
    return (ap, int(signal.group(1)) if signal else None,
            float(rate.group(1)) if rate else None)


def ap_clients(ap):
    out = ap.cmd("iw dev %s-wlan1 station dump | grep -c '^Station'" % ap.name).strip()
    return int(out) if out.isdigit() else None


def model_rssi(sta, ap):
    """sta's signal from ap per the simulator's propagation model (dBm), and distance."""
    d = max(sta.get_distance_to(ap), 0.1)
    return sta.wintfs[0].get_rssi(ap.wintfs[0], d), d


def wait_associated(stations, timeout=25):
    end = time.monotonic() + timeout
    pending = list(stations)
    while pending and time.monotonic() < end:
        pending = [s for s in pending if link_info(s)[0] == "-"]
        if pending:
            time.sleep(0.5)
    return [s.name for s in pending]


def parse_iperf(path):
    """{second: Mbps} from an iperf2 '-y C -i 1' file."""
    thr = {}
    try:
        with open(path) as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 9 or "-" not in parts[6]:
                    continue
                a, b = (float(v) for v in parts[6].split("-"))
                if 0.9 <= b - a <= 1.1:
                    thr[int(round(a))] = round(float(parts[8]) / 1e6, 2)
    except OSError:
        pass
    return thr


# ---------------------------------------------------------------- session

def run_session(args):
    rng = random.Random(args.seed)
    session = "s%04d" % args.seed
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, session + ".csv")
    meta_path = os.path.join(args.out, session + ".json")
    iperf_path = os.path.join(args.out, session + ".iperf")

    layout = make_layout(rng)
    segs = make_path(rng, args.duration)
    starts = [s[0] for s in segs]
    net, load = build_network(rng, layout, segs[0][2], args.max_load)
    rows = []
    try:
        sta1, h1 = net.get("sta1"), net.get("h1")
        aps = {name: net.get(name) for name in ("ap1", "ap2")}
        stations = [sta1] + [net.get(l["name"]) for l in load]

        info("*** Waiting for %d station(s) to associate\n" % len(stations))
        missing = wait_associated(stations)
        if missing:
            info("*** Not associated after 25 s: %s\n" % ", ".join(missing))

        info("*** Starting traffic\n")
        h1.cmd("iperf -s > /dev/null 2>&1 &")
        for l in load:
            net.get(l["name"]).cmd("iperf -c %s -u -b %dM -t %d > /dev/null 2>&1 &"
                                   % (SERVER_IP, l["udp_mbps"], args.duration + 30))
        sta1.cmd("iperf -c %s -t %d -i 1 -y C > %s 2>&1 &"
                 % (SERVER_IP, args.duration + 5, iperf_path))

        info("*** Walking for %d s (seed %d)\n" % (args.duration, args.seed))
        t0 = time.monotonic()
        k, prev_ap = 0, None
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
                rows.append({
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
                })
                if ap != "-":
                    prev_ap = ap
                if k % 30 == 0:
                    info("  t=%4d s  x=%5.1f  %s %s dBm\n" % (k, x, ap, rssi))
                k += 1
            time.sleep(max(0.0, TICK - (time.monotonic() - tick)))
    finally:
        info("*** Stopping network\n")
        net.stop()
        finish(rows, iperf_path, csv_path, meta_path, args, layout, load)


def finish(rows, iperf_path, csv_path, meta_path, args, layout, load):
    thr = parse_iperf(iperf_path)
    by_t = {r["t"]: r for r in rows}
    for r in rows:
        r["throughput_mbps"] = thr.get(r["t"], "")
        r["best_ap_now"] = "ap1" if r["rssi_ap1"] >= r["rssi_ap2"] else "ap2"
        ahead = by_t.get(r["t"] + LABEL_HORIZON)
        r["best_ap_3s"] = "" if ahead is None else (
            "ap1" if ahead["rssi_ap1"] >= ahead["rssi_ap2"] else "ap2")

    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    handovers = sum(r["handover"] for r in rows)
    meta = {
        "session": "s%04d" % args.seed, "seed": args.seed, "duration_s": args.duration,
        "rows": len(rows), "handovers": handovers,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "aps": {name: {"x": x, "y": y, "channel": AP_CHANNEL[name]}
                for name, (x, y) in layout.items()},
        "load_stations": load, "label_horizon_s": LABEL_HORIZON,
        "propagation": {"model": "logDistance", "exp": 3.5},
        "baseline": {"bgscan": "simple:2:-60:5", "scan_freqs": MESH_FREQS},
        "columns": COLUMNS,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    if os.path.exists(iperf_path):
        os.remove(iperf_path)
    # files were written as root; hand them back to the user who ran sudo
    uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if uid and gid:
        for p in (csv_path, meta_path):
            os.chown(p, int(uid), int(gid))
    info("*** Wrote %s (%d rows, %d handovers, throughput for %d s)\n"
         % (csv_path, len(rows), handovers, len(thr)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1,
                        help="random seed; also names the session (s0001)")
    parser.add_argument("--duration", type=int, default=300, help="seconds of walking")
    parser.add_argument("--max-load", type=int, default=2,
                        help="max static load stations per AP (random 0..N)")
    parser.add_argument("--out", default="data", help="output directory")
    args = parser.parse_args()
    if os.geteuid() != 0:
        sys.exit("Mininet-WiFi needs root: run with sudo (see run_datagen.sh).")
    setLogLevel("info")
    run_session(args)


if __name__ == "__main__":
    main()
