#!/usr/bin/env python
"""Phase 4b: measure speed vs signal strength for several radio settings.

One AP, one station placed at fixed distances so its model signal is
-50 ... -85 dBm, a 5 s TCP iperf at each. Repeated for each (fading, margin)
setting from radio.py. The goal is a setting where the speed falls with the
signal roughly like real 802.11g indoors (full speed down to about -65 dBm,
roughly a third at -75, a few Mbit/s at -80).

Usage (needs root, about 8 minutes):
    sudo ~/mininet-wifi-env/bin/python simulation/radio_check.py
Output: data/radio_check.csv and a table on screen.
"""

import csv
import os
import re
import sys
import time

from mininet.log import setLogLevel
from mn_wifi.link import wmediumd
from mn_wifi.net import Mininet_wifi
from mn_wifi.wmediumdConnector import interference

from radio import use_margin
from topology_2ap import PASSWD, SSID

SETTINGS = [(0, 0), (6, 0), (10, 0), (0, 6), (6, 6)]  # (fading_db, margin_db)
TARGETS = [-50, -60, -65, -70, -75, -80, -85]
SERVER_IP = "10.0.0.100"
AP_POS = (10.0, 50.0)


def distance_for(sta, ap, rssi):
    lo, hi = 0.5, 400.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if sta.wintfs[0].get_rssi(ap.wintfs[0], mid) > rssi:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def link(sta):
    out = sta.cmd("iw dev sta1-wlan0 link")
    sig = re.search(r"signal:\s*(-?\d+)", out)
    rate = re.search(r"tx bitrate:\s*([\d.]+)", out)
    return ("Connected" in out, int(sig.group(1)) if sig else None,
            float(rate.group(1)) if rate else None)


def iperf(sta, seconds=5):
    out = sta.cmd("iperf -c %s -t %d -y C 2>/dev/null | tail -1" % (SERVER_IP, seconds))
    parts = out.strip().split(",")
    return round(float(parts[8]) / 1e6, 2) if len(parts) >= 9 else 0.0


def run_setting(fading, margin):
    use_margin(margin)
    net = Mininet_wifi(link=wmediumd, wmediumd_mode=interference, fading_cof=fading)
    ap = net.addAccessPoint("ap1", mac="00:00:00:00:00:01", ssid=SSID, mode="g", channel="1",
                            position="%.1f,%.1f,0" % AP_POS, encrypt="wpa2", passwd=PASSWD,
                            failMode="standalone")
    sta = net.addStation("sta1", mac="00:00:00:00:00:10", ip="10.0.0.10/8",
                         position="%.1f,%.1f,0" % (AP_POS[0] + 5, AP_POS[1]),
                         scan_freq="2412", freq_list="2412")
    h1 = net.addHost("h1", ip=SERVER_IP + "/8")
    net.setPropagationModel(model="logDistance", exp=3.5)
    net.configureNodes()
    net.addLink(h1, ap)
    net.build()
    ap.start([])
    rows = []
    try:
        for _ in range(40):
            if link(sta)[0]:
                break
            time.sleep(0.5)
        h1.cmd("iperf -s > /dev/null 2>&1 &")
        for target in TARGETS:
            d = distance_for(sta, ap, target)
            sta.setPosition("%.2f,%.2f,0" % (AP_POS[0] + d, AP_POS[1]))
            time.sleep(4)  # let rate control settle
            thr = iperf(sta)
            ok, sig, rate = link(sta)
            row = {"fading_db": fading, "margin_db": margin, "target_dbm": target,
                   "distance_m": round(d, 1), "connected": int(ok), "rssi_iw": sig,
                   "tx_bitrate_mbps": rate, "throughput_mbps": thr}
            rows.append(row)
            print("  fading %2d  margin %d  %4d dBm  d=%5.1f m  link %-5s rssi %4s  rate %5s  thr %5.1f"
                  % (fading, margin, target, d, ok, sig, rate, thr), flush=True)
    finally:
        net.stop()
        use_margin(0)
    return rows


def main():
    if os.geteuid() != 0:
        sys.exit("Mininet-WiFi needs root: sudo ~/mininet-wifi-env/bin/python simulation/radio_check.py")
    setLogLevel("warning")
    rows = []
    for fading, margin in SETTINGS:
        print("=== fading %d dB, margin %d dB" % (fading, margin), flush=True)
        rows += run_setting(fading, margin)
        os.system("mn -c > /dev/null 2>&1")
    data = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    out = os.path.join(data, "radio_check.csv")
    os.makedirs(data, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    uid, gid = os.environ.get("SUDO_UID"), os.environ.get("SUDO_GID")
    if uid and gid:
        os.chown(out, int(uid), int(gid))

    print("\nThroughput (Mbit/s) by signal; columns = (fading dB, margin dB)")
    print("%8s " % "signal" + " ".join("%9s" % ("(%d,%d)" % s) for s in SETTINGS))
    for t in TARGETS:
        cells = [next((r["throughput_mbps"] for r in rows
                       if (r["fading_db"], r["margin_db"]) == s and r["target_dbm"] == t), None)
                 for s in SETTINGS]
        print("%8d " % t + " ".join("%9s" % ("-" if c is None else "%.1f" % c) for c in cells))
    print("\nWrote %s" % out)


if __name__ == "__main__":
    main()
