"""Radio realism knobs for Mininet-WiFi / wmediumd (Phase 4b).

By default the simulated radio is ideal: no fading, and wmediumd's packet
error table (signal_table_ieee80211ax, an ideal receiver with -91 dBm noise)
keeps 54 Mbit/s error-free down to about -69 dBm. Real indoor links lose
speed much earlier, so being a "sticky client" costs almost nothing here.

Two knobs, both without touching the Mininet-WiFi code:

  fading_db   wmediumd's fading coefficient: per-frame random signal
              variation (dB). Passed to Mininet_wifi(fading_cof=...).
  margin_db   receiver margin: wmediumd uses a copy of the error table
              shifted by margin_db, i.e. the radio needs margin_db more
              signal for the same error rate (a typical consumer client
              instead of an ideal receiver).

Usage in a script that builds the network:
    from radio import use_margin
    use_margin(6)                      # before net.build()
    net = Mininet_wifi(..., fading_cof=6)
"""

import os
import tempfile

import mn_wifi.wmediumdConnector as wmc

TABLE = "data/signal_table_ieee80211"  # wmediumd appends "ax" to the -x argument
_orig_resource_filename = wmc.pkg_resources.resource_filename


def shifted_table(margin_db, out_dir=None):
    """Write the 11g/ax error table shifted by margin_db dB; return the -x prefix."""
    src = _orig_resource_filename("mn_wifi", TABLE) + "ax"
    rows, header = {}, []
    with open(src) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                header.append(line)
                continue
            parts = line.split()
            rows[int(parts[0])] = parts[1:13]
    lo, hi = min(rows), max(rows)
    out_dir = out_dir or tempfile.mkdtemp(prefix="radio_")
    prefix = os.path.join(out_dir, "signal_table_margin%d_" % margin_db)
    with open(prefix + "ax", "w") as f:
        f.write("# %s shifted by %d dB (receiver margin)\n" % (os.path.basename(src), margin_db))
        f.writelines(h for h in header if h.startswith("#"))
        for s in range(lo, hi + margin_db + 1):
            per = rows[max(lo, min(hi, s - margin_db))] if s - margin_db <= hi else ["0"] * 12
            f.write("%d\t%s\n" % (s, "\t".join(per)))
    return prefix


def use_margin(margin_db):
    """Make wmediumd load the shifted table for the next network started."""
    if not margin_db:
        wmc.pkg_resources.resource_filename = _orig_resource_filename
        return None
    prefix = shifted_table(margin_db)

    def resource_filename(pkg, name):
        if pkg == "mn_wifi" and name == TABLE:
            return prefix
        return _orig_resource_filename(pkg, name)

    wmc.pkg_resources.resource_filename = resource_filename
    return prefix
