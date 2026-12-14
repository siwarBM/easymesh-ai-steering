# EasyMesh AI Steering

An AI-powered client steering system for Wi-Fi EasyMesh networks, built as a personal research project.

## Goal
Replace fixed-threshold client steering (RSSI-based) with a machine learning model that considers multiple network signals (RSSI, throughput, AP load, mobility patterns) to make smarter steering decisions.

## Status
| Phase | What | State |
|---|---|---|
| 1 | Simulator + RSSI-threshold baseline (Mininet-WiFi) | ✅ Done |
| 2 | Data generator: many scenarios → per-second CSV features | ✅ Done |
| 3 | Train a first steering model | ✅ Done |
| 4 | Let the model steer in simulation, compare against the baseline | ✅ First results: steers on time, no throughput gain yet |
| 4b | Realistic radio (data rate falls with signal), rerun the comparison | ✅ Steering now beats the baseline (+1.5 %) |
| 5 | Retrain the forest on realistic-radio data, cut needless handovers | Next |

## Structure
- `simulation/` — Mininet-WiFi topology and scenario scripts
- `models/` — ML model training and evaluation code
- `data/` — Collected network metrics (gitignored, generated locally)
- `docs/` — Notes, references, architecture diagrams, roaming dashboard

## Phase 1: the baseline scenario

`simulation/topology_2ap.py` builds a small EasyMesh-style network in Mininet-WiFi:

```
  ap1 (ch 1, x=30 m) ====== wired backhaul ====== ap2 (ch 6, x=90 m)
        sta1 walks from x=10 m to x=110 m in 30 s
```

- Both APs use the same SSID (`easymesh`) with WPA2, as in a real mesh.
- Signal strength comes from a log-distance propagation model (exponent 3.5), simulated by wmediumd.
- The station roams on its own, the way most clients do today: `wpa_supplicant` background scanning (`bgscan simple`) starts looking for a better AP below **−60 dBm** and only switches when the new AP is at least **5 dB** stronger. This is the RSSI-threshold behaviour the ML model has to beat.
- Scans are limited to the mesh channels (1 and 6), as an 802.11k neighbor report would do. Without this, the simulated radio sweeps every 2.4/5/6 GHz channel, a scan takes about 20 s, and the station never roams.

Run it (Mininet-WiFi needs root):

```bash
sudo ~/mininet-wifi-env/bin/python simulation/topology_2ap.py            # interactive CLI
sudo ~/mininet-wifi-env/bin/python simulation/topology_2ap.py --no-cli   # walk, log, exit
sudo ~/mininet-wifi-env/bin/python simulation/topology_2ap.py --no-cli --wpa-log /path/sta1_wpa.log
```

`--no-cli` prints, once per second: time, station position, the AP it is connected to, and its RSSI. `--wpa-log` also writes the `wpa_supplicant` debug log and prints the scan results every 5 s.

### Baseline result

ap2 becomes the stronger AP at x = 60 m (t ≈ 15 s). The station switches to ap2 only at x ≈ 75 m (t = 19 s): about **4 s / 15 m late**, because ap2 was not yet 5 dB stronger. That lag is the "sticky client" problem in miniature, and it is what the steering model should remove.

## Roaming dashboard

[`docs/roaming_dashboard.html`](docs/roaming_dashboard.html) is a self-contained page for checking simulation runs second by second. Download it and open it in a browser; no install or server is needed. 
![Roaming dashboard: run summaries, signal over time and corridor position](docs/img/roaming_overview.png)

*Run 2 (blue) never roams: it stays on ap1 down to −82 dBm. Run 3 (orange) roams to ap2 at t = 19 s, about 4 s after ap2 became the better AP (green band).*

It contains three runs:

| Run | Setup | Result |
|---|---|---|
| 1 | Open APs | Linked late (t = 7 s), never roamed |
| 2 | WPA2 APs | Same as run 1: scans took 7–20 s |
| 3 | WPA2 + scans limited to ch 1 and 6 | Linked at t = 0, roamed to ap2 at t = 19 s |

What it shows:

- **Run summaries.** For each run: when the station first connected, how many handovers it made, and how many seconds it spent *sticky* (on one AP while the other was at least the roam margin stronger), *weak* (below −60 dBm) or with no link.
- **Signal over time.** The station's RSSI for the two compared runs, the −60 dBm bgscan threshold, and the signal the station *would* get from each AP at its position. Those model curves use the log-distance model with its 1 m reference fitted from the measured samples; they match the measured ap1 signal within about 1 dB. A shaded band marks where ap2 is the better AP.
- **Corridor view.** The 0–120 m corridor with both APs, where the station is at the selected second, and a line to the AP it is connected to. A time slider and hover on the chart move it.
- **Second-by-second table.** Position, each run's AP and RSSI, the difference between runs, the modelled signal from ap1 and ap2, the better AP, and an OK / Weak / Sticky / No-link verdict per run. With `--wpa-log` runs, it also shows the scan results. Clicking a row moves the chart and corridor to that second.
- **Add a run.** Paste the output of `topology_2ap.py --no-cli` (or open the log file) to compare a new run. Added runs are kept in that browser only.

The roam margin used for the *sticky* verdict is adjustable (default 5 dB, the same as `wpa_supplicant`).

![Second-by-second table around the handover](docs/img/roaming_table.png)

*The handover seen second by second. From t = 15 s ap2 is the better AP, but the station stays on ap1. At t = 17–18 s ap2 is already 8–12 dB stronger (STICKY). Run 3 only switches at t = 19 s, once ap2 is far above the 5 dB roam margin. Those 4 sticky seconds are what the steering model has to remove.*

## Phase 2: generating data

`simulation/generate_data.py` runs one randomised 5-minute session and writes one row per second to `data/sNNNN.csv`. Each session varies the AP positions (ap1 at 20–40 m, ap2 at 80–100 m), adds 0–2 load stations per AP (2/5/10 Mbit/s UDP), and moves sta1 on a random walk with pauses, fast moves and turn-backs. Each row has:

- what the phone sees: AP, RSSI, bitrate
- what the mesh sees: sta1's signal at **each** AP (as EasyMesh STA link metrics) and clients per AP
- the outcome: iperf throughput
- the label: which AP is strongest 3 s later

```bash
sudo bash simulation/run_datagen.sh 20 300 7   # 20 sessions x 300 s, seeds 7..26
```

26 sessions (7,800 s): 85 handovers, 2.9 % of seconds sticky. Throughput is 22.0 Mbit/s when sticky against 27.9 otherwise.

## Phase 3: first steering models

`models/train_eval.py` predicts, every second, the AP that will be strongest 3 s later. It uses only what a controller can observe, with 2 dB of noise added to the per-AP RSSI. Evaluation is leave-one-session-out over 26 sessions (101 crossovers). A "+hold" predictor switches only after its choice has held for 2 s.

| Predictor | Lag at a crossover (median) | Missed | Switches per crossover |
|---|---|---|---|
| Baseline (`wpa_supplicant`, 5 dB margin) | +6 s | 9 | 0.84 |
| Greedy + hold (stronger AP now) | +1 s | 0 | 1.32 |
| Random forest + hold | **0 s** | 0 | 1.46 |

Most of the gain comes from the mesh seeing the station's signal at both APs. The forest adds about 1 s on top of that, and more with cleaner measurements. Results are in `models/results/phase3_*.json`.

## Phase 4: live steering

`simulation/steer_live.py` replays a walk while a controller decides sta1's AP every second. For a controller policy, sta1's network is pinned to the chosen BSSID (`wpa_cli bssid`), so `wpa_supplicant` can't roam on its own. A switch is a `wpa_cli roam`, which stands in for an 802.11v BSS Transition request that the client always accepts. After a switch, the controller keeps the client for at least 6 s unless the other AP is 8 dB stronger. Without this dwell time, 2 dB of measurement noise near a crossover made the forest switch 3 times in 6 s.

```bash
~/mininet-wifi-env/bin/python models/train_live_model.py   # forest trained on the 26 sessions
sudo bash simulation/run_steering.sh                         # 5 new walks x 3 policies (~90 min)
~/mininet-wifi-env/bin/python models/compare_live.py
```

Results: 5 walks the model never saw (seeds 101–105, 300 s each, 21 crossovers), with the same walk for every policy.

| Policy | Lag (median) | Missed | Seconds on weaker AP | Sticky seconds | Handovers | Throughput |
|---|---|---|---|---|---|---|
| Baseline | +8 s | 2 | 153 | 63 | 17 | 27.6 Mbit/s |
| Greedy + hold | +2 s | 0 | 62 | 6 | 21 | 27.4 Mbit/s |
| Forest + hold | **0 s** | 0 | **58** | 9 | 27 | 27.1 Mbit/s |

- **Steering works.** The controller moves the station on time, never misses a crossover, and cuts the time on the weaker AP by 59–62 % and the sticky time by 86–90 %.
- **Throughput doesn't improve yet; it is 1–2 % lower.** Each handover costs about 1 s of near-zero throughput. Being sticky costs almost nothing here, because the simulated radio keeps its full 54 Mbit/s rate down to −75 dBm:

| Link RSSI (dBm) | PHY rate | Throughput |
|---|---|---|
| −50 to −40 | 53 Mbit/s | 28.7 Mbit/s |
| −75 to −70 | 53 Mbit/s | 25.2 Mbit/s |

  Real 802.11g hardware drops to about 12–18 Mbit/s at −75 dBm. **Phase 4b** makes the simulated radio slow down with signal and reruns the comparison. Results are in `models/results/phase4_live.json`.

## Phase 4b: realistic radio

By default, wmediumd's packet error table is an ideal receiver, so it keeps 54 Mbit/s down to about −70 dBm. `simulation/radio.py` gives wmediumd a copy of that table shifted by a **receiver margin**: the radio needs N dB more signal for the same error rate, like an ordinary client instead of a lab receiver. The Mininet-WiFi code is unchanged. `simulation/radio_check.py` measured speed against signal for several settings (one AP, 5 s TCP iperf at each level):

| Signal | Ideal radio | Fading 6 dB | Fading 10 dB | Margin 6 dB |
|---|---|---|---|---|
| −50 dBm | 33.8 | 33.8 | 28.3 | 34.2 |
| −65 dBm | 34.0 | 16.1 | 5.4 | 34.3 |
| −70 dBm | 34.1 | 7.5 | 2.3 | 24.3 |
| −75 dBm | 21.7 | 4.6 | 1.5 | 17.3 |
| −80 dBm | 17.4 | 2.2 | 0.2 | 9.1 |

Fading made the speed collapse too early and scrambled the reported RSSI, so it was rejected. A margin shifts the curve cleanly. **Margin 8 dB** was chosen because the stations cross between APs at about −65 dBm and sit at −64 to −72 dBm while stuck on the weaker AP. With 8 dB, the expected speed is about 27 Mbit/s at −65, 19 at −70, 12 at −75 and 5 at −80. These values are extrapolated from the margin-6 row, not measured.

```bash
sudo bash simulation/run_steering.sh 5 300 101 8      # same walks, margin 8 dB, writes data/margin8/
~/mininet-wifi-env/bin/python models/compare_live.py --data data/margin8 --out models/results/phase4b_margin8.json
```

Mean throughput (Mbit/s), same 5 walks:

| Policy | Ideal radio | Margin 8 dB | vs baseline | Walks won | Handovers |
|---|---|---|---|---|---|
| Baseline | **27.6** | 25.9 | | | 19 |
| Greedy + hold | 27.4 | **26.2** | **+1.5 %** | 4 of 5 | 21 |
| Forest + hold | 27.1 | 26.0 | +0.6 % | 4 of 5 | 29 |

- **The ranking reversed.** With a realistic radio, being stuck on the weaker AP now costs speed, and both steering policies beat the client's own roaming.
- **The gain is modest.** The baseline is stuck for only about 30 s out of 300 s per walk, and each handover still costs about 1 s of traffic.
- **The forest switches too often** (29 handovers against 21), so it gives back part of its gain. It was trained on ideal-radio data. Next: regenerate the data with margin 8, retrain, and add the handover cost to the decision.

## Background
This project explores integrating AI into the IEEE 1905.1 / Wi-Fi EasyMesh stack, specifically targeting the "sticky client" problem in mesh networks.

## Related Writing
Following this project's progress in a Medium series — link TBD.
