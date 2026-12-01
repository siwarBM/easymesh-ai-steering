#!/usr/bin/env python
"""Phase 3: train first steering models and compare them with the baseline.

Task: at each second t, choose the AP that will be strongest at t+3 s.

Predictors compared
  baseline   the AP wpa_supplicant actually used (bgscan, -60 dBm, 5 dB margin)
  greedy     the AP with the stronger measured signal right now (no foresight)
  logreg     logistic regression on the features in features.py
  forest     random forest on the same features
  *+hold     the same predictor, but it only switches AP once the new choice
             has held for HOLD consecutive seconds (stops ping-pong)

Evaluation is leave-one-session-out: each session is predicted by a model
trained on the other sessions only, so the model never sees the walk it is
scored on.

Metrics
  accuracy        share of all seconds where the choice equals the label
  accuracy_near   same, only within +/-6 s of a crossover (where it matters)
  lag_s           per crossover, seconds from the moment the other AP becomes
                  stronger until the predictor settles on it (negative = early)
  missed          crossovers where the predictor never settled on the new AP
  switches_per_x  choice changes per crossover (1.0 = no ping-pong)

Usage:
    ~/mininet-wifi-env/bin/python models/train_eval.py [--noise-db 2] [--with-motion]
"""

import argparse
import json
import os
import sys
import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import add_features, load_sessions  # noqa: E402

NEAR_S = 6        # window around a crossover for accuracy_near
SETTLE_S = 3      # a choice must hold this long to count as "settled"
WINDOW = (-8, 20)  # seconds around a crossover searched for the settle point
HOLD = 2          # seconds a new choice must persist before a "+hold" predictor switches


def with_hold(choice, hold=HOLD):
    """Switch only after the raw choice has pointed at the other AP for `hold` seconds."""
    out, cur, run = [], choice[0], 0
    for c in choice:
        run = run + 1 if c != cur else 0
        if run >= hold:
            cur, run = c, 0
        out.append(cur)
    return out


def make_models(seed):
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                         random_state=seed, n_jobs=-1),
    }


def crossovers(best_now, ts):
    """Times where the truly stronger AP changes and stays changed >= SETTLE_S s."""
    out = []
    for i in range(1, len(best_now)):
        if best_now[i] != best_now[i - 1]:
            j = i
            while j < len(best_now) and best_now[j] == best_now[i]:
                j += 1
            if j - i >= SETTLE_S:
                out.append((ts[i], best_now[i]))
    return out


def lag_for(choice, ts, t_cross, new_ap):
    """Seconds from t_cross until choice settles on new_ap, or None if it never does."""
    idx = {t: i for i, t in enumerate(ts)}
    for t in range(t_cross + WINDOW[0], t_cross + WINDOW[1]):
        if t not in idx:
            continue
        i = idx[t]
        seg = choice[i:i + SETTLE_S]
        if len(seg) == SETTLE_S and all(c == new_ap for c in seg):
            return t - t_cross
    return None


def score(sessions):
    """sessions: list of dicts with ts, label, best_now (truth), choice (predictor)."""
    acc_all, acc_near, lags, missed, switches, n_cross = [], [], [], 0, 0, 0
    for s in sessions:
        ts, label, choice = s["ts"], s["label"], s["choice"]
        acc_all.extend(np.array(choice) == np.array(label))
        xs = crossovers(s["best_now"], ts)
        n_cross += len(xs)
        near = np.zeros(len(ts), dtype=bool)
        for t_c, new_ap in xs:
            near |= np.abs(np.array(ts) - t_c) <= NEAR_S
            lag = lag_for(choice, ts, t_c, new_ap)
            if lag is None:
                missed += 1
            else:
                lags.append(lag)
        acc_near.extend((np.array(choice) == np.array(label))[near])
        switches += sum(1 for a, b in zip(choice, choice[1:]) if a != b)
    return {
        "accuracy": round(float(np.mean(acc_all)), 3),
        "accuracy_near": round(float(np.mean(acc_near)), 3) if acc_near else None,
        "crossovers": n_cross,
        "lag_s_median": float(np.median(lags)) if lags else None,
        "lag_s_mean": round(float(np.mean(lags)), 2) if lags else None,
        "missed": missed,
        "switches_per_x": round(switches / n_cross, 2) if n_cross else None,
    }


def run(args):
    raw, meta = load_sessions(args.data)
    df, cols = add_features(raw, noise_db=args.noise_db, seed=args.seed,
                            with_motion=args.with_motion)
    names = sorted(df["session"].unique())
    to_ap = np.array(["ap1", "ap2"])

    # truth for crossovers: noise-free strongest AP now (from the raw CSV)
    per_session = {}
    for name in names:
        s = df[df["session"] == name]
        per_session[name] = {
            "ts": s["t"].tolist(),
            "label": s["best_ap_3s"].tolist(),
            "best_now": s["best_ap_now"].tolist(),
            "assoc": s["assoc_ap"].replace("-", np.nan).ffill().fillna("ap1").tolist(),
            "greedy": np.where(s["gap"] > 0, "ap2", "ap1").tolist(),
        }

    preds = {m: {} for m in make_models(args.seed)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for held in names:
            train, test = df[df["session"] != held], df[df["session"] == held]
            for m_name, model in make_models(args.seed).items():
                model.fit(train[cols], train["target"])
                preds[m_name][held] = to_ap[model.predict(test[cols])].tolist()

    results = {}
    for p_name in ("baseline", "greedy", "logreg", "forest",
                   "greedy+hold", "logreg+hold", "forest+hold"):
        sessions = []
        for name in names:
            ps = per_session[name]
            base = p_name.split("+")[0]
            choice = {"baseline": ps["assoc"], "greedy": ps["greedy"]}.get(base) \
                or preds[base][name]
            if p_name.endswith("+hold"):
                choice = with_hold(choice)
            sessions.append({"ts": ps["ts"], "label": ps["label"],
                             "best_now": ps["best_now"], "choice": choice})
        results[p_name] = score(sessions)

    # feature importance from a forest trained on everything
    forest = make_models(args.seed)["forest"].fit(df[cols], df["target"])
    importance = sorted(zip(cols, forest.feature_importances_), key=lambda kv: -kv[1])

    print("\nSessions: %d  rows: %d  crossovers: %d  noise: %.1f dB  motion features: %s"
          % (len(names), len(df), results["baseline"]["crossovers"], args.noise_db,
             "yes" if args.with_motion else "no"))
    print("\n%-12s %9s %14s %13s %8s %15s" % ("predictor", "accuracy", "accuracy_near",
                                             "lag_s (med)", "missed", "switches/cross"))
    for p_name, r in results.items():
        print("%-12s %9.3f %14.3f %13s %8d %15.2f" % (
            p_name, r["accuracy"], r["accuracy_near"],
            "%+.1f" % r["lag_s_median"] if r["lag_s_median"] is not None else "-",
            r["missed"], r["switches_per_x"]))
    print("\nForest feature importance:")
    for name, imp in importance:
        print("  %-16s %.3f" % (name, imp))

    os.makedirs(args.out, exist_ok=True)
    tag = "noise%g%s" % (args.noise_db, "_motion" if args.with_motion else "")
    out = {
        "task": "choose the AP that is strongest 3 s later",
        "evaluation": "leave-one-session-out",
        "sessions": names, "rows": int(len(df)), "noise_db": args.noise_db,
        "with_motion": args.with_motion, "features": cols, "results": results,
        "forest_importance": {k: round(float(v), 4) for k, v in importance},
    }
    path = os.path.join(args.out, "phase3_%s.json" % tag)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("\nWrote %s" % path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="models/results")
    parser.add_argument("--noise-db", type=float, default=2.0,
                        help="Gaussian noise on per-AP RSSI (dB); 0 = perfect measurements")
    parser.add_argument("--with-motion", action="store_true",
                        help="also use position/speed (not available to a real controller)")
    parser.add_argument("--seed", type=int, default=0)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
