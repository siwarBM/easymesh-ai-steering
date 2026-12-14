#!/usr/bin/env bash
# Phase 4: run every steering policy on the same walks, back to back.
#
#   sudo bash simulation/run_steering.sh [SEEDS] [DURATION_S] [FIRST_SEED] [MARGIN_DB]
#
# Defaults: 5 walks x 300 s, seeds 101..105, 3 policies each (about 90 minutes).
# Smoke test: sudo bash simulation/run_steering.sh 1 60
# Needs models/live/forest.joblib (models/train_live_model.py, no sudo needed).
# MARGIN_DB > 0 uses the Phase 4b radio (radio.py) and writes to data/margin<N>/.
# Output: <dir>/live_<policy>_sNNNN.csv + .json, log in <dir>/steering.log
set -u
if [ "$(id -u)" -ne 0 ]; then
  echo "Mininet-WiFi needs root. Run: sudo bash $0 $*" >&2
  exit 1
fi

SEEDS=${1:-5}
DURATION=${2:-300}
SEED=${3:-101}
MARGIN=${4:-0}
POLICIES="baseline greedy_hold forest_hold"
REPO=$(cd "$(dirname "$0")/.." && pwd)
USER_HOME=$(getent passwd "${SUDO_USER:-root}" | cut -d: -f6)
VENV=${VENV:-$USER_HOME/mininet-wifi-env}
OUT=data
[ "$MARGIN" -gt 0 ] && OUT=data/margin$MARGIN
LOG=$REPO/$OUT/steering.log

cd "$REPO" || exit 1
if [ ! -f models/live/forest.joblib ]; then
  echo "Missing models/live/forest.joblib. Run first (no sudo):" >&2
  echo "  ~/mininet-wifi-env/bin/python models/train_live_model.py" >&2
  exit 1
fi
mkdir -p "$REPO/$OUT"
exec > >(tee -a "$LOG") 2>&1

echo "=== $(date '+%F %T')  $SEEDS walk(s) x ${DURATION}s, seeds $SEED..$((SEED + SEEDS - 1)), policies: $POLICIES, margin ${MARGIN} dB"
"$VENV/bin/mn" -c >/dev/null 2>&1
for ((i = 0; i < SEEDS; i++)); do
  s=$((SEED + i))
  for p in $POLICIES; do
    echo "=== seed $s ($((i + 1))/$SEEDS)  policy $p  $(date +%T)"
    "$VENV/bin/python" -W ignore simulation/steer_live.py --policy "$p" --seed "$s" \
      --duration "$DURATION" --margin-db "$MARGIN" --out "$OUT"
    "$VENV/bin/mn" -c >/dev/null 2>&1
  done
done
[ -n "${SUDO_UID:-}" ] && chown "$SUDO_UID:$SUDO_GID" "$REPO/data" "$REPO/$OUT" "$LOG"
echo "=== done  $(date '+%F %T')"
