#!/usr/bin/env bash
# Run several data-generation sessions back to back (Phase 2).
#
#   sudo bash simulation/run_datagen.sh [SESSIONS] [DURATION_S] [FIRST_SEED]
#
# Defaults: 6 sessions x 300 s, seeds 1..6 (about 35 minutes).
# Smoke test: sudo bash simulation/run_datagen.sh 1 60
# Output: data/sNNNN.csv + data/sNNNN.json per session, log in data/datagen.log
set -u
if [ "$(id -u)" -ne 0 ]; then
  echo "Mininet-WiFi needs root. Run: sudo bash $0 $*" >&2
  exit 1
fi

SESSIONS=${1:-6}
DURATION=${2:-300}
SEED=${3:-1}
REPO=$(cd "$(dirname "$0")/.." && pwd)
USER_HOME=$(getent passwd "${SUDO_USER:-root}" | cut -d: -f6)
VENV=${VENV:-$USER_HOME/mininet-wifi-env}
LOG=$REPO/data/datagen.log

mkdir -p "$REPO/data"
cd "$REPO" || exit 1
exec > >(tee -a "$LOG") 2>&1

echo "=== $(date '+%F %T')  $SESSIONS session(s) x ${DURATION}s, seeds $SEED..$((SEED + SESSIONS - 1))"
"$VENV/bin/mn" -c >/dev/null 2>&1
for ((i = 0; i < SESSIONS; i++)); do
  s=$((SEED + i))
  echo "=== session $s ($((i + 1))/$SESSIONS)  $(date +%T)"
  "$VENV/bin/python" -W ignore simulation/generate_data.py --seed "$s" --duration "$DURATION" --out data
  "$VENV/bin/mn" -c >/dev/null 2>&1
done
[ -n "${SUDO_UID:-}" ] && chown "$SUDO_UID:$SUDO_GID" "$REPO/data" "$LOG"
echo "=== done  $(date '+%F %T')"
