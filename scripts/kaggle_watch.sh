#!/usr/bin/env bash
# Watch one Kaggle kernel until it stops, and print only changes.
#
#   scripts/kaggle_watch.sh sumitjha57/smallrl-v2-canary-dapo [max_minutes]
#
# Exit codes: 0 complete, 1 error or cancelled, 2 timeout (nothing happened for max_minutes).
# The script prints a line only when the status changes, so a long queue costs a few lines, not a stream.
set -uo pipefail

KERNEL="${1:?usage: kaggle_watch.sh owner/kernel [max_minutes]}"
MAX_MIN="${2:-120}"
KAGGLE="${KAGGLE:-$HOME/.venvs/kaggle/bin/kaggle}"
START=$(date +%s)
LAST=""

status() { "$KAGGLE" kernels status "$KERNEL" 2>&1 | tail -1; }

while :; do
  NOW=$(date +%s)
  ELAPSED=$(( (NOW - START) / 60 ))
  if [ "$ELAPSED" -ge "$MAX_MIN" ]; then
    echo "TIMEOUT after ${MAX_MIN}m: $KERNEL still $LAST"
    exit 2
  fi
  S=$(status)
  case "$S" in
    *COMPLETE*) echo "[$(date +%H:%M)] complete"; exit 0 ;;
    *ERROR*|*CANCELLED*) echo "[$(date +%H:%M)] $S"; exit 1 ;;
  esac
  if [ "$S" != "$LAST" ]; then
    echo "[$(date +%H:%M)] $S"
    LAST="$S"
  fi
  sleep 60
done
