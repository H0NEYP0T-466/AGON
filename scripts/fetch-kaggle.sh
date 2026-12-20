#!/usr/bin/env bash
# Launch from the repo root. Poll only this private notebook.
set -eu
ref=h0neyp0t/agon-velocity-ppo
dir=runs/download
if [[ "${1:-}" = "cpu" ]]; then ref=h0neyp0t/agon-velocity-cpu; dir=runs/download-cpu; fi
mkdir -p "$dir"
while true; do
  result=$(kaggle kernels status "$ref") || { sleep 60; continue; }
  echo "$(date -Is) $result" | tee -a "$dir/status.log"
  case "$result" in
    *COMPLETE*) kaggle kernels output "$ref" -p "$dir" --page-size 200 --file-pattern '^AGON-Velocity[.]zip$' && test -s "$dir"/AGON-Velocity.zip; exit $? ;;
    *ERROR*|*CANCEL*|*FAIL*) kaggle kernels output "$ref" -p "$dir" --page-size 200 --file-pattern '.*[.]log$'; exit 1 ;;
  esac
  sleep 60
done
