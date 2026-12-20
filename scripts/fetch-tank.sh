#!/usr/bin/env bash
# Launch from the repo root. Poll only this private notebook.
set -eu
ref=h0neyp0t/agon-tank-arena
dir=${1:-runs/tank-download}
mkdir -p "$dir"
while true; do
  result=$(kaggle kernels status "$ref") || { sleep 30; continue; }
  echo "$(date -Is) $result" | tee -a "$dir/status.log"
  case "$result" in
    *COMPLETE*) kaggle kernels output "$ref" -p "$dir" --page-size 200 --file-pattern '^AGON-Tank[.]zip$' && test -s "$dir"/AGON-Tank.zip; exit $? ;;
    *ERROR*|*CANCEL*|*FAIL*) kaggle kernels output "$ref" -p "$dir" --page-size 200 --file-pattern '.*[.]log$'; exit 1 ;;
  esac
  sleep 30
done
