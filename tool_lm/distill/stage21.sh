#!/bin/sh
# Stage 21 overnight driver: rerun the resumable pipeline until it finishes (max 5 tries). Launch detached:
#   nohup caffeinate -is sh tool_lm/distill/stage21.sh >> runs/distill_s21_overnight/run.log 2>&1 &
cd "$(dirname "$0")/../.." || exit 1
for i in 1 2 3 4 5; do
  .venv/bin/python -u -m tool_lm.distill.stage21 all && exit 0
  echo "$(date '+%F %T') driver exited with an error (try $i); retrying in 60 s"
  sleep 60
done
echo "$(date '+%F %T') driver gave up after 5 tries"
exit 1
