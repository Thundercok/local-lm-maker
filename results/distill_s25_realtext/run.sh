#!/bin/sh
# stage 25 driver: one GPU job at a time; every step resumable; log in run.log
cd /Users/thundercock2/Documents/Github/tool-lm || exit 1
L=runs/distill_s25_realtext/run.log
while pgrep -f "t2_teacher|stage2[0-4] |mlx_lm" >/dev/null; do sleep 60; done
echo "$(date '+%F %T') driver start" >> $L
for i in 1 2 3; do .venv/bin/python -u -m tool_lm.distill.stage25 teacher >> $L 2>&1 && break; sleep 60; done
for i in 1 2; do .venv/bin/python -u -m tool_lm.distill.stage25 train >> $L 2>&1 && break; sleep 30; done
.venv/bin/python -u -m tool_lm.distill.stage25 dev >> $L 2>&1 || exit 1
[ -f runs/distill_s25_realtext/preds/C.jsonl ] || .venv/bin/python -u -m tool_lm.distill.stage25 test >> $L 2>&1 || exit 1
.venv/bin/python -u -m tool_lm.distill.stage25 report >> $L 2>&1
echo "$(date '+%F %T') driver done rc=$?" >> $L
