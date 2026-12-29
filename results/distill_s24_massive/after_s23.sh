#!/bin/sh
# wait until no other MLX teacher job runs (stage 23), then label MASSIVE with the teacher and write the report
cd /Users/thundercock2/Documents/Github/tool-lm || exit 1
while pgrep -f "stage23|t2_teacher|stage21 teacher" >/dev/null; do sleep 60; done
echo "$(date '+%F %T') GPU free; teacher start"
for i in 1 2 3; do .venv/bin/python -u -m tool_lm.distill.stage24 teacher && break; sleep 60; done
.venv/bin/python -u -m tool_lm.distill.stage24 report
echo "$(date '+%F %T') stage 24 done"
