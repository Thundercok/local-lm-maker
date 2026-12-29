#!/bin/bash
# Stage 2 "try" chain. GPU jobs strictly sequential (M1 16 GB). Run from repo root after explore finishes.
set -u
R=runs/distill_s2_try; S1=runs/distill_s1_qwen3_8b
.venv/bin/python -m tool_lm.distill.select --checkpoint $S1/C_teacher/best.pt --pool $R/explore/pool.jsonl --out-dir $R/select > $R/select.log 2>&1 || { echo FAIL select; exit 1; }
for A in try:errors rand:random_matched all:pool_scored; do
  N=${A%%:*}; F=${A#*:}
  .venv/bin/python -m tool_lm.distill.mix --data-dir $S1/data_mix --teacher-file $R/select/$F.jsonl --out-dir $R/data_$N > /dev/null || exit 1
done
cat $S1/teacher/paraphrases.jsonl $R/explore/pool.jsonl > $R/teacher_all.jsonl
.venv/bin/python -m tool_lm.distill.audit --teacher-file $R/teacher_all.jsonl --out $R/audit_s2.json > $R/audit_s2.log || exit 1
for SEED in 42 43 44; do
  for N in try rand all; do
    O=$R/D_${N}_s$SEED; T0=$(date +%s)
    .venv/bin/python -m tool_lm.train --data-dir $R/data_$N --out-dir $O --preset tiny --batch-size 32 --epochs 1000 --max-steps 2230 --lr 8e-4 --eval-every 150 --mask-prompt true --seed $SEED > $O.log 2>&1 || { echo "FAIL $O"; tail -5 $O.log; exit 1; }
    echo "train sec $(( $(date +%s)-T0 ))" >> $O.log
    .venv/bin/python -m tool_lm.distill.score --checkpoint $O/best.pt --audit $S1/audit.json --out-dir $O/eval >> $O.log 2>&1 || { echo "FAIL score $O"; exit 1; }
    echo "$O: $(grep -E '^test_ood_strict|^test_id|^test_ood ' $O.log | cut -c1-80 | tr '\n' ' ')"
  done
done
echo DONE
