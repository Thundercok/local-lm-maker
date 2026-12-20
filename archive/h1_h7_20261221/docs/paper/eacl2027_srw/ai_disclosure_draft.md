# AI-use disclosure draft (EACL 2027 SRW)

> **Final (2026-12-01).** The Acknowledgements are now in `main.tex` and `main.pdf`. This file is kept only so the E1 text below can be pasted into the OpenReview form. It is not committed; delete it after submitting.
>
> Why it is needed: ARR requires disclosing writing and coding assistance in the Responsible NLP Checklist (question E1). Details "should be included in the Acknowledgements section" (https://aclrollingreview.org/cfp, section *AI Writing/Coding Assistance Policy*).
>

---

## 1. Checklist answer, question E1

**E. Did you use AI assistants (e.g., ChatGPT, Copilot) in your research, coding, or writing?** → **Yes**

**E1. If you used any AI assistants, did you include information about your use?** → **Yes**, Acknowledgements section. Paste the text below directly into the answer box as well:

```text
Yes. AI coding assistants (Claude Code and OpenAI Codex) were used to write, refactor,
test and review parts of the training, evaluation and analysis code. AI assistants were
also used to discuss and critique research ideas and experimental designs; all final
choices were the author's. All pre-registrations (H1-H5) and H4's adapter-level amendment,
including analysis code and decision thresholds, were committed by the author before the
analyses they govern were run (H5's checkpoint-substitution amendment was authored and
bundled prior to execution and committed afterward), and every reported number was
re-derived from raw evaluation files by committed scripts. In writing, AI assistants were
used only for language editing and to cross-check reported numbers. Details are in the
Acknowledgements section. The author takes full responsibility for the content; no AI
system is listed as an author.
```

## 2. Acknowledgements

Added to `main.tex` right after `\section*{Limitations}`, and `main.pdf` was rebuilt (still 7 pages; pages 1–4 are identical to the frozen version, ignoring review-mode line numbers).

---

## Basis for each claim (from the repo, as of 2026-12-01)

| Claim | Evidence |
|---|---|
| Code written or revised with AI help | AI-agent instruction files existed in history (the `AGENTS.md`/`CLAUDE.md` removed on 2026-12-01). Several commits on the trace-dose analysis came from an AI coding session before the rewrite. |
| AI code and analysis review | Review directories in history: `audit/checker_repair_independent_review_20261024`, `audit/cot_restart_*_review_*`, and the `*_codex_review_*` directories under `audit/rat_cot_*`. |
| Numbers re-derived by script | `audit/eacl_table_check_20261201/` (`run.sh`, `check_tables.py`). Re-running the analyses reproduces every committed results file identically. |
| Prereg committed before data | Prereg commits are cited in `RESULTS.md`. The notes in those files say which ones were pushed **after** results (for example trace_source: "chưa được push trước khi có kết quả"), so don't describe them all as "pushed before". The text above deliberately says "committed", not "pushed". |
| Writing: language editing only; AI critiqued ideas and designs | Confirmed by the author in chat on 2026-12-01. |
