Fresh-eyes diff review of B2 — read-only, strict label-use audit

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT write code/submissions, do NOT handle the Kaggle token.

Review target: git DIFF after baseline c90fb67 (`git log --oneline c90fb67..HEAD`, `git diff c90fb67..HEAD`). Read work/specs/B2_spec.md, work/reports/B2_report.md, work/scripts/b2_label_type_puzzle.py, work/reports/b2_*_output.txt, work/INDEX.md, work/reports/B1_FIX_report.md, work/reports/B1_report.md, git status.

LEAKAGE AUDIT — answer each explicitly:
1. B2 is the one task allowed to read train_labels.csv, but ONLY for DIAGNOSTIC EDA on training ships. Verify the script reads it and that NO other file (unlabelled/test pings, sample_submission, vessels of test ships) is joined to label-derived values. Any label statistic computed on unlabelled/test ships is a BLOCKER.
2. Are ALL label-derived tables marked DIAGNOSTIC ONLY? Is there ANY code path that writes a label-derived aggregate (mean, prior, threshold, weight, gear mapping learned from labels, "true type" label) to a feature file, model input, prediction rule, or test submission? Any such path is a BLOCKER.
3. Any use of sample_submission label values, leaderboard feedback, external AIS data, or Kaggle token? Any positive is a BLOCKER.
4. Were any *.parquet/*.csv data files modified? Verify md5s against the A1 baseline in work/reports/A1_env_report.md.
5. Are B2's numbers plausible and internally consistent? Independently spot-check the cross-tabs (cargo_transit 2,598 tanker / 1,668 cargo; tanker_transit 1,932 cargo / 1,382 tanker; trawling 1,827 research / 1,496 fishing; research_survey 710 fishing / 323 research; fishing-with-trawling 98.9% licensed vs research 0.3%) and any new mutual-information/separation claims. Re-run `uv run work/scripts/b2_label_type_puzzle.py` if feasible and compare to saved output.
6. Is the conclusion honest about the ambiguity between corrupted registry type vs structured label noise, with a defensible downstream recommendation rather than overclaiming?
7. Are the three folded-in bookkeeping edits actually present: INDEX rows for B1_FIX_spec/review_spec/report; durable `diff -q <(uv run work/scripts/b1_ping_quality.py) work/reports/b1_ping_quality_output.txt` replacing /tmp refs in B1_FIX_report; msg_type=3 median-dt split into unlabelled 1759 s / test 1765 s in B1_report?
8. Diff hygiene: one new commit, no credentials/token/.venv/raw data staged, wake files ignored, `git status --short` empty? Anything else wrong or out of place that would make B3 unsafe?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact file/commit references and concrete fixes, then verdict (safe / conditional / unsafe) and top 3 changes. A review finding problems is still outcome=succeeded.

FINISH (exactly once):
orca orchestration send --from term_a7e17ff4-e0c8-4c56-b5fb-382a67797399 --type worker_done --subject "B2 fresh-eyes diff review complete" --body "<3 sentences: what you reviewed, what you found, verdict>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --environment local
