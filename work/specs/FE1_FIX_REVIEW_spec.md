Fresh-eyes diff review of FE1-FIX — read-only

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT handle the token.

Review target: git DIFF after baseline 4d328fd (`git log --oneline 4d328fd..HEAD`, `git diff 4d328fd..HEAD`). Read work/specs/FE1_FIX_spec.md, work/reports/FE1_FIX_report.md, FE1_report.md, work/scripts/fe1_featurize.py, fe1_feature_manifest.csv, regenerated feature artifacts, work/audit/E10_waivers.md, work/INDEX.md, git status.

STRICT AUDIT:
1. LABEL-FREE: no train_labels.csv read/statistic anywhere; AST scan and diff grep clean.
2. B1 fixed: sector matching uses a canonical sector_id/bbox join, not integer-vs-string; licence_cover_share and licence_expired_share are non-degenerate, and licence_other_sector_share is not 1 for all licensed ships. Independently spot-check counts on licensed ships.
3. Dialects/out-of-grid: AS-/BB dash variants normalised; out-of-grid pings routed to OUT_OF_GRID (not other-sector); sector-derived features updated consistently.
4. Gear limitation: explicit E1/E10 waiver recorded (pings lack active gear; licence_* sector/date-only; licence_n_gears static).
5. Validation: new licence checks exist and would have caught B1 (non-constant/nonzero coverage, expired/other-sector not degenerate, OUT_OF_GRID counts, AST no-label scan); re-run passes.
6. C2 gating/owner guard/Group 7/E6/E7 unchanged; Groups 1–5,7 only.
7. Regenerated artifacts consistent (base only KEEP, raw components, manifest counts), two-run byte-identical, md5s intact, no data modified.
8. Diff hygiene: one clean commit, no credentials/.venv/raw data, wake files ignored, git status empty; anything else wrong?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact references and fixes, then verdict (safe / conditional / unsafe). A review finding problems is still outcome=succeeded.

FINISH (exactly once): use the worker_done command and terminal handle given in the dispatch/wake message for this review.
