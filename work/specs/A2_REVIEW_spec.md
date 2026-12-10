Fresh-eyes review of Task A2 (EDA + leakage-safe foundation) — read-only

Reviewer: DeepSeek V4.1 Flash 1017 (opencode worker). Do NOT modify ANY file, do NOT train,
do NOT write code or a submission. Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2.

Target of review:
- A2 spec: work/specs/A2_spec.md
- A2 report: work/reports/A2_report.md (wait until it exists)
- Patched plan: work/docs/DARKFLEET_PLAN_v2.md
- Mandatory block: work/docs/MANDATORY_SPEC_BLOCK.md
- Actual workspace state (git status, files present/changed, .gitignore, stray `-l`).

STRICT LEAKAGE AUDIT (must answer each explicitly):
1. Did A2 open or derive anything from train_labels.csv? Any label counts, class priors, or
   label-derived statistic in the report is a BLOCKER. Verify by reading the report and, if
   needed, checking file mtimes / md5 baseline in work/reports/A1_env_report.md.
2. Did A2 use any post-track side-table row in a computed feature? A2 was allowed to COUNT
   as-of violations (port_calls departure >= track_start, licences valid_from after track,
   registry_history on/after track) but not to use those rows in features. Confirm no features
   or model inputs were created.
3. Did A2 use test labels (none exist), sample_submission placeholder labels, leaderboard
   feedback, external AIS data, or the Kaggle token? Any of these is a BLOCKER.
4. Are A2's reported numbers plausible and internally consistent? Independently spot-check a
   few cheap ones (e.g. sentinel rates, duplicate rate, port_calls violation counts, ship-set
   disjointness, ts range) with targeted reads. Flag any arithmetic or logic error.
5. Did A2 violate the read-only rule on *.parquet/*.csv (compare mtimes/md5 baseline)?
6. E4 hygiene: is .gitignore correct (raw data excluded)? Was the stray `-l` verified 0 bytes
   before removal? Is git status sane? Were any data files committed?
7. Is the patched v2 plan internally consistent with the mandatory block and the reviewer's
   original findings? Did A2's report correctly follow E1-E10 and log the audit?
8. Anything else wrong or out of place (misstated facts, misleading conclusions, missing
   evidence, unapproved file writes, etc.).

DELIVERABLE
Return BLOCKER / WARNING / NOTE findings, each with an exact reference to the report or file
and a concrete fix. End with a verdict (safe / conditional / unsafe) and the top 3 required
changes. Finished work with findings is still outcome=succeeded.

FINISH (exactly once):
orca orchestration send --from term_a7e17ff4-e0c8-4c56-b5fb-382a67797399 --type worker_done --subject "A2 fresh-eyes review complete" --body "<3 sentences: what you reviewed, what you found, verdict>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --environment local
