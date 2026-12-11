Task PSEUDO-FINALIZE — write the PSEUDO report and commit (no rerun needed)

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2

The pseudo-label computation already completed; work/reports/pseudo_output.txt has the final
nested results and all self-checks PASS (including no-pseudo reproduces conflearn OOF at 5e-9).
The worker stopped before writing the report/committing.

DO:
1. Read work/scripts/pseudo_label.py and work/reports/pseudo_output.txt; verify the PASS lines
   and the table. Do NOT rerun the training.
2. Write work/reports/PSEUDO_report.md with:
   - nested primary: no_pseudo 0.3698, hard 0.3547 (delta -0.01516 CI [-0.02090,-0.00938]),
     soft 0.3504 (delta -0.01938 CI [-0.02524,-0.01330]); chosen no_pseudo;
   - region: no_pseudo 0.3576, hard 0.3583 (+0.00074 CI [-0.00384,+0.00534] spans 0);
   - temporal: no_pseudo 0.3292, hard 0.3319 (+0.00273 CI [-0.00212,+0.00812] spans 0);
   - pseudo selection: 2,425 selected across 8 classes, rare classes only p>=0.99, no
     identity_swap/rescue_assist selected; class distribution table from the output;
   - honest conclusion: pseudo-labelling does NOT improve AS OOD (primary degrades; region/
     temporal neutral); BB has no labels, so no BB accuracy claim; recommend SKIP pseudo-labelling
     for Section 5;
   - E1-E10 audit, W-PSEUDO-1, and the md5 manifest (pseudo_labels_final 67356ce4..., teacher/
     student artifacts as in the output; note gitignored parquets).
3. Add PSEUDO rows to work/INDEX.md.
4. Commit only PSEUDO paths: work/scripts/pseudo_label.py, work/reports/PSEUDO_report.md,
   work/reports/pseudo_output.txt, work/reports/pseudo_labels_final.csv, the small metrics if
   any, work/specs/PSEUDO*.md, work/INDEX.md. Do not commit large gitignored parquets, FE2/G8/
   Section5 files, credentials, or work/kaggle data.
5. Finish with exactly one worker_done. No submission change; no labels/test pseudo-labelling.
