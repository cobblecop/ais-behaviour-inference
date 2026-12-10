# work/ — Index of authoritative artifacts

**Policy (from A2-FIX Part 1):** `/tmp` is not durable. Nothing under `work/` may be sourced
from `/tmp`. Every artifact below is the **authoritative in-repo copy**. Copies left in
`/tmp/opencode/` are **STALE / non-authoritative** — do not read from, edit, or cite them.

Repo root: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`

---

## Authoritative artifacts

| artifact | authoritative path | migrated from (STALE) | status |
|---|---|---|---|
| A1 task spec | `work/specs/A1_spec.md` | `/tmp/opencode/A1_spec.md` | copy of record |
| A1 wake message | `work/specs/A1_wake.md` | `/tmp/opencode/A1_wake.md` | copy of record |
| A1 env report | `work/reports/A1_env_report.md` | `/tmp/opencode/A1_env_report.md` | copy of record (holds the md5 baseline) |
| Original review spec | `work/specs/REVIEW_spec.md` | `/tmp/opencode/REVIEW_spec.md` | retained as auditor target |
| Original review wake | `work/specs/REVIEW_wake.md` | `/tmp/opencode/REVIEW_wake.md` | copy of record |
| **Authoritative plan** | `work/docs/DARKFLEET_PLAN_v2.md` | `/tmp/opencode/DARKFLEET_PLAN_v2.md` | **authoritative** — A2-FIX + DOC-FIX + PROPAGATE-FIX |
| Mandatory spec block | `work/docs/MANDATORY_SPEC_BLOCK.md` | `/tmp/opencode/MANDATORY_SPEC_BLOCK.md` | copy of record (paste verbatim into every spec) |
| A2 task spec | `work/specs/A2_spec.md` | `/tmp/opencode/A2_spec.md` | copy of record |
| A2 wake | `work/specs/A2_wake.md` | `/tmp/opencode/A2_wake.md` | copy of record |
| A2 report | `work/reports/A2_report.md` | `/tmp/opencode/A2_report.md` | **corrected** in A2-FIX §2.1–2.2 |
| A2 fresh-eyes review spec | `work/specs/A2_REVIEW_spec.md` | `/tmp/opencode/A2_REVIEW_spec.md` | copy of record |
| A2 fresh-eyes review wake | `work/specs/A2_REVIEW_wake.md` | `/tmp/opencode/A2_REVIEW_wake.md` | copy of record |
| A2-FIX task spec | `work/specs/A2_FIX_spec.md` | *(created in repo)* | copy of record |
| A2-FIX wake | `work/specs/A2_FIX_wake.md` | *(created in repo)* | copy of record |
| A2-FIX review spec | `work/specs/A2_FIX_REVIEW_spec.md` | *(created in repo)* | copy of record |
| **A2-FIX report** | `work/reports/A2_FIX_report.md` | *(created in repo)* | **authoritative** |
| DOC-FIX task spec | `work/specs/DOC_FIX_spec.md` | *(created in repo)* | copy of record |
| DOC-FIX wake | `work/specs/DOC_FIX_wake.md` | *(created in repo)* | copy of record |
| DOC-FIX review spec | `work/specs/DOC_FIX_REVIEW_spec.md` | *(created in repo)* | copy of record |
| DOC-FIX review wake | `work/specs/DOC_FIX_REVIEW_wake.md` | *(created in repo)* | copy of record |
| **DOC-FIX report** | `work/reports/DOC_FIX_report.md` | *(created in repo)* | **authoritative** |
| PROPAGATE-FIX task spec | `work/specs/PROPAGATE_FIX_spec.md` | *(created in repo)* | copy of record |
| PROPAGATE-FIX wake | `work/specs/PROPAGATE_FIX_wake.md` | *(created in repo)* | copy of record |
| PROPAGATE-FIX review spec | `work/specs/PROPAGATE_FIX_REVIEW_spec.md` | *(created in repo)* | copy of record |
| PROPAGATE-FIX review wake | `work/specs/PROPAGATE_FIX_REVIEW_wake.md` | *(created in repo)* | copy of record |
| **PROPAGATE-FIX report** | `work/reports/PROPAGATE_FIX_report.md` | *(created in repo)* | **authoritative** |

## Reproducible scripts (`work/scripts/`)

| script | produces | notes |
|---|---|---|
| `a2_part1_static.py` | `work/reports/a2_part1_output.txt` | static tables + ship-set disjointness + coverage |
| `a2_part2_ts.py` | `work/reports/a2_part2_output.txt` | ts unit + track duration (reads `ship_id,ts` only) |
| `a2_part3_quality.py` | `work/reports/a2_part3_output.txt` | nulls, sentinels, duplicates, ranges |
| `a2_part4_asof.py` | `work/reports/a2_part4_output.txt` | E1 as-of violation counts (evidence only) |
| `a2_part5_shift.py` | `work/reports/a2_part5_output.txt` | AS vs BB per-ping feature shift |
| `a2_part5b_adv.py` | `work/reports/a2_part5b_output.txt` | **DIAGNOSTIC-ONLY** adversarial LightGBM (see E10 waiver) |
| `a2_part6_sectors_licences.py` | `work/reports/a2_part6_output.txt` | **corrected** licence dialects + sector coverage |

## Raw audit outputs (`work/reports/`)

`a2_part1_output.txt` … `a2_part6_output.txt` — verbatim stdout of the scripts above.
`a2_part6_output.txt` is the recomputation that validates the A2-FIX corrections.

## Audit (`work/audit/`)

- `E10_waivers.md` — explicit waivers: diagnostic-only adversarial model; sample_submission
  read disclosure.

## Docs (`work/docs/`)

- `DARKFLEET_PLAN_v2.md` — **authoritative plan**.
- `MANDATORY_SPEC_BLOCK.md` — the E1–E10 block every spec must paste verbatim.

---

## What is stale

Everything under `/tmp/opencode/` (`A1_*`, `A2_*`, `REVIEW_*`, `DARKFLEET_PLAN_v2.md`,
`MANDATORY_SPEC_BLOCK.md`, `a2_part*.py`, `a2_part*.txt`). They are kept only so the
migration is auditable; **do not use them**. The in-repo `work/` copy always wins.

## Directory contract going forward

```
work/specs/    task specs + wake messages
work/reports/  A1/A2/A2-FIX/DOC-FIX/PROPAGATE-FIX reports + raw script output
work/scripts/  reproducible analysis scripts
work/logs/     command logs
work/docs/     authoritative plan + mandatory block
work/audit/    E1-E10 audit logs and waivers
src/           production code (future)
notebooks/     Kaggle notebook (future, PRIVATE)
outputs/       submissions + model artifacts (gitignored except final submission.csv)
```
