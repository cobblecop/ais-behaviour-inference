SUPERSEDED PLAN — retained only as the auditor's target. The patched, authoritative plan is work/docs/DARKFLEET_PLAN_v2.md; all downstream specs must also include work/docs/MANDATORY_SPEC_BLOCK.md.

Fresh-eyes review — Dark Fleet ML Challenge 2 plan, with a STRICT data/target-leakage audit

You are the independent reviewer (DeepSeek V4.1 Flash 1017). Do NOT modify ANY file.
Read-only review only. Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2.
You may inspect the CSVs/parquet metadata and the plan below, but you must not write code,
create submissions, or train anything. Your job is to find what is wrong, out of place,
infeasible, or leaking.

=========================== PLAN UNDER REVIEW ===========================
PLAN: 48-hour Dark Fleet plan for macro-F1 over 18 AIS behaviour classes using train
(Arabian Sea, 25k labelled ships / 4.4M msgs), unlabelled (Bay of Bengal, 25k ships / 3.0M
msgs), test (Bay of Bengal, 15k ships / 1.8M msgs), plus vessels, registry_history,
port_calls, licences, ports, protected_zones, sectors. Rules: only provided data, no
external labels, no hand-labelling test, no sharing between teams, reproducible code.

OBSERVED FACTS ALREADY FOUND (from side tables, using training labels for EDA only):
- Label counts: cargo_transit 4441, trawling 3466, tanker_transit 3461, at_anchor 2837,
  longlining 2086, purse_seining 1723, research_survey 1090, rendezvous_wait 1009,
  drifting_breakdown 757, unlicensed_fishing 708, fuel_transfer 634, catch_transshipment
  595, going_dark 579, mpa_fishing 542, gps_spoofing 459, sanctions_tanker 438,
  rescue_assist 97, identity_swap 78.
- Cross-tab label vs registry vessel_type: cargo_transit = 2598 tanker + 1668 cargo;
  tanker_transit = 1932 cargo + 1382 tanker. trawling = 1827 research + 1496 fishing;
  research_survey = 710 fishing + 323 research. Fishing vessels with trawling label: 98.9%
  have licences; research vessels with trawling label: 0.3%. Plan treats this as
  registry/label-pair noise and proposes trajectory+draught+licence-based true-type inference.
- registry_history changes per ship: sanctions_tanker 0.938 vs ~0.34-0.38 other labels.
  owner_num > 300: 29.5% of sanctions_tanker vs ~11% others.
- AS ports P01-P06,R01; BB ports P11-P16,R02. MPAs ZAS1-5 and ZBB1-5. Sector grid AS/BB.
- train/test ship_id overlap = 0. Test ships ARE in vessels.csv (all 65k registry rows).

WORKSTREAMS:
A. Environment: install pyarrow/polars/duckdb/shapely/optuna; dedupe (ship_id,ts), compact
   dtypes, cache cleaned per-ship partitions (task A1 is this tooling setup, dispatched in
   parallel to the freepi worker).
B. EDA/audit: ping quality and sentinels (heading=511, rot=-128, nav_status=15), solve
   transit/trawling-research puzzle via sog/draught/transponder geometry/port calls;
   train(AS) vs unlabelled+test(BB) shift audit (weather, receiver mix, rssi, ping rate).
C. Validation: 5-fold spatial/environmental GroupKFold inside AS (not random split);
   group encounter pairs via connected components so paired ships stay in one fold;
   adversarial validation train vs BB to drop sea-leaking features (raw lat/lon,
   raw port/sector/zone IDs, raw weather); track OOF macro-F1 AND clean-subset macro-F1.

FEATURE GROUPS (all must be sea-invariant; no raw lat/lon or region IDs):
1. Track hygiene/reporting: ping count, unique ts, duplicate fraction; track hours;
   dt distribution median/p90/p95/max, fraction gaps >1h/3h/6h/12h/24h; implied speed over
   gaps and distance jumped; gap-across-sector/MPA; gap receiver/rssi context and
   local reception density from ALL ships in that sea (T/S coverage vs deliberate dark);
   rssi-vs-dist_shore correlation and T/S anomalies (GPS spoofing); unique firmware/ais_class/
   msg_type/dim_bow/dim_stern/draught/destination counts mid-track (identity swap);
   dim_bow+dim_stern vs registry length mismatch.
2. Kinematics: haversine step speed, sog - calc_sog, acceleration/jerk, heading-COG slip,
   COG-current alignment, sog minus current_speed, rot availability vs actual omega,
   net/gross straightness, windowed straightness, spatial variance/hull area. Fishing
   signatures: survey regular parallel lines/sharp turns vs slow trawl; purse-seine
   tight loops (cumulative signed turn ~360) + speed collapse; longlining 3-phase
   set/soak/haul speed states + revisit overlap; drifting nav_status=2 + current alignment.
3. Stated vs observed: nav_status=1/5 while sog>2; nav_status=0 while sog<0.5; fishing
   pattern without nav_status=7; destination normalization and bearing/closing distance
   to declared port; night-vs-day sog/slow/gap/MPA behaviour shifts.
4. Spatial side tables: point-in-polygon MPA per ping, frac in MPA, frac SLOW/fishing in MPA
   (vs fast transit through), min dist to MPA boundary; sector+date+gear licence matching
   (valid_from<=ping_date<=valid_to, sector match, gear match), expired/other-sector/
   other-gear flags; distance to ports/fishing ports/offshore anchorage; port_calls counts,
   durations, sea of last port, time since last departure.
5. Registry/owner network: length, gross tonnage, year built, has_imo, tonnage/length,
   draught min/max/std and mid-track change; n_flag/n_name changes, days since change;
   owner fleet size, owner_num>300 shell flag, owner mean reg changes, owner type entropy,
   owner high-risk-flag fraction (all computed from registry only, no labels).
6. Multi-ship encounter graph: build over train (25k AS) and over unlabelled+test (40k BB);
   time-bucket + spatial hash / KDTree within 0.5/1/5 km, reconstruct episodes; features:
   partner count, min encounter distance, duration, shared slow time, relative speed,
   cog alignment, tug/reefer/tanker partner type, draught delta across encounter,
   pre-encounter dark/gap. identity_swap: cross-track stitch score where
   d(A_before,B_after)+d(B_before,A_after) << self-continuation error, plus reciprocal
   dim/firmware/ais_class swap. Enforce reciprocity for the 4 paired labels.
7. Weather-normalized / sea-relative: sog/(current_speed+0.1), sog-current along cog,
   within-sea z-score/quantile for dist_shore, depth, rssi (separately T/S), wind, wave,
   current. Fit AS stats on train, BB stats on unlabelled+test.
8. Learned reps: masked-ping reconstruction autoencoder / 1D-CNN+GRU over all 65k tracks;
   reconstruction error feature; auxiliary true-vessel-type classifier from trajectory+
   draught+dims+port calls, with registered-vs-predicted type discrepancy feature.

MODELING:
- Noise: OOF confident-learning reweighting/cleaning (10% wrong labels), label smoothing,
  noise transition matrix, two-stage training.
- Models: LightGBM multinomial + binary one-vs-rest rare-class detectors; CatBoost; XGBoost;
  PyTorch CNN+BiGRU+attention with CORAL/DANN domain alignment AS->BB; pairwise edge model.
- Unlabelled BB: encounter coverage graph, sea-level normalization, high-confidence
  out-of-fold pseudo-labelling on unlabelled ONLY (never test), Saerens priors adjustment.
- Post-process: per-class multiplier optimization on OOF preds with nested CV for macro-F1
  (argmax is accuracy-optimal, not F1-optimal); pairwise consistency synchronization.
- Milestones: baseline submission early, then single-ship features, encounter graph,
  deep/noise/pseudo-label, ensemble + thresholding + reproducibility audit.

========================= END OF PLAN =================================

YOUR REVIEW MUST COVER
(1) STRICT DATA / TARGET LEAKAGE AUDIT — go through every proposed feature and step and
    flag any of these if present:
    - Using test labels, public/private leaderboard feedback, sample_submission.csv's
      placeholder labels, or hand-inspection of test ships as training signal.
    - Any statistic computed from train_labels.csv that is not strictly out-of-fold for
      the row being predicted. This includes: class priors, owner/flag/gear "risk rates",
      label-noise cleaning/confident-learning, OOF matrices used for weights, and any
      target encoding. Verify the plan's wording is safe or identify where it is not.
    - OOF macro-F1 multiplier tuning that is not nested (must fit weights on K-1 folds,
      score on held-out fold). Public leaderboard tuning is forbidden.
    - Pairwise leakage: partner labels from train_labels used as features (partner
      vessel_type from vessels.csv is fine); paired ships split across CV folds;
      encounter graphs built using a validation ship's labelled outcome; pseudo-labels
      generated in-sample and then used as if independent.
    - Temporal leakage: registry_history flag/name changes AFTER the ping track date;
      licences whose valid_from is after a ping; port_calls overlapping the track window.
    - Using the whole train set (including validation fold ships) to fit normalizers,
      autoencoders, cluster assignments, or "clean labels" and then evaluating on those
      same ships. Distinguish allowed transductive unlabelled use (no labels) from leakage.
    - Any use of the 25k unlabelled ships that secretly joins to train labels by ship_id;
      verify ship_id uniqueness/disjointness between train, unlabelled and test and say so.
    - Data files modified/overwritten, or any external AIS data used.
(2) Correctness / consistency: verify factual claims against the actual files where cheap
    (label counts, 40k BB ships, port/zone IDs, venv contents). Point out arithmetic or
    logic errors, and any place the plan contradicts the problem statement/rules.
(3) Feasibility on 6 CPU cores / 15 GB RAM / no GPU: which proposed steps are too slow or
    too memory-heavy, and what concrete cheaper alternative to use.
(4) Anything else wrong or out of place (e.g., label-name spelling, submission format,
    class-weighting that could hurt macro-F1, over-reliance on noisy vessel_type).

DELIVERABLE
Return a concise written review with severity tags BLOCKER / WARNING / NOTE. For each
finding: quote or point to the exact plan section, state the risk, and give a concrete fix.
End with a short verdict: is the plan safe to implement as written (yes / no / conditional),
and the top 3 changes required. Do NOT edit files. Do NOT train models. Do NOT write a
submission.
