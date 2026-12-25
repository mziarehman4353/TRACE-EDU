# Dataset, information admissibility and class imbalance

## Data lineage and analysis unit

The Open University Learning Analytics Dataset (OULAD) contains 32,593 enrolments across seven modules and 22 presentations, and 10,655,280 VLE click-summary records. The analysis unit is one module–presentation–student enrolment, not one assessment submission or click. The seven relational tables, their byte sizes, SHA-256 values and roles are provided in `tables/table_ready/T03_*` and `S01_*`–`S02_*`. Obtain the independently distributed source at https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset. The exact raw ZIP digest and seven-table fingerprints are recorded in the Phase IV authentication report. Raw tables and student-level derived records are not supplied here. The original run authenticated all seven tables; Phase V did not independently rebuild raw features.

The binary endpoint is academic noncompletion: Fail/Withdrawn = 1; Pass/Distinction = 0. Eligibility requires registration by the landmark and absence of an observed withdrawal on or before it; missing registration is excluded. Unknown withdrawal dates are not resolved using eventual outcomes in the primary risk set. A separate outcome-conditioned sensitivity excludes uncertain withdrawal records. Retain eligible inactive learners. Exclude IDs as predictors; join on the full enrolment key and aggregate only after cutting off dated events. Relative 20% course duration is primary; day 28 and day 56 are sensitivity landmarks. The strict registry contains 54 predictors (12 static, 12 engagement, 18 resource-type, six submission, three obligations, two recency and one intensity). Six additional proxy fields produce a 60-column score-informed regime. The six weekly channels share admissible temporal events; LSTM/TCN comparisons incorporate representation differences.

## Leakage and comparability controls

| Failure mode | Historical diagnosis | Corrected analysis |
|---|---|---|
| Notebook 01 repeated submission rows | Same learner/result crosses random row partitions; historical 99.43% not clean | Student-separated enrolment-level matched information; corrected ExtraTrees 72.83%, stack 74.37% |
| Notebook 02 outcome-derived dropout input | Target-derived feature in predictor matrix | Exclude dropout; reconstructed RF 88.73% contaminated vs 84.30% corrected; stack 84.70% with paired CI spanning zero |
| Notebook 03 unequal feature access | Rich inputs compared with deliberately reduced baseline | Cross every model with both feature sets; architecture and information effects distinguished |
| Notebook 04 test-informed stopping | Test used for early stopping; three-class models not comparable | Binary neural only; separate validation; five seeds, neural 94.95%, stack 95.41% mean; four of five paired intervals include zero |
| Temporal leakage | Future clicks, submissions, withdrawal and grade availability | Dated cutoffs, exclude exams/banked scores/future events, no grades in primary strict regime |
| Learner dependence | Repeat learners across years and splits | Group-disjoint nested evaluation; remove all 2014 student IDs from 2013 development and source training |
| Test-driven selection | Choose or tune based on target performance | Freeze B08 on mean development AP; fit transforms/calibration/thresholds inside training; save blinded scores before outcome join |
| Chronological source-label leakage | Course may not have completed before prediction | Latest possible month start + presentation length + 30-day buffer <= earliest target cutoff; proxy, not verified grade-release timing |

The submission-date score availability assumption is optimistic; actual result release times are unknown. Separate score-proxy from strict analysis. Full-course retrospective tasks 02/03/04, and exam-inclusive 04, are not evidence of early warning. Mixed-row and target-derived benchmarks are designated diagnostics, not competitors in the primary test.

## Class imbalance and prioritization

The enrolment risk-set distributions are unequal: 2013 development 9,940 eligible enrolments, 9,842 learners, 42.23% positive; primary 2014J 8,912 enrolments, 8,594 learners, 3,456 events (38.78%); secondary 2014B 6,286 enrolments, 6,021 learners, 2,929 events (46.60%). The 20% landmarks and historical retrospective tasks use different denominators. See T08 for event and non-event counts, no-skill AP and majority accuracy, and S20 for per-condition confusion counts and prevalence. AP is prevalence-sensitive; do not interpret changes between cohorts as a controlled causal effect.

The locked early-risk engine uses student-group stratification and preserves the eligible cohort's natural class prevalence; no synthetic oversampling or undersampling is asserted, and its model constructors do not specify explicit class weights. Report AP as primary, with AUROC, accuracy, balanced accuracy, macro-F1, class recall/precision/F1, Brier, log loss and alert recall/precision. B00 prevalence/majority is the no-skill comparator. Training-only calibration and threshold selection are separate from top-20% fixed-capacity prioritization. At seed 42, B08 on 2014J reaches AP 0.7256, accuracy 73.11% and alert recall 40.22%; on 2014B AP 0.7124, accuracy 63.11% and alert recall 31.03%. These are performance measurements, not evidence of intervention effectiveness. Subgroup diagnostics are supported descriptive estimates only (n >= 50 and events >= 15), not fairness certification.

## Inference and uncertainty

Three grouped outer and three grouped inner development folds, fixed model grid, seed 42; Phase IV retrospective repeats use seeds 42, 73, 109, 137 and 173; repeated overlapping splits are descriptive, not independent cohorts. AP superiority requires lower bound > 0 on 1,000 student-cluster bootstrap draws, one-sided Holm-adjusted p < 0.05 over 15 model contrasts from 999 grouped swaps, and lower alert recall difference >= -0.02. Accuracy CIs are pointwise, not multiplicity-adjusted. Subgroup and secondary intervals are not independently replayed. The primary B08 gate passes 10/15, not all. B05 leads primary observed AP and B04 leads secondary AP. The retired availability-gating candidate remains documented as a negative development result.

## Limits

One observational source; the wider 2014 corpus was previously exposed during Phase I. Phase IV is chronological confirmation under a locked protocol, not pristine prospective or external validation. Course completion and grade availability timestamps are proxies. The recorded blind-score seal establishes artifact consistency, not independently verified chronology of execution. No causal intervention, universal superiority, global novelty, fairness, or full independent training claim is supported. The evidence is conditional on the fitted models and specified cohorts.
