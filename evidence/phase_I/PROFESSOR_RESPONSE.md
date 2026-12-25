# Professor response: corrected comparisons

Historical results are reported separately in historical_scores.csv. All scores below are new matched results.

01: Student-grouped, enrolment-level, 20% matched feature comparison.
ExtraTrees01: 72.83% mean; SD 0.71 pp (5 folds).
Stack: 74.37% mean; SD 0.42 pp (5 folds).

02: RF contaminated vs corrected and our stack on identical clean predictors.
RF02 / with_target_dropout_DIAGNOSTIC: 88.73%.
RF02 / corrected_common: 84.30%.
Stack / corrected_common: 84.70%.

03: Crossed feature/model matrix (accuracy, percentage).
features  Kaggle_reduced  Our_rich  feature_gain_pp
method                                             
DT03               80.92     92.40          1148.10
RF03               84.05     93.74           969.33
SGD03              80.00     91.48          1148.10
SVC03              83.65     92.36           870.70
Stack              84.94     94.19           924.64

04: Exam-inclusive binary neural comparison (not an early-warning task).
Neural04: 94.95%; SD 0.32 pp; macro-F1 0.8827; failure recall 0.7475.
Stack: 95.41%; SD 0.32 pp; macro-F1 0.8929; failure recall 0.7616.
Paired seed accuracy difference: 0.46 pp (SD 0.34 pp).

Interpret matched differences with paired_accuracy_contrasts.csv. Intervals describe held-out student sampling, not independent training replicates. No automatic superiority claim.
01 score availability uses submission-date proxy; 02–04 are retrospective. 04 includes exams; no early-warning inference.