# TRACE-EDU | Valid Early-Risk Prediction

**Leakage-controlled benchmarking and temporal generalization of early academic noncompletion on OULAD**

This research artifact documents a five-phase evaluation of four historical notebooks, corrected methodological comparisons, matched model development, frozen chronological confirmation and bounded independent evidence replay. The central contribution is benchmark validity, not a newly invented architecture or universal model superiority.

## Principal evidence

| Evaluation | Frozen result | Interpretation |
|---|---|---|
| Notebook 01 | 99.43% historical; 72.83% corrected ExtraTrees, 74.37% stack | Correct student separation and unit of analysis |
| Notebook 02 | RF 88.73% contaminated, 84.30% corrected; stack 84.70% | Remove outcome-derived dropout; initial paired CI includes zero |
| Notebook 03 | Stack 84.94% reduced, 94.19% rich | Crossed design attributes substantial gain to information |
| Notebook 04 | Binary neural 94.95%, stack 95.41% five-seed means | Separate stopping validation; four of five intervals span zero |
| Primary 2014J strict | B08 AP 0.7256; accuracy 73.11%; alert recall 40.22% | 10/15 paired AP gates pass; B05 observed leader |
| Secondary 2014B strict | B08 AP 0.7124; accuracy 63.11%; alert recall 31.03% | B04 ExtraTrees leads (AP 0.7654); temporal rank reversal |

The positive endpoint is Fail or Withdrawn versus Pass or Distinction among eligible enrolments. Strict primary features exclude grades and future information. The class prevalence is 38.78% in primary 2014J and 46.60% in secondary 2014B. The selected B08 model was frozen using grouped 2013 development AP (0.7858); the original stacking model remains a comparator, and the availability-gated candidate was retired. Source completion eligibility uses a conservative 30-day buffer, not confirmed outcome-release timestamps.

## Contents

| Directory | Contents |
|---|---|
| `code/` | Exact feature/model Python modules; cleaned Phase IV notebook and historical original notebook; replay dependencies |
| `evidence/` | Phase I–V aggregate results, model registry, tuning and fitting records, calibration, sensitivity, subgroup evidence, audited protocol and evidence replay |
| `tables/` | 47 numbered table-ready exports (18 main, 29 supplementary), all seven frozen manuscript CSVs, captions and crosswalk |
| `figures/` | Seven main and five supplementary multipanel figures in PDF, SVG and 450-dpi PNG; panel index, aggregate plotting data, original rendering script |
| `provenance/` | Source-to-release mappings, archive fingerprints and explicit withheld-artifact registry |
| `docs/` | Dataset and leakage/imbalance protocol, professor-directed corrections, reproduction and release-review instructions |

## Verification

Run `python verify_release.py` from the extracted package root. The archived independent evidence replay covers 290 conditions (43 + 135 + 112), 5,037 metric values, 1,361,844 prediction events and 134 nested checksum entries. The maximum recorded metric discrepancy was 5.55e-17. Prediction events are not unique students. Fifteen primary contrasts were replayed; 22 outer membership conditions independently checked with zero student overlap. Full independent refitting and raw reconstruction were not performed.

See [dataset and validity](docs/DATASET_AND_VALIDITY.md), [reproduction guide](docs/REPRODUCE.md), [table index](tables/TABLE_INDEX.csv), [figure index](figures/Figure_index.csv) and [release review](docs/RELEASE_REVIEW.md). The official raw dataset must be obtained independently and validated using `verify_raw_data.py`.

## Scientific boundary

All historical results with leakage or unmatched features are diagnostic, not clean competitive scores. The locked primary AP criterion supports 10 of 15 comparisons, not universal superiority. The broader corpus had prior Phase I exposure: chronological confirmation is not pristine external validation. Student-linked records and original third-party notebooks are withheld; restricted evidence remains privately authenticated. No causal intervention or fairness conclusion follows. No code or data license is selected here; release remains subject to confirmed rights and author approval.

## GitHub staging

Extract the ZIP, initialize the repository from the extracted contents, review the release checklist and keep the repository private until the authors approve disclosure and licensing. Use a tagged immutable revision corresponding to the Zenodo archival snapshot. Do not upload the original private lock, runtime cache or student-linked prediction files.
