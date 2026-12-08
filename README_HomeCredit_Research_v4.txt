Home Credit Default Risk - Research Pipeline v4
================================================

WHAT IS INCLUDED
----------------
- build_features.py
  Aggregates the six historical tables to SK_ID_CURR and writes the merged
  multi-table train/test parquet files plus application-only train/test files.
- research_pipeline.py
  Runs the requested 5-fold experiments for LR, Decision Tree, Random Forest,
  LightGBM, and XGBoost, followed by the literature-inspired methods,
  feature-selection/ratio/threshold/ensemble ablations, and combinations.
- requirements.txt
  Python package requirements.

This package is for the report experiments. It intentionally does not include
finalize_submission.py; final full-data refitting/submission generation is a
separate task from producing the research comparison results.

INPUT DATA
----------
Put these eight Kaggle CSV files in ./dataset/:
  application_train.csv
  application_test.csv
  bureau.csv
  bureau_balance.csv
  previous_application.csv
  POS_CASH_balance.csv
  credit_card_balance.csv
  installments_payments.csv

INSTALL
-------
  python -m pip install -r requirements.txt

The chunked SMOTENC implementation subclasses imbalanced-learn internals.
Use imbalanced-learn==0.14.1 as pinned in requirements.txt. The full Home
Credit pipeline has not been run end-to-end in this environment; the SMOTENC
path, downstream LightGBM/XGBoost sparse fitting, BMA-inspired routine, and
nested-threshold routine were checked with small synthetic smoke tests only.

RUN
---
From the folder containing build_features.py and research_pipeline.py:
  python build_features.py
  python -u research_pipeline.py

The pipeline prints progress immediately and writes research_results/pipeline.log.
Each completed experiment also writes its own checkpoint under
research_results/experiment_checkpoints/ (OOF predictions, summary, and fold
metrics), so results from already completed experiments remain available if a
later experiment fails or the computer restarts. The final consolidated CSV/NPZ
files are written when all stages finish.

EXPERIMENT DESIGN
-----------------
Stage 1 - Conventional baselines
  - Logistic Regression, Decision Tree, Random Forest, LightGBM, XGBoost.
  - LR/DT/RF use training-row caps of 60,000/100,000/100,000 per fold for
    resource control. LightGBM and XGBoost use the complete outer-training fold.
  - These classic-model caps must be disclosed when comparing models.

Stage 2 - Imbalance methods, BOTH LightGBM and XGBoost
  - class_weight: positive-class cost weighting.
  - rus_1.0: one random undersampling run to a 1:1 class ratio.
  - ros_1.0: random oversampling to a 1:1 class ratio.
  - multi_rus: five independently undersampled models with averaged
    probabilities. This is an ensemble, not Bayesian Model Averaging.
  - smotenc: mixed-type SMOTENC with a stratified maximum of 40,000 rows
    sampled from each outer training fold, then resampled to 1:1. The outer
    validation fold is never downsampled and never enters the sampler.
  - bma_rus: BIC-inspired pseudo-model averaging adaptation, described below.

SMOTENC 40,000-ROW DESIGN
-------------------------
1. In each outer CV fold, only that fold's training partition is eligible for
   sampling. If it contains more than 40,000 rows, 40,000 are selected using
   stratified sampling, preserving the original positive/negative proportion
   as closely as integer allocation allows. If it contains 40,000 rows or
   fewer, all training rows are retained.
2. Imputation, numeric scaling, category encoding, and SMOTENC are fitted only
   on this sampled training subset. The full outer validation fold is
   transformed using those fitted objects and remains at its original size.
3. The sampler uses sampling_strategy='auto' (minority class brought up to the
   majority count within the 40,000-row sample), k_neighbors=5, and chunked
   synthetic-row generation with batch size 256.
4. Object/category/bool columns and binary FLAG_* columns are treated as
   categorical. Engineered historical count/ratio/dummy aggregate columns
   remain numeric features.
5. smotenc_sampling_audit.csv records original fold size, sampled row count,
   class counts, synthetic row count, output row count, feature counts, and
   validation row count. A partial audit CSV is updated after each fold.

The 40,000 cap is an engineering/resource constraint selected for this
experiment. It is NOT a cap required by the cited papers. The cap reduces
resource use but is not a mathematical guarantee against every memory error:
the neighbor structures and the full resampled output still occupy memory. The result must be
reported as “SMOTENC with stratified 40,000-row training subset,” not as
full-fold SMOTENC. Since the other methods use the full outer training fold,
this is not a perfectly sample-size-matched comparison. If SMOTENC performs
worse, report that it did not improve performance under this constrained
setup; do not conclude that SMOTENC is inherently inferior or that the paper
used a 40,000-row cap.

Literature alignment and limitations:
  - Random under-sampling, random over-sampling, SMOTE-family sampling, and
    cost-sensitive learning are represented by the implemented methods.
  - The Monje et al. paper uses standard SMOTE, RU, and RO. SMOTENC here is a
    categorical-aware adaptation for Home Credit's mixed-type features, not an
    exact reproduction of standard SMOTE.
  - Weng et al. lists RO, SMOTE, ADASYN, Borderline-SMOTE, RU, SMOTE-ENN, and
    SMOTE-Tomek. This pipeline implements RO, RU, and the SMOTENC adaptation;
    it does not implement the other four sampling methods.
  - Song et al.'s OC-SVM + NSGA-II rating-specific multi-objective ensemble is
    a distinct architecture and is not reproduced by this two-booster pipeline.

BMA-RUS ADAPTATION
------------------
The pipeline does not claim exact reproduction of Weng et al.'s BMA. It uses
nested top-gain feature subsets (25%, 50%, 75%, 100%). Candidate models are
trained with RUS 1:1 on an inner 80% split and scored on the untouched inner
20% at its natural class prevalence. The score is

  score = k * log(n_calibration) - 2 * calibration_log_likelihood,

where k is the number of selected input features, used only as a complexity
proxy. Candidate weights are proportional to exp(-0.5 * delta_score). The
weighted candidate models are then refitted on the complete outer training
fold before predicting the outer validation fold. This is a BIC-inspired
pseudo-model-averaging adaptation, not textbook BIC for boosted trees, not a
full Bayesian posterior, and not an exact reproduction of the paper's
exhaustive feature-combination/SHAP analysis. Candidate scores and weights are
saved in bma_candidate_weights.csv.

Stage 3 - Ablations / optimization
  - Gain > 0 feature selection, fitted separately inside each outer fold.
  - Pearson correlation filter at |r| > 0.98.
  - RUS ratios 0.25, 0.50, and 1.00 for both boosters. Ratio 1.00 reuses the
    identical Stage 2 RUS 1:1 OOF predictions rather than rerunning it.
  - Nested threshold selection: each outer training fold is split into inner
    fit/calibration partitions (80/20). The threshold is selected on the
    calibration partition and evaluated on the untouched outer validation
    fold using the same model fitted on inner-fit data. Threshold metrics are
    separate from the full-training-fold OOF baseline metrics.
  - Fixed 50:50 LGBM+XGB ensembles for baseline, class_weight, multi_rus,
    bma_rus, and Gain>0 baseline.
  - Application-only vs multi-table comparison for both LightGBM and XGBoost,
    using the same five outer folds. No individual historical-table removal
    ablations are performed.

Stage 4 - Combinations
  - Gain>0 + class_weight.
  - Gain>0 + RUS 0.25.
  - Gain>0 + Multi-RUS.
  - Gain>0 + BMA-RUS.
  Each combination is evaluated with both LightGBM and XGBoost. A 50:50
  cross-model ensemble is also evaluated for each combination. Baseline
  LGBM:XGB ensemble weights 0.25:0.75, 0.50:0.50, and 0.75:0.25 are
  predeclared, not optimized against the same OOF labels.

METHODOLOGICAL SAFEGUARDS
-------------------------
1. Historical tables are aggregated to SK_ID_CURR before left joins.
2. Train/test columns and IDs are checked; application-only row order is
   checked against merged data before its CV comparison.
3. Missingness/constant filters are fitted on the relevant training partition.
4. Category vocabularies, imputers, scalers, and SMOTENC are fitted without
   using outer validation data.
5. Feature selection is fitted inside outer training folds.
6. Class-weight/resampling prior correction is an approximate label-shift
   correction, not probability calibration; interpret Log-Loss cautiously.
7. Thresholds are selected using inner calibration data, not outer validation.
8. Report fold mean and standard deviation, OOF ROC-AUC/AP/Log-Loss, and
   threshold-dependent metrics. Do not select a final model solely by the
   largest mean ROC-AUC.
9. N_JOBS=4 limits parallelism to reduce resource contention; change it only
   after considering available CPU cores and RAM.

IMPORTANT REMAINING COURSE REQUIREMENT
--------------------------------------
External data augmentation is NOT implemented in this version. It remains a
mandatory course requirement. The source dataset and a defensible integration
or augmentation design must be finalized and tested as a separate experiment
before claiming all course requirements are complete. Do not concatenate
unmatched external datasets or assign their labels as Home Credit TARGET.

OUTPUTS (./research_results/)
-----------------------------
- pipeline.log
- all_experiment_summary.csv
- application_only_vs_multitable.csv
- all_fold_metrics.csv
- all_oof_predictions.npz
- stage3_threshold_nested_cv.csv
- stage4_candidate_comparison.csv
- bma_candidate_weights.csv
- smotenc_sampling_audit.csv
- smotenc_sampling_audit_partial.csv (updated during execution)
- experiment_manifest.json
- experiment_checkpoints/ (per-experiment OOF, summary, and fold metrics)

The final candidate comparison is a reporting aid only. The script does not
select or declare a final winning model automatically.
