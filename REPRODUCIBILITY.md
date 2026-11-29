# Research reproducibility

## Scope

There are two distinct workflows: running the Docker dashboard from the finalized CSV (see `DOCKER_SETUP.md`), and regenerating the research experiments and analysis tables. The latter requires the original dataset and a Python research environment. A clean Docker-volume deployment was tested; complete retraining in a new environment has not been independently verified.

## Environment

Use Python 3.11 as a recommended starting point (the original repository contains CPython 3.11 cache artifacts). Install the dependencies listed in `requirements.txt` in a virtual environment. For PyTorch with CUDA acceleration, select a build compatible with the machine's CUDA driver and platform. The script uses CUDA if available, otherwise CPU. An exact version list should be captured from the original training environment, if still available. The seed is set to 42, but exact results across different hardware, library versions or GPU kernels are not guaranteed.

Example for Windows Command Prompt:

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

On Linux/macOS use `python3.11 -m venv .venv` and `source .venv/bin/activate`. Git must be installed for dataset download. Execute all following commands from the repository root.

## Full pipeline

```bash
python scripts/download_kpi_dataset.py
python scripts/prepare_kpi.py
python scripts/run_kpi_baseline.py
python scripts/run_kpi_compression_experiments.py
python scripts/build_results.py
```

1. The download script clones `https://github.com/NetManAIOps/KPI-Anomaly-Detection.git` into `data/KPI/raw/KPI-Anomaly-Detection`. It skips download if the directory exists and uses a shallow clone of the repository's current revision. For stricter reproducibility, record the actual dataset commit and retain the dataset archives subject to their license.
2. Preprocessing extracts `phase2_train.csv.zip` and `phase2_ground_truth.hdf.zip` from `Finals_dataset`, removes invalid/missing rows, sorts observations by timestamp within each shared KPI, and writes per-KPI NPZ files and `manifest.csv`. Both training and test labels are retained. Structural eligibility requires at least 200 contiguous normal training points, at least 100 test points, and both classes in the test set.
3. Baseline training reads structurally eligible KPIs and stores metrics in `results/kpi/baseline/<kpi>/metrics.json`, along with `baseline_summary.csv`, `baseline_aggregate.csv` and `eligible_kpis.csv`. The compression cohort requires raw ROC-AUC >= 0.70 and average precision above the full test series' anomaly prevalence. The completed study selected 21 of 29 processed KPIs.
4. The compression sweep runs PAA, PLA, DWT and DCT for each selected KPI at 26 ratios (2, 4, 8, 12, ..., 100). It reconstructs training and test signals separately and trains a new detector for every condition. Metrics are stored in `results/kpi/compression/<method>/<kpi>/<method>_<ratio>x/metrics.json`. Intermediate summaries are written in `results/kpi/summary/`.
5. Results aggregation rebuilds the master results from the eligible baseline summary and individual metric JSON files, not the intermediate sweep summaries. It writes final tables in `results/tables/`. The final master CSV is `all_kpi_results_rebuilt.csv` and is the Docker loader's input.

## Resuming or rebuilding

Existing baseline and compression metric files are reused by default. The compression script accepts `--methods`, `--ratios` and `--force`. For example, `python scripts/run_kpi_compression_experiments.py --methods dct --ratios 2 4` runs or reuses that subset and rewrites intermediate sweep summaries for the subset. It does not replace the full rebuilt analysis tables until results aggregation is run. The default full sweep is recommended for regenerating all conditions. The baseline script has no command-line force option; it calls `run_all_baselines(force=False)`.

For a genuine from-scratch retraining, use a separate checkout or back up and move the existing generated result directories outside the repository before executing the full pipeline. Do not overwrite the final submitted metrics merely to test the scripts. Model weights are not saved by the uploaded baseline implementation; metrics and the original training code are the preserved artifacts. To regenerate analysis tables without retraining, retain `baseline_summary.csv` and all relevant `metrics.json` files and run only `python scripts/build_results.py`.

The results builder does not generate static figures. Review `experiment_completeness.csv` and `missing_conditions.csv` after the run, because the compression runner catches individual failures and may continue.

## Fixed model settings

| Parameter | Value |
| --- | --- |
| Input/output feature count | 1 |
| LSTM layers | 1 |
| Hidden size | 1 |
| Random seed | 42 |
| Sequence length / stride | 100 / 10 |
| Batch size | 64 |
| Maximum epochs | 200 |
| Optimizer / learning rate | Adam / 0.005 |
| Loss | MSE |
| Validation fraction | 25%, at least one sequence per retained normal segment |
| Early stopping patience | 15 epochs |
| Scaling | StandardScaler fitted only on normal training-fit segments |

Training windows are drawn from contiguous normal-labeled segments split into chronological fit and validation portions. Teacher forcing is used during training, validation and test reconstruction. The decoder reconstructs in reverse order, then restores original order. Overlapping window predictions are averaged. Only covered test points are scored. Squared reconstruction errors are standardized using validation error mean and standard deviation (floor 1e-8), then clipped below at zero. Constant scores are flagged as degenerate.

## Compression methods and ratios

| Method | Representation |
| --- | --- |
| PAA | Mean per fixed block of length R |
| PLA | Least-squares slope and intercept per block of length 2R |
| DCT | First ceil(N/R) orthonormal DCT coefficients, inverse transform with the others zeroed |
| DWT | db4 wavelet with periodization; largest-magnitude coefficients, retaining up to ceil(N/(2R)) per feature and counting both values and indices |

R is the target ratio, N is the number of observations in the univariate signal. Effective ratio is original scalar count divided by retained scalar count. This accounting does not measure serialized storage, index byte widths, headers, transform metadata or actual transport cost. Compression fidelity is measured on the original and reconstructed signals using MAE, RMSE and their normalized forms (divided by original standard deviation, with floor 1e-12).

## Evaluation and limitations

`pr_auc` is scikit-learn's average precision, not trapezoidal integration of the precision-recall curve. `delta_pr_auc` subtracts the matching raw KPI's average precision; positive means improvement relative to that raw baseline. ROC-AUC is also reported. Best F1, precision and recall use the threshold that maximizes F1 on the labeled test series; point-adjusted metrics additionally use labeled event boundaries. These threshold-dependent metrics are retrospective, not a validated deployment operating point. Because analysis eligibility uses test performance, findings are conditional on the selected cohort. Compression over entire splits and teacher-forced overlapping window reconstruction constitute an offline setup. The archived static presentation figures use confidence intervals calculated as mean +/- 1.96 * sample standard deviation / sqrt(n) and are approximate descriptive intervals, not a multiple-comparison-corrected significance test.

## Expected completed grid

| Condition | Count |
| --- | ---: |
| Raw | 21 |
| DCT | 546 |
| DWT | 546 |
| PAA | 546 |
| PLA | 546 |
| Total | 2,205 |

Expected `missing_conditions` and `duplicate_conditions` are both zero in the final completeness table. The original clean product deployment imported 2,205 records. Retraining may produce different numerical metrics or eligibility decisions, so verify the resulting grid rather than assuming that counts prove numerical equivalence.

## Artifacts to preserve

Keep the original data source information, processed manifest, baseline eligibility summary, per-condition metrics, final rebuilt tables and source code; retain the original static plots and plotting script in a separate archive for the paper. Large generated artifacts are excluded from Git by default; retain them in an academic submission archive or separate artifact bundle where permitted by dataset licensing. A product-only checkout needs the final rebuilt CSV, Compose file and Docker configuration, not the original dataset or saved experiment JSON files.
