# Lossy Compression and Anomaly Detection in KPI Time Series

This research project investigates how lossy time-series compression affects reconstruction fidelity and anomaly detection performance. It also provides **KPI Compression Lab**, an interactive, Docker-deployable application for examining the completed experiments.

## Quick start: interactive product

Install Docker with Docker Compose v2. From the repository root, verify that `results/tables/all_kpi_results_rebuilt.csv` is present, then run:

```bash
docker compose up --build -d
```

Open [http://localhost:3000](http://localhost:3000). The default local demonstration login is `admin` / `admin`; Grafana may prompt for a password change on first login. The dashboard and MySQL data source are provisioned automatically. The one-shot results loader must complete successfully before Grafana starts. No Python installation or model retraining is required to run the product.

See [DOCKER_SETUP.md](DOCKER_SETUP.md) for deployment, verification and shutdown instructions.

## Research question

How do the type and degree of lossy compression affect an LSTM encoder-decoder's ability to distinguish anomalies from normal observations in KPI time series? The study compares detection performance against an uncompressed baseline and examines its relationship with reconstruction error and effective compression ratio.

## Experimental design

- Dataset: [KPI Anomaly Detection](https://github.com/NetManAIOps/KPI-Anomaly-Detection), Finals dataset, using its supplied training and labeled test splits.
- 29 processed univariate KPI series; 21 selected for the compression analysis after structural and baseline-performance screening.
- Four compression methods: piecewise aggregate approximation (PAA), piecewise linear approximation (PLA), discrete wavelet transform (DWT), and discrete cosine transform (DCT).
- 26 target compression ratios per method: 2:1, 4:1, and 8:1 through 100:1 in increments of four.
- 2,184 compressed conditions and 21 matching raw baselines, for 2,205 final analysis records.
- Separate LSTM encoder-decoder training for each condition on its reconstructed training series, with evaluation on the corresponding reconstructed test series; original labels are retained.
- Primary detection metric: average precision (named `pr_auc` in the implementation). Secondary metrics include ROC-AUC, retrospective best F1, precision, recall and point-adjusted F1. Reconstruction metrics include MAE and RMSE, including standard-deviation-normalized versions.

## Architecture

```text
KPI dataset -> preprocessing -> raw baseline evaluation
                            -> eligible KPI selection
                            -> compression / reconstruction
                            -> condition-specific LSTM-ED evaluation
                            -> per-condition metrics.json
                            -> rebuilt results CSVs
                                                       |
                                                       v
                               Docker Compose: Python loader -> MySQL -> Grafana
```

The product imports the completed results rather than training new models or accepting new datasets through the dashboard. The dashboard offers Aggregate, DWT, DCT, PAA and PLA views, with KPI and compression-ratio filters, detection-performance comparisons, reconstruction fidelity, and detailed result tables.

## Repository layout

| Path | Purpose |
| --- | --- |
| `scripts/` | Dataset download, preprocessing, baseline evaluation, compression sweep and results aggregation |
| `src/compression/` | Compression algorithms and reconstruction metrics |
| `src/lstm_ed/` | LSTM encoder-decoder implementation |
| `notebooks/KPI_EDA.ipynb` | Exploratory data analysis |
| `data/KPI/` | Downloaded and processed dataset (generated locally; may not be included in Git) |
| `results/kpi/` | Individual experiment metrics, baseline summaries and sweep summaries |
| `results/tables/` | Final rebuilt analysis tables |
| `docker/` | Database schema, results loader, dashboard and provisioning configuration |
| `docker-compose.yml` | Orchestration of the local product |

## Reproduce the research

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for dependencies, exact execution order, cache behavior, methodological settings, and verification. Full model training is separate from product deployment and may require substantial compute. The provided final CSV supports deployment without repeating the research.

## Interpretation and limitations

The study measures scalar representation ratios, not actual serialized byte sizes or network bandwidth savings. Compression and reconstruction are performed on complete train and test series separately, and the model uses overlapping windows and teacher-forced reconstruction, so results represent offline analysis rather than demonstrated real-time detection. Eligibility depends partly on raw performance on the labeled test set; findings apply to the selected cohort. Best F1 uses a threshold optimized retrospectively on test labels, and point-adjusted metrics use test event labels. These are descriptive benchmark metrics, not estimates of prospective threshold performance. Average precision and ROC-AUC provide threshold-independent ranking measures. No external dataset generalization or causal deployment benefit is established by this design alone.

## Dataset attribution

The source KPI dataset is maintained in the NetManAIOps KPI-Anomaly-Detection repository. Refer to that repository's README and license for attribution and redistribution conditions. Raw and processed dataset files are not required for the dashboard deployment.

Static publication figures and the original plotting script can be preserved separately from the product repository; Grafana is the interactive visualization interface.
