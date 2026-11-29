# KPI Compression Lab: Docker deployment

## Prerequisites

- Docker Engine or Docker Desktop, with Docker Compose v2.
- Docker running and network access for the initial image pulls and Python dependency installation.
- Ports 3000 and 3306 available on the host, as defined in the supplied Compose configuration.
- Run commands from the repository root.
- The finalized `results/tables/all_kpi_results_rebuilt.csv` must be present. It contains 2,205 analysis records. If it is missing, obtain the final results table from the research artifacts or regenerate it from the saved per-condition metrics as described in `REPRODUCIBILITY.md`.

## Start the product

```bash
docker compose config --quiet
docker compose up --build -d
```

The stack initializes MySQL 8.4 and its schema, builds a Python 3.12 results-loader image, imports the CSV, and starts Grafana 13.3.2 after the loader succeeds. Grafana loads the provisioned MySQL data source and dashboard JSON. No manual imports or model training are needed.

Open [http://localhost:3000](http://localhost:3000) and sign in with the local demo account (`admin` / `admin`). Change the password if prompted. The KPI Compression Lab dashboard is configured as the default homepage; it is also available from the Dashboards menu.

## Verify deployment

```bash
docker compose ps -a
docker compose logs results-loader
docker compose logs grafana
```

Expected service status:

| Service | Expected status |
| --- | --- |
| `mysql` | Running, healthy |
| `results-loader` | Exited (0), intentionally |
| `grafana` | Running |

Expected loader output for a clean deployment of the supplied results:

```text
Imported/updated 2205 rows. Database now contains 2205 experiment rows.
```

In Grafana Explore, select `KPI Research MySQL` and use the SQL code editor (table format):

```sql
SELECT compression_method, COUNT(*) AS total_results,
       COUNT(DISTINCT kpi_id) AS unique_kpis,
       COUNT(DISTINCT target_ratio) AS unique_ratios
FROM experiment_results
GROUP BY compression_method;
```

Expected counts: raw = 21 (one ratio); dct, dwt, paa and pla = 546 each (26 ratios each). The total is 2,205 rows covering 21 KPIs. Verify the five tabs and both global filters.

Before the results-path refactor, the clean-volume deployment was successfully tested on November 29, 2026, using Compose project `kpi-clean-test`; the loader exited with code 0 and imported 2,205 rows, and the dashboard rendered successfully. Docker reported Grafana started after approximately 17.7 seconds using cached build layers. First-time startup may take longer. This validates the earlier product startup using saved results, not complete retraining or a cold-cache build. After moving the CSV to `results/tables/`, repeat the startup verification.

## Stop and restart

```bash
docker compose down
docker compose up --build -d
```

Named database and Grafana volumes are preserved by `down` without `-v`.

For a deliberately destructive reset of the current project's stored database and Grafana settings, use `docker compose down -v` only after backing up any wanted state. A subsequent startup recreates the services from the source files and CSV. This does not delete the repository's CSV or research files.

## Configuration files

- `docker/mysql/init.sql`: schema and initial database configuration.
- `docker/loader/Dockerfile` and `load_results.py`: one-shot CSV import/upsert.
- `docker/grafana/provisioning/datasources/mysql.yml`: data source provisioning.
- `docker/grafana/provisioning/dashboards/dashboard.yml`: file provider.
- `docker/grafana/dashboards/kpi_compression_lab.json`: dashboard definition.

## Troubleshooting

- Missing CSV: ensure the final table is included at the exact repository-relative path above.
- Grafana does not start: inspect `docker compose ps -a` and `docker compose logs results-loader` first. Grafana waits for a successful import.
- Port conflict: stop the other application or adjust the host port mappings and URL.
- Missing provisioning directories: the optional `plugins` and `alerting` folders may be empty; their absence can cause harmless log messages if those provisioning features are unused.
- Provisioned dashboard changes: edit the source JSON rather than relying on saved UI edits. The source is mounted read-only.

## Security and reproducibility scope

The Compose file uses deliberately simple local-demo credentials. Its published ports may be accessible from other devices depending on host networking/firewall configuration. Do not expose this stack to the public internet; change credentials and restrict host bindings before broader deployment. MySQL's 8.4 tag and the Python 3.12-slim base tag can receive updates, and loader packages are not fully locked; Grafana is pinned to 13.3.2. The test verifies the submitted product configuration, not byte-for-byte deterministic builds.
