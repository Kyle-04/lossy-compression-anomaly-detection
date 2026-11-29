CREATE DATABASE IF NOT EXISTS kpi_research;

USE kpi_research;

CREATE TABLE IF NOT EXISTS experiment_results (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    kpi_id VARCHAR(128) NOT NULL,
    file_name VARCHAR(255) NULL,
    compression_method VARCHAR(16) NOT NULL,
    target_ratio INT NOT NULL,
    condition_name VARCHAR(64) NULL,

    train_effective_ratio DOUBLE NULL,
    test_effective_ratio DOUBLE NULL,

    pr_auc DOUBLE NULL,
    roc_auc DOUBLE NULL,
    raw_best_f1 DOUBLE NULL,
    raw_precision DOUBLE NULL,
    raw_recall DOUBLE NULL,
    point_adjusted_f1 DOUBLE NULL,

    test_reconstruction_mae DOUBLE NULL,
    test_reconstruction_rmse DOUBLE NULL,
    test_reconstruction_normalized_mae DOUBLE NULL,
    test_reconstruction_normalized_rmse DOUBLE NULL,

    delta_pr_auc DOUBLE NULL,
    delta_roc_auc DOUBLE NULL,
    delta_raw_best_f1 DOUBLE NULL,

    best_epoch INT NULL,
    best_val_loss DOUBLE NULL,
    runtime_seconds DOUBLE NULL,
    degenerate_scores BOOLEAN NOT NULL DEFAULT FALSE,

    imported_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    UNIQUE KEY uq_experiment_condition (
        kpi_id,
        compression_method,
        target_ratio
    )
);

CREATE USER IF NOT EXISTS 'grafana_reader'@'%'
IDENTIFIED BY 'grafana_readonly';

GRANT SELECT ON kpi_research.* TO 'grafana_reader'@'%';

FLUSH PRIVILEGES;
