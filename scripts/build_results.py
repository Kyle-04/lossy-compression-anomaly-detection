"""Rebuild the eight final research tables from saved experiment metrics.

No model training, plotting, or database connection is required.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULT_ROOT = PROJECT_ROOT / "results" / "kpi"
TABLE_ROOT = PROJECT_ROOT / "results" / "tables"
METHODS = ["paa", "pla", "dwt", "dct"]
RATIOS = [2, 4, *range(8, 101, 4)]

def load_json(path):
    with open(path, 'r') as file:
        return json.load(file)


def eligible_kpis():
    path = RESULT_ROOT / 'baseline' / 'baseline_summary.csv'
    if not path.exists():
        raise FileNotFoundError(f'Missing {path}')
    frame = pd.read_csv(path)
    if 'analysis_eligible' not in frame.columns:
        raise ValueError('baseline_summary.csv does not contain analysis_eligible')
    mask = frame['analysis_eligible'].astype(str).str.lower().isin(['true', '1'])
    eligible = frame.loc[mask, ['kpi_id', 'file_name']].copy()
    eligible['kpi_id'] = eligible['kpi_id'].astype(str)
    eligible['file_name'] = eligible['file_name'].astype(str)
    return eligible


def baseline_path(file_name):
    stem = Path(file_name).stem
    return RESULT_ROOT / 'baseline' / stem / 'metrics.json'


def compression_path(method, file_name, ratio):
    stem = Path(file_name).stem
    return RESULT_ROOT / 'compression' / method / stem / f'{method}_{ratio}x' / 'metrics.json'


def raw_row(kpi_id, file_name, metrics):
    return {'kpi_id': kpi_id, 'file_name': file_name, 'compression_method': 'raw', 'target_ratio': 1, 'condition': 'raw_1x', 'train_effective_ratio': 1.0, 'test_effective_ratio': 1.0, 'train_reconstruction_mae': 0.0, 'train_reconstruction_rmse': 0.0, 'train_reconstruction_normalized_mae': 0.0, 'train_reconstruction_normalized_rmse': 0.0, 'test_reconstruction_mae': 0.0, 'test_reconstruction_rmse': 0.0, 'test_reconstruction_normalized_mae': 0.0, 'test_reconstruction_normalized_rmse': 0.0, **metrics}


def build_master_results():
    eligible = eligible_kpis()
    rows = []
    missing = []
    for _, kpi in eligible.iterrows():
        kpi_id = str(kpi['kpi_id'])
        file_name = str(kpi['file_name'])
        base_path = baseline_path(file_name)
        if not base_path.exists():
            missing.append({'kpi_id': kpi_id, 'method': 'raw', 'ratio': 1, 'expected_path': str(base_path)})
            continue
        baseline = load_json(base_path)
        rows.append(raw_row(kpi_id, file_name, baseline))
        for method in METHODS:
            for ratio in RATIOS:
                path = compression_path(method, file_name, ratio)
                if not path.exists():
                    missing.append({'kpi_id': kpi_id, 'method': method, 'ratio': ratio, 'expected_path': str(path)})
                    continue
                metrics = load_json(path)
                rows.append({'kpi_id': kpi_id, 'file_name': file_name, 'compression_method': method, 'target_ratio': ratio, 'condition': f'{method}_{ratio}x', **metrics})
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError('No experiment results were found')
    baselines = frame.loc[frame['compression_method'] == 'raw', ['kpi_id', 'pr_auc', 'roc_auc', 'raw_best_f1', 'raw_precision', 'raw_recall']].rename(columns={'pr_auc': 'baseline_pr_auc', 'roc_auc': 'baseline_roc_auc', 'raw_best_f1': 'baseline_raw_best_f1', 'raw_precision': 'baseline_raw_precision', 'raw_recall': 'baseline_raw_recall'})
    frame = frame.merge(baselines, on='kpi_id', how='left')
    frame['delta_pr_auc'] = frame['pr_auc'] - frame['baseline_pr_auc']
    frame['delta_roc_auc'] = frame['roc_auc'] - frame['baseline_roc_auc']
    frame['delta_raw_best_f1'] = frame['raw_best_f1'] - frame['baseline_raw_best_f1']
    frame['delta_precision'] = frame['raw_precision'] - frame['baseline_raw_precision']
    frame['delta_recall'] = frame['raw_recall'] - frame['baseline_raw_recall']
    if 'degenerate_scores' not in frame.columns:
        frame['degenerate_scores'] = False
    frame['degenerate_scores'] = frame['degenerate_scores'].fillna(False).astype(bool)
    missing_frame = pd.DataFrame(missing)
    return (frame, missing_frame)


def aggregate_results(frame):
    compressed = frame.loc[frame['compression_method'].isin(METHODS)].copy()
    rows = []
    for (method, ratio), group in compressed.groupby(['compression_method', 'target_ratio']):
        n = len(group)
        rows.append({'compression_method': method, 'target_ratio': int(ratio), 'kpi_count': n, 'mean_effective_ratio': group['test_effective_ratio'].mean(), 'mean_pr_auc': group['pr_auc'].mean(), 'std_pr_auc': group['pr_auc'].std(), 'median_pr_auc': group['pr_auc'].median(), 'mean_delta_pr_auc': group['delta_pr_auc'].mean(), 'std_delta_pr_auc': group['delta_pr_auc'].std(), 'median_delta_pr_auc': group['delta_pr_auc'].median(), 'mean_roc_auc': group['roc_auc'].mean(), 'std_roc_auc': group['roc_auc'].std(), 'median_roc_auc': group['roc_auc'].median(), 'mean_delta_roc_auc': group['delta_roc_auc'].mean(), 'mean_raw_best_f1': group['raw_best_f1'].mean(), 'std_raw_best_f1': group['raw_best_f1'].std(), 'median_raw_best_f1': group['raw_best_f1'].median(), 'mean_delta_raw_best_f1': group['delta_raw_best_f1'].mean(), 'mean_precision': group['raw_precision'].mean(), 'mean_recall': group['raw_recall'].mean(), 'mean_point_adjusted_f1': group['point_adjusted_f1'].mean(), 'mean_test_normalized_mae': group['test_reconstruction_normalized_mae'].mean(), 'mean_test_normalized_rmse': group['test_reconstruction_normalized_rmse'].mean(), 'mean_runtime_seconds': group['runtime_seconds'].mean(), 'median_runtime_seconds': group['runtime_seconds'].median(), 'mean_best_epoch': group['best_epoch'].mean(), 'median_best_epoch': group['best_epoch'].median(), 'degenerate_count': int(group['degenerate_scores'].sum()), 'fraction_pr_auc_improved': float((group['delta_pr_auc'] > 0).mean()), 'fraction_f1_improved': float((group['delta_raw_best_f1'] > 0).mean())})
    return pd.DataFrame(rows).sort_values(['compression_method', 'target_ratio']).reset_index(drop=True)


def write_tables(frame, aggregate, missing):
    frame.to_csv(TABLE_ROOT / 'all_kpi_results_rebuilt.csv', index=False)
    aggregate.to_csv(TABLE_ROOT / 'aggregate_by_method_ratio_rebuilt.csv', index=False)
    missing.to_csv(TABLE_ROOT / 'missing_conditions.csv', index=False)
    expected_compressed = len(eligible_kpis()) * len(METHODS) * len(RATIOS)
    compressed = frame.loc[frame['compression_method'].isin(METHODS)]
    completeness = pd.DataFrame([{'eligible_kpis': len(eligible_kpis()), 'methods': len(METHODS), 'ratios_per_method': len(RATIOS), 'expected_compressed_conditions': expected_compressed, 'observed_compressed_conditions': len(compressed), 'missing_conditions': len(missing.loc[missing['method'] != 'raw'] if not missing.empty else []), 'duplicate_conditions': int(compressed.duplicated(['kpi_id', 'compression_method', 'target_ratio']).sum())}])
    completeness.to_csv(TABLE_ROOT / 'experiment_completeness.csv', index=False)
    method_summary = compressed.groupby('compression_method').agg(mean_delta_pr_auc=('delta_pr_auc', 'mean'), median_delta_pr_auc=('delta_pr_auc', 'median'), mean_delta_roc_auc=('delta_roc_auc', 'mean'), mean_delta_f1=('delta_raw_best_f1', 'mean'), mean_normalized_rmse=('test_reconstruction_normalized_rmse', 'mean'), degenerate_runs=('degenerate_scores', 'sum')).reset_index()
    method_summary.to_csv(TABLE_ROOT / 'method_summary.csv', index=False)

def write_additional_tables(frame, aggregate):
    compressed = frame.loc[frame["compression_method"].isin(METHODS)].copy()
    correlation_rows = []
    for method in METHODS:
        group = compressed.loc[compressed['compression_method'] == method]
        correlation_rows.append({'method': method, 'rmse_vs_delta_pr_auc_spearman': group[['test_reconstruction_normalized_rmse', 'delta_pr_auc']].corr(method='spearman').iloc[0, 1], 'ratio_vs_delta_pr_auc_spearman': group[['target_ratio', 'delta_pr_auc']].corr(method='spearman').iloc[0, 1], 'ratio_vs_rmse_spearman': group[['target_ratio', 'test_reconstruction_normalized_rmse']].corr(method='spearman').iloc[0, 1]})
    correlations = pd.DataFrame(correlation_rows)
    correlations.to_csv(TABLE_ROOT / 'correlations_by_method.csv', index=False)

    best_rows = aggregate.loc[aggregate.groupby('compression_method')['mean_delta_pr_auc'].idxmax()].copy().sort_values('mean_delta_pr_auc', ascending=False)
    best_rows.to_csv(TABLE_ROOT / 'best_ratio_by_method.csv', index=False)

    sensitivity = compressed.groupby(['kpi_id', 'compression_method'], as_index=False).agg(mean_delta_pr_auc=('delta_pr_auc', 'mean'), worst_delta_pr_auc=('delta_pr_auc', 'min'), best_delta_pr_auc=('delta_pr_auc', 'max'))
    sensitivity.to_csv(TABLE_ROOT / 'per_kpi_method_sensitivity.csv', index=False)


TABLE_FILES = (
    "all_kpi_results_rebuilt.csv", "aggregate_by_method_ratio_rebuilt.csv",
    "missing_conditions.csv", "experiment_completeness.csv", "method_summary.csv",
    "correlations_by_method.csv", "best_ratio_by_method.csv",
    "per_kpi_method_sensitivity.csv",
)


def read_table(path):
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def verify_tables(previous_dir):
    for filename in TABLE_FILES:
        old = read_table(previous_dir / filename)
        new = read_table(TABLE_ROOT / filename)
        pd.testing.assert_frame_equal(old, new, check_dtype=False,
                                      check_exact=False, rtol=1e-9, atol=1e-12)
        print(f"Verified: {filename}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-against", type=Path,
                        help="Compare all eight rebuilt CSVs with the previous tables.")
    args = parser.parse_args()
    frame, missing = build_master_results()
    expected = len(eligible_kpis()) * (1 + len(METHODS) * len(RATIOS))
    if not missing.empty or len(frame) != expected or frame.duplicated(
        ["kpi_id", "compression_method", "target_ratio"]
    ).any():
        raise RuntimeError("Incomplete or duplicate experiment grid; existing tables were not overwritten.")
    aggregate = aggregate_results(frame)
    TABLE_ROOT.mkdir(parents=True, exist_ok=True)
    write_tables(frame, aggregate, missing)
    write_additional_tables(frame, aggregate)
    print(f"Built {len(frame)} experiment rows across {len(eligible_kpis())} eligible KPIs.")
    if args.verify_against is not None:
        verify_tables(args.verify_against)
        print("All eight tables match the previous results.")


if __name__ == "__main__":
    main()
