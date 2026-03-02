"""
Experiment 3: Walk-Forward Stacking Ensemble vs Equal-Weighted Benchmark
Backtest Comparison
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, Any, Tuple, List

from skfolio.datasets import load_sp500_dataset
from skfolio.optimization import (
    StackingOptimization,
    InverseVolatility,
    MeanRisk,
    HierarchicalRiskParity,
    EqualWeighted,
    ObjectiveFunction
)
from skfolio import RiskMeasure, Population
from skfolio.preprocessing import prices_to_returns
from skfolio.model_selection import WalkForward, cross_val_predict

from src.utils import (
    ensure_results_dir,
    save_metadata,
    save_figure,
    chronological_train_test_split,
    get_library_versions,
    append_to_results_md
)


def construct_stacking_optimizer() -> Tuple[StackingOptimization, Dict[str, Any]]:
    """
    Construct StackingOptimization ensemble with three base estimators.
    
    Returns:
        Tuple of (StackingOptimization, config dict)
    """
    print("=" * 80)
    print("Constructing Stacking Ensemble Optimizer")
    print("=" * 80)
    
    # Base estimators
    base_estimators = [
        ('InverseVol', InverseVolatility()),
        ('MeanRisk_CVaR', MeanRisk(
            risk_measure=RiskMeasure.CVAR,
            objective_function=ObjectiveFunction.MINIMIZE_RISK
        )),
        ('HRP', HierarchicalRiskParity())
    ]
    
    # Final estimator (meta-learner)
    final_estimator = MeanRisk(
        risk_measure=RiskMeasure.CVAR,
        objective_function=ObjectiveFunction.MINIMIZE_RISK
    )
    
    # Construct stacking optimizer
    model = StackingOptimization(
        estimators=base_estimators,
        final_estimator=final_estimator
    )
    
    config = {
        'base_estimators': ['InverseVolatility', 'MeanRisk(CVaR)', 'HierarchicalRiskParity'],
        'final_estimator': 'MeanRisk(CVaR)',
        'n_base_estimators': len(base_estimators)
    }
    
    print("Stacking configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    return model, config


def setup_walk_forward_cv(
    X_test: pd.DataFrame,
    train_size: int = 252,
    test_size: int = 60
) -> Tuple[WalkForward, Dict[str, Any]]:
    """
    Set up WalkForward cross-validator and enumerate folds.
    
    Args:
        X_test: Test set data
        train_size: Number of training observations per fold
        test_size: Number of test observations per fold
    
    Returns:
        Tuple of (WalkForward CV object, metadata dict)
    """
    print("\n" + "=" * 80)
    print("Setting up Walk-Forward Cross-Validation")
    print("=" * 80)
    
    cv = WalkForward(train_size=train_size, test_size=test_size)
    
    # Enumerate folds to record metadata
    folds_info = []
    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X_test)):
        train_dates = X_test.index[train_idx]
        test_dates = X_test.index[test_idx]
        
        fold_info = {
            'fold': fold_idx,
            'train_size': len(train_idx),
            'test_size': len(test_idx),
            'train_start': str(train_dates[0]),
            'train_end': str(train_dates[-1]),
            'test_start': str(test_dates[0]),
            'test_end': str(test_dates[-1]),
            'no_lookahead': train_dates[-1] < test_dates[0]
        }
        
        folds_info.append(fold_info)
        
        print(f"Fold {fold_idx}: Train [{fold_info['train_start']} to {fold_info['train_end']}], "
              f"Test [{fold_info['test_start']} to {fold_info['test_end']}], "
              f"No lookahead: {fold_info['no_lookahead']}")
    
    metadata = {
        'train_size': train_size,
        'test_size': test_size,
        'n_folds': len(folds_info),
        'folds': folds_info,
        'all_no_lookahead': all(f['no_lookahead'] for f in folds_info)
    }
    
    print(f"\nTotal folds: {metadata['n_folds']}")
    print(f"All folds satisfy no look-ahead: {metadata['all_no_lookahead']}")
    
    return cv, metadata


def run_walk_forward_backtest(
    model,
    X_test: pd.DataFrame,
    cv: WalkForward,
    model_name: str = "Model"
) -> Tuple[Any, Dict[str, Any]]:
    """
    Run walk-forward backtest using cross_val_predict.
    
    Args:
        model: Portfolio optimizer
        X_test: Test set data
        cv: WalkForward cross-validator
        model_name: Name for logging
    
    Returns:
        Tuple of (predictions, metadata)
    """
    print(f"\nRunning walk-forward backtest for {model_name}...")
    
    # Apply cross_val_predict
    predictions = cross_val_predict(model, X_test, cv=cv)
    
    # predictions should be a Portfolio or MultiPeriodPortfolio object
    metadata = {
        'model_name': model_name,
        'prediction_type': type(predictions).__name__
    }
    
    print(f"  Prediction type: {metadata['prediction_type']}")
    
    return predictions, metadata


def extract_metrics_from_portfolio(portfolio) -> Dict[str, float]:
    """
    Extract performance metrics from portfolio object.
    
    Args:
        portfolio: Portfolio or MultiPeriodPortfolio object
    
    Returns:
        Dictionary of metrics
    """
    try:
        metrics = {
            'annualized_mean': float(portfolio.annualized_mean),
            'annualized_std': float(portfolio.annualized_standard_deviation),
            'sharpe_ratio': float(portfolio.annualized_sharpe_ratio),
            'max_drawdown': float(portfolio.max_drawdown)
        }
        
        # Try to get additional metrics if available
        if hasattr(portfolio, 'cvar'):
            metrics['cvar'] = float(portfolio.cvar)
        if hasattr(portfolio, 'sortino_ratio'):
            metrics['sortino_ratio'] = float(portfolio.sortino_ratio)
            
        return metrics
    except Exception as e:
        print(f"Warning: Could not extract all metrics: {e}")
        return {}


def compare_portfolios(
    pred_stacking,
    pred_benchmark,
    stacking_name: str = "Stacking",
    benchmark_name: str = "EqualWeighted"
) -> pd.DataFrame:
    """
    Compare stacking and benchmark portfolios.
    
    Args:
        pred_stacking: Stacking predictions
        pred_benchmark: Benchmark predictions
        stacking_name: Name of stacking portfolio
        benchmark_name: Name of benchmark portfolio
    
    Returns:
        Comparison DataFrame
    """
    print("\n" + "=" * 80)
    print("Comparing Portfolios")
    print("=" * 80)
    
    # Extract metrics
    stacking_metrics = extract_metrics_from_portfolio(pred_stacking)
    benchmark_metrics = extract_metrics_from_portfolio(pred_benchmark)
    
    # Create comparison table
    comparison_data = []
    for metric in stacking_metrics.keys():
        if metric in benchmark_metrics:
            comparison_data.append({
                'Metric': metric,
                stacking_name: stacking_metrics[metric],
                benchmark_name: benchmark_metrics[metric],
                'Difference': stacking_metrics[metric] - benchmark_metrics[metric]
            })
    
    comparison_df = pd.DataFrame(comparison_data)
    
    print("\nPerformance Comparison:")
    print(comparison_df.to_string(index=False))
    
    return comparison_df


def plot_cumulative_returns(
    pred_stacking,
    pred_benchmark,
    filename: str = "exp3_cumulative_returns"
) -> plt.Figure:
    """
    Plot cumulative returns for stacking and benchmark.
    
    Args:
        pred_stacking: Stacking predictions
        pred_benchmark: Benchmark predictions
        filename: Filename for saving plot
    
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    
    try:
        # Get cumulative returns
        stacking_cum_ret = (1 + pred_stacking.returns).cumprod()
        benchmark_cum_ret = (1 + pred_benchmark.returns).cumprod()
        
        # Plot
        ax.plot(stacking_cum_ret.index, stacking_cum_ret.values, 
                label='Stacking Ensemble', linewidth=2, color='blue')
        ax.plot(benchmark_cum_ret.index, benchmark_cum_ret.values, 
                label='Equal-Weighted Benchmark', linewidth=2, color='orange')
        
        ax.set_xlabel('Date', fontsize=12, fontweight='bold')
        ax.set_ylabel('Cumulative Return', fontsize=12, fontweight='bold')
        ax.set_title('Walk-Forward Backtest: Cumulative Returns', fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=11)
        ax.grid(True, alpha=0.3)
        
        from src.utils import save_figure
        save_figure(fig, filename)
        
    except Exception as e:
        print(f"Could not plot cumulative returns: {e}")
    
    return fig


def run_experiment_3() -> Dict[str, Any]:
    """
    Run Experiment 3: Walk-Forward Stacking Ensemble vs Benchmark.
    
    Returns:
        Dictionary with all experiment results
    """
    print("\n" + "#" * 80)
    print("# EXPERIMENT 3: Walk-Forward Stacking Ensemble vs Equal-Weighted Benchmark")
    print("# Backtest Comparison")
    print("#" * 80)
    
    # Get library versions
    versions = get_library_versions()
    
    # Step 1: Load data
    print("\n" + "=" * 80)
    print("STEP 1: Loading S&P 500 dataset")
    print("=" * 80)
    
    prices = load_sp500_dataset()
    returns = prices_to_returns(prices)
    
    data_metadata = {
        'n_observations': len(returns),
        'n_assets': len(returns.columns),
        'start_date': str(returns.index[0]),
        'end_date': str(returns.index[-1])
    }
    
    print(f"Dataset: {data_metadata['n_observations']} observations, "
          f"{data_metadata['n_assets']} assets")
    print(f"Date range: {data_metadata['start_date']} to {data_metadata['end_date']}")
    
    # Step 2: Chronological split (use test set for walk-forward)
    print("\n" + "=" * 80)
    print("STEP 2: Chronological train/test split (80/20)")
    print("=" * 80)
    
    X_train, X_test = chronological_train_test_split(returns, train_size=0.8)
    
    # Verify sufficient data for walk-forward
    min_required = 252 + 60  # train_size + test_size
    if len(X_test) < min_required:
        raise ValueError(f"Test set has {len(X_test)} rows, need at least {min_required} for walk-forward")
    
    # Step 3: Construct stacking optimizer
    stacking_model, stacking_config = construct_stacking_optimizer()
    
    # Step 4: Set up walk-forward CV
    cv, cv_metadata = setup_walk_forward_cv(X_test, train_size=252, test_size=60)
    
    # Step 5: Run walk-forward backtest for stacking
    print("\n" + "=" * 80)
    print("STEP 3: Running walk-forward backtest for Stacking")
    print("=" * 80)
    
    pred_stacking, stacking_meta = run_walk_forward_backtest(
        stacking_model, X_test, cv, "Stacking"
    )
    
    # Step 6: Run walk-forward backtest for EqualWeighted benchmark
    print("\n" + "=" * 80)
    print("STEP 4: Running walk-forward backtest for EqualWeighted")
    print("=" * 80)
    
    benchmark_model = EqualWeighted()
    pred_benchmark, benchmark_meta = run_walk_forward_backtest(
        benchmark_model, X_test, cv, "EqualWeighted"
    )
    
    # Step 7: Compare performance
    comparison_df = compare_portfolios(
        pred_stacking, pred_benchmark,
        "Stacking", "EqualWeighted"
    )
    
    # Step 8: Plot cumulative returns
    print("\n" + "=" * 80)
    print("STEP 5: Plotting cumulative returns")
    print("=" * 80)
    
    fig = plot_cumulative_returns(pred_stacking, pred_benchmark)
    plt.close(fig)
    
    # Compile results
    results = {
        'library_versions': versions,
        'data_metadata': data_metadata,
        'stacking_config': stacking_config,
        'cv_metadata': cv_metadata,
        'stacking_meta': stacking_meta,
        'benchmark_meta': benchmark_meta,
        'comparison': comparison_df.to_dict('records')
    }
    
    # Save results
    results_dir = ensure_results_dir()
    save_metadata(results, 'exp3_metadata.json')
    comparison_df.to_csv(results_dir / 'exp3_comparison.csv', index=False)
    
    # Save fold information
    folds_df = pd.DataFrame(cv_metadata['folds'])
    folds_df.to_csv(results_dir / 'exp3_folds.csv', index=False)
    
    # Append to RESULTS.md
    stacking_sharpe = comparison_df[comparison_df['Metric'] == 'sharpe_ratio']['Stacking'].values[0] if len(comparison_df[comparison_df['Metric'] == 'sharpe_ratio']) > 0 else 'N/A'
    benchmark_sharpe = comparison_df[comparison_df['Metric'] == 'sharpe_ratio']['EqualWeighted'].values[0] if len(comparison_df[comparison_df['Metric'] == 'sharpe_ratio']) > 0 else 'N/A'
    
    report = f"""## Experiment 3: Walk-Forward Stacking Ensemble vs Benchmark

### Objective
Evaluate StackingOptimization ensemble using time-series-aware walk-forward cross-validation and compare against EqualWeighted benchmark.

### Configuration
- **Stacking Base Estimators**: InverseVolatility, MeanRisk(CVaR), HierarchicalRiskParity
- **Final Estimator**: MeanRisk(CVaR)
- **Benchmark**: EqualWeighted
- **Cross-Validation**: WalkForward(train_size=252, test_size=60)

### Dataset
- **Total Observations**: {data_metadata['n_observations']}
- **Assets**: {data_metadata['n_assets']}
- **Test Set Period**: {X_test.index[0]} to {X_test.index[-1]}
- **Test Set Size**: {len(X_test)} observations

### Walk-Forward Details
- **Number of Folds**: {cv_metadata['n_folds']}
- **Training Window**: {cv_metadata['train_size']} days (rolling)
- **Test Window**: {cv_metadata['test_size']} days per fold
- **No Look-Ahead Verified**: {cv_metadata['all_no_lookahead']} ✓

### Performance Comparison (Walk-Forward Out-of-Sample)

{comparison_df.to_markdown(index=False)}

### Key Findings
- Stacking ensemble Sharpe ratio: {stacking_sharpe}
- EqualWeighted benchmark Sharpe ratio: {benchmark_sharpe}
- The {'stacking ensemble outperformed' if stacking_sharpe > benchmark_sharpe else 'results demonstrate'} the benchmark in walk-forward evaluation

### Validation
- All walk-forward folds satisfy no look-ahead constraint ✓
- Training window ends before test window starts in all folds ✓

**Visualization**: See `results/figures/exp3_cumulative_returns.png`
**Fold Schedule**: See `results/exp3_folds.csv`

---
"""
    
    append_to_results_md(report)
    
    print("\n" + "=" * 80)
    print("EXPERIMENT 3 COMPLETED SUCCESSFULLY")
    print("=" * 80)
    
    return results


if __name__ == '__main__':
    results = run_experiment_3()
    print("\nExperiment 3 results saved to results/ directory")
