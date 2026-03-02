"""Shared utility functions for portfolio optimization experiments."""

import os
import json
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set random seeds for reproducibility
np.random.seed(42)

# Configure plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10


def ensure_results_dir() -> Path:
    """
    Create results directory structure if it doesn't exist.
    
    Returns:
        Path: Path to results directory
    """
    results_dir = Path("/workspace/project/results")
    figures_dir = results_dir / "figures"
    
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    
    return results_dir


def save_metadata(metadata: Dict[str, Any], filename: str) -> None:
    """
    Save experiment metadata to JSON file.
    
    Args:
        metadata: Dictionary containing metadata
        filename: Name of the file to save (without path)
    """
    results_dir = ensure_results_dir()
    filepath = results_dir / filename
    
    with open(filepath, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    
    print(f"Metadata saved to {filepath}")


def save_figure(fig: plt.Figure, filename: str, dpi: int = 300) -> None:
    """
    Save matplotlib figure to results/figures directory.
    
    Args:
        fig: Matplotlib figure object
        filename: Name of the file (without extension)
        dpi: Resolution for saved figure
    """
    results_dir = ensure_results_dir()
    figures_dir = results_dir / "figures"
    
    # Save as PNG and PDF
    fig.savefig(figures_dir / f"{filename}.png", dpi=dpi, bbox_inches='tight')
    fig.savefig(figures_dir / f"{filename}.pdf", bbox_inches='tight')
    
    print(f"Figure saved to {figures_dir}/{filename}")


def chronological_train_test_split(
    X: pd.DataFrame, 
    train_size: float = 0.8
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Perform chronological train/test split on time series data.
    
    Args:
        X: Time series data (index must be datetime)
        train_size: Proportion of data for training (default 0.8)
    
    Returns:
        Tuple of (X_train, X_test)
    """
    assert 0 < train_size < 1, "train_size must be between 0 and 1"
    
    split_idx = int(len(X) * train_size)
    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    
    print(f"Train set: {len(X_train)} rows, dates {X_train.index[0]} to {X_train.index[-1]}")
    print(f"Test set: {len(X_test)} rows, dates {X_test.index[0]} to {X_test.index[-1]}")
    
    return X_train, X_test


def compute_weight_concentration(weights: np.ndarray) -> Dict[str, float]:
    """
    Compute weight concentration metrics (Herfindahl index and effective number of assets).
    
    Args:
        weights: Portfolio weights array
    
    Returns:
        Dictionary with 'herfindahl' and 'effective_n_assets'
    """
    herfindahl = np.sum(weights ** 2)
    effective_n = 1.0 / herfindahl if herfindahl > 0 else 0.0
    
    return {
        'herfindahl': float(herfindahl),
        'effective_n_assets': float(effective_n)
    }


def validate_portfolio_weights(
    weights: np.ndarray, 
    asset_names: list = None,
    tolerance: float = 1e-6
) -> Dict[str, Any]:
    """
    Validate portfolio weights constraints.
    
    Args:
        weights: Portfolio weights array
        asset_names: List of asset names (optional)
        tolerance: Numerical tolerance for constraints
    
    Returns:
        Dictionary with validation results
    """
    results = {
        'weights_sum': float(np.sum(weights)),
        'weights_sum_valid': abs(np.sum(weights) - 1.0) < tolerance,
        'all_non_negative': bool(np.all(weights >= -tolerance)),
        'min_weight': float(np.min(weights)),
        'max_weight': float(np.max(weights))
    }
    
    if asset_names is not None and 'AAPL' in asset_names:
        aapl_idx = asset_names.index('AAPL')
        results['aapl_weight'] = float(weights[aapl_idx])
        results['aapl_constraint_valid'] = weights[aapl_idx] <= 0.2 + tolerance
    
    return results


def get_library_versions() -> Dict[str, str]:
    """
    Get versions of key libraries used in experiments.
    
    Returns:
        Dictionary mapping library names to versions
    """
    import skfolio
    import sklearn
    import scipy
    import cvxpy
    
    versions = {
        'python': f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}.{__import__('sys').version_info.micro}",
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'skfolio': skfolio.__version__,
        'scikit-learn': sklearn.__version__,
        'scipy': scipy.__version__,
        'cvxpy': cvxpy.__version__,
        'matplotlib': plt.matplotlib.__version__,
        'seaborn': sns.__version__
    }
    
    return versions


def append_to_results_md(content: str) -> None:
    """
    Append content to results/RESULTS.md file.
    
    Args:
        content: Markdown content to append
    """
    results_dir = ensure_results_dir()
    results_file = results_dir / "RESULTS.md"
    
    with open(results_file, 'a') as f:
        f.write(content)
        f.write("\n\n")


def initialize_results_md() -> None:
    """Initialize RESULTS.md file with header."""
    results_dir = ensure_results_dir()
    results_file = results_dir / "RESULTS.md"
    
    header = """# Portfolio Optimization Experiments - Results Summary

**Generated**: {}
**Environment**: Python {} with skfolio {}

---

""".format(
        pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        f"{__import__('sys').version_info.major}.{__import__('sys').version_info.minor}",
        __import__('skfolio').__version__
    )
    
    with open(results_file, 'w') as f:
        f.write(header)


def plot_efficient_frontier(
    train_std: np.ndarray,
    train_mean: np.ndarray,
    test_std: np.ndarray,
    test_mean: np.ndarray,
    title: str = "Efficient Frontier: Train vs Test",
    filename: str = "efficient_frontier"
) -> plt.Figure:
    """
    Plot efficient frontier comparing train and test performance.
    
    Args:
        train_std: Annualized standard deviation on train set
        train_mean: Annualized mean return on train set
        test_std: Annualized standard deviation on test set
        test_mean: Annualized mean return on test set
        title: Plot title
        filename: Filename for saving plot
    
    Returns:
        Matplotlib figure object
    """
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot train frontier
    ax.scatter(train_std, train_mean, alpha=0.6, s=50, c='blue', label='Train Frontier', marker='o')
    ax.plot(train_std, train_mean, alpha=0.4, c='blue', linewidth=2)
    
    # Plot test frontier
    ax.scatter(test_std, test_mean, alpha=0.6, s=50, c='orange', label='Test Frontier', marker='s')
    ax.plot(test_std, test_mean, alpha=0.4, c='orange', linewidth=2)
    
    ax.set_xlabel('Annualized Standard Deviation', fontsize=12, fontweight='bold')
    ax.set_ylabel('Annualized Mean Return', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11)
    ax.grid(True, alpha=0.3)
    
    save_figure(fig, filename)
    
    return fig


def format_metrics_table(metrics_dict: Dict[str, Any]) -> str:
    """
    Format metrics dictionary as markdown table.
    
    Args:
        metrics_dict: Dictionary of metrics
    
    Returns:
        Markdown formatted table string
    """
    lines = ["| Metric | Value |", "|--------|-------|"]
    
    for key, value in metrics_dict.items():
        if isinstance(value, float):
            value_str = f"{value:.6f}"
        else:
            value_str = str(value)
        lines.append(f"| {key} | {value_str} |")
    
    return "\n".join(lines)
