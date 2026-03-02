"""
Tests for Experiment 1: Efficient Frontier Overfitting Demonstration
"""

import pytest
import numpy as np
import pandas as pd
from skfolio.datasets import load_sp500_dataset
from skfolio.preprocessing import prices_to_returns
from skfolio.optimization import MeanRisk, ObjectiveFunction
from skfolio import RiskMeasure


def test_sp500_dataset_loads():
    """Test that S&P 500 dataset loads successfully."""
    prices = load_sp500_dataset()
    assert isinstance(prices, pd.DataFrame)
    assert len(prices) > 0
    assert len(prices.columns) > 0


def test_aapl_in_dataset():
    """Test that AAPL is present in the dataset."""
    prices = load_sp500_dataset()
    assert 'AAPL' in prices.columns, "AAPL must be present in S&P 500 dataset"


def test_prices_to_returns_conversion():
    """Test that prices convert to returns correctly."""
    prices = load_sp500_dataset()
    returns = prices_to_returns(prices)
    
    # Returns should have one less row than prices (first row dropped)
    assert len(returns) == len(prices) - 1
    
    # Returns should be numeric
    assert returns.dtypes.apply(lambda x: np.issubdtype(x, np.number)).all()
    
    # Returns should not have excessive NaN values
    nan_ratio = returns.isnull().sum().sum() / (returns.shape[0] * returns.shape[1])
    assert nan_ratio < 0.1, "Too many NaN values in returns"


def test_efficient_frontier_size():
    """Test that optimizer generates exactly 100 frontier portfolios."""
    prices = load_sp500_dataset()
    returns = prices_to_returns(prices)
    
    # Use small subset for faster testing
    returns_subset = returns.iloc[:500, :20]
    
    asset_names = list(returns_subset.columns)
    
    # Set max_weights for AAPL if present, otherwise first asset
    if 'AAPL' in asset_names:
        max_weights = {"AAPL": 0.2}
    else:
        max_weights = {asset_names[0]: 0.2}
    
    model = MeanRisk(
        risk_measure=RiskMeasure.VARIANCE,
        objective_function=ObjectiveFunction.MINIMIZE_RISK,
        efficient_frontier_size=100,
        l2_coef=0.01,
        max_weights=max_weights
    )
    
    model.fit(returns_subset)
    
    population = model.predict(returns_subset)
    assert len(population) == 100, "Should generate exactly 100 frontier portfolios"


def test_portfolio_weights_sum_to_one():
    """Test that all frontier portfolios have weights summing to 1."""
    prices = load_sp500_dataset()
    returns = prices_to_returns(prices)
    
    # Small subset for testing
    returns_subset = returns.iloc[:300, :15]
    
    asset_names = list(returns_subset.columns)
    
    # No specific max weights constraint for this test
    model = MeanRisk(
        risk_measure=RiskMeasure.VARIANCE,
        objective_function=ObjectiveFunction.MINIMIZE_RISK,
        efficient_frontier_size=20,  # Fewer for faster test
        l2_coef=0.01
    )
    
    model.fit(returns_subset)
    
    for i, ptf in enumerate(model.predict(returns_subset)):
        weights_sum = np.sum(ptf.weights)
        assert abs(weights_sum - 1.0) < 1e-4, f"Portfolio {i} weights sum to {weights_sum}, expected 1.0"


def test_aapl_weight_constraint():
    """Test that AAPL weight constraint is respected."""
    prices = load_sp500_dataset()
    returns = prices_to_returns(prices)
    
    if 'AAPL' not in returns.columns:
        pytest.skip("AAPL not in dataset")
    
    # Subset containing AAPL
    asset_names = list(returns.columns)
    aapl_idx = asset_names.index('AAPL')
    
    # Take subset of assets including AAPL
    subset_assets = ['AAPL'] + [a for a in asset_names if a != 'AAPL'][:14]
    returns_subset = returns[subset_assets].iloc[:300]
    
    max_weights = {"AAPL": 0.2}
    
    model = MeanRisk(
        risk_measure=RiskMeasure.VARIANCE,
        objective_function=ObjectiveFunction.MINIMIZE_RISK,
        efficient_frontier_size=20,
        l2_coef=0.01,
        max_weights=max_weights
    )
    
    model.fit(returns_subset)
    
    for i, ptf in enumerate(model.predict(returns_subset)):
        aapl_weight = ptf.weights[0]
        assert aapl_weight <= 0.2 + 1e-4, f"Portfolio {i} AAPL weight {aapl_weight} exceeds 0.2"


def test_train_test_split_chronological():
    """Test that train/test split is chronological."""
    prices = load_sp500_dataset()
    returns = prices_to_returns(prices)
    
    split_idx = int(len(returns) * 0.8)
    X_train = returns.iloc[:split_idx]
    X_test = returns.iloc[split_idx:]
    
    # Verify no overlap
    assert X_train.index[-1] < X_test.index[0], "Train and test sets should not overlap"
    
    # Verify train comes before test
    assert X_train.index[0] < X_test.index[0]
    
    # Verify sizes
    assert len(X_train) + len(X_test) == len(returns)


def test_frontier_dominance_pattern():
    """Test that training frontier tends to dominate test frontier (overfitting pattern)."""
    prices = load_sp500_dataset()
    returns = prices_to_returns(prices)
    
    # Small subset for faster test
    returns_subset = returns.iloc[:800, :15]
    
    split_idx = int(len(returns_subset) * 0.8)
    X_train = returns_subset.iloc[:split_idx]
    X_test = returns_subset.iloc[split_idx:]
    
    asset_names = list(returns_subset.columns)
    
    model = MeanRisk(
        risk_measure=RiskMeasure.VARIANCE,
        objective_function=ObjectiveFunction.MINIMIZE_RISK,
        efficient_frontier_size=30,
        l2_coef=0.01
    )
    
    model.fit(X_train)
    
    ptf_train = model.predict(X_train)
    ptf_test = model.predict(X_test)
    
    # Extract mean returns
    train_means = [p.annualized_mean for p in ptf_train]
    test_means = [p.annualized_mean for p in ptf_test]
    
    # Compute how many portfolios have higher train mean than test mean
    dominance_count = sum(1 for tr, te in zip(train_means, test_means) if tr > te)
    dominance_rate = dominance_count / len(train_means)
    
    # Expect at least some overfitting (dominance rate > 0.3)
    assert dominance_rate > 0.3, f"Expected overfitting pattern, got dominance rate {dominance_rate}"


def test_l2_regularization_parameter():
    """Test that L2 regularization coefficient is set correctly."""
    
    model = MeanRisk(
        risk_measure=RiskMeasure.VARIANCE,
        objective_function=ObjectiveFunction.MINIMIZE_RISK,
        efficient_frontier_size=10,
        l2_coef=0.01
    )
    
    assert model.l2_coef == 0.01, "L2 coefficient should be 0.01"


def test_portfolio_metrics_valid_ranges():
    """Test that portfolio metrics are in valid ranges."""
    prices = load_sp500_dataset()
    returns = prices_to_returns(prices)
    
    returns_subset = returns.iloc[:400, :10]
    
    asset_names = list(returns_subset.columns)
    
    model = MeanRisk(
        risk_measure=RiskMeasure.VARIANCE,
        objective_function=ObjectiveFunction.MINIMIZE_RISK,
        efficient_frontier_size=20,
        l2_coef=0.01
    )
    
    model.fit(returns_subset)
    ptf = model.predict(returns_subset)
    
    for i, p in enumerate(ptf):
        # Annualized std should be positive
        assert p.annualized_standard_deviation > 0, f"Portfolio {i} has non-positive std"
        
        # Annualized std should be reasonable (< 200% for diversified portfolio)
        assert p.annualized_standard_deviation < 2.0, f"Portfolio {i} has excessive std: {p.annualized_standard_deviation}"
        
        # Max drawdown should be between -1 and 0 (or possibly 0 to 1 depending on convention)
        assert abs(p.max_drawdown) <= 1.0, f"Portfolio {i} has invalid max drawdown"
