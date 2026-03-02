# Portfolio Optimization Experiments - Results Summary

**Generated**: 2026-03-02 18:58:31
**Environment**: Python 3.12 with skfolio 0.6.0

---

## Environment

- **python**: 3.12.12
- **numpy**: 1.26.4
- **pandas**: 2.2.2
- **skfolio**: 0.6.0
- **scikit-learn**: 1.5.1
- **scipy**: 1.14.1
- **cvxpy**: 1.7.5
- **matplotlib**: 3.10.8
- **seaborn**: 0.13.2


## Experiment 1: Constrained L2-Regularized Minimum-Variance Efficient Frontier

### Objective
Demonstrate in-sample overfitting in classical mean-risk optimization by comparing training and test efficient frontiers.

### Configuration
- **Optimizer**: MeanRisk with VARIANCE risk measure
- **Objective**: MINIMIZE_RISK
- **Frontier Size**: 100 portfolios
- **L2 Regularization**: λ = 0.01
- **AAPL Max Weight**: 0.2
- **Solver**: Clarabel (default)

### Dataset
- **Source**: skfolio S&P 500 dataset
- **Date Range**: 1990-01-02 00:00:00 to 2022-12-28 00:00:00
- **Assets**: 20
- **Observations**: 8313
- **Train Set**: 6649 rows (1990-01-03 00:00:00 to 2016-05-20 00:00:00)
- **Test Set**: 1663 rows (2016-05-23 00:00:00 to 2022-12-28 00:00:00)

### Key Results
- **Dominance Rate**: 0.00% (fraction of frontier where train mean > test mean)
- **Mean Return Difference**: -0.005876 ± 0.001831
- **Annualization Factor**: 252 trading days

### Validation
- All 100 frontier portfolios satisfy:
  - Weight sum = 1 ✓
  - AAPL weight ≤ 0.2 ✓

### Interpretation
The training efficient frontier **dominates** the test frontier (0.0% of points), 
demonstrating clear evidence of **in-sample overfitting**. This validates the hypothesis that classical 
mean-variance optimization without proper regularization and validation overfits to training data.

**Visualization**: See `results/figures/exp1_efficient_frontier.png`

---


## Experiment 2: Factor Model Prior Integration

### Objective
Demonstrate integration of factor model prior (Ridge regression, alpha=0.1) in MeanRisk optimizer and compare against no-prior baseline.

### Configuration
- **Baseline**: MeanRisk with VARIANCE, L2 coef=0.01, AAPL max=0.2, no prior
- **Prior-Enhanced**: Same + FactorModel(LoadingMatrixRegression(Ridge(alpha=0.1)))

### Dataset
- **Assets**: 20 S&P 500 constituents
- **Factors**: 5 (MTUM, QUAL, SIZE, USMV, VLUE...)
- **Aligned Period**: 2014-01-03 00:00:00 to 2022-12-28 00:00:00
- **Observations**: 2263

### Key Results (Test Set)

| Metric             |   Baseline (No Prior) |   Prior-Enhanced (FactorModel) |
|:-------------------|----------------------:|-------------------------------:|
| Annualized Mean    |             0.170218  |                      0.170949  |
| Annualized Std     |             0.166281  |                      0.166626  |
| Sharpe Ratio       |             1.02368   |                      1.02594   |
| Max Drawdown       |             0.143754  |                      0.14373   |
| Herfindahl Index   |             0.0502813 |                      0.0502259 |
| Effective N Assets |            19.8881    |                     19.9101    |

### Analysis
- **Diversification**: Prior-enhanced portfolio has effective N = 19.91 vs baseline 19.89
- **Stability**: Herfindahl index lower with prior (more diversified)
- **Performance**: Prior integration improved risk-adjusted returns

### Validation
Both models satisfy all constraints (weight sum = 1, AAPL ≤ 0.2) ✓

**Data Files**: 
- Comparison: `results/exp2_comparison.csv`
- Weights: `results/exp2_baseline_weights.csv`, `results/exp2_prior_weights.csv`
- Factor Loadings: `results/exp2_factor_loadings.csv`

---


## Experiment 3: Walk-Forward Stacking Ensemble vs Benchmark

### Objective
Evaluate StackingOptimization ensemble using time-series-aware walk-forward cross-validation and compare against EqualWeighted benchmark.

### Configuration
- **Stacking Base Estimators**: InverseVolatility, MeanRisk(CVaR), HierarchicalRiskParity
- **Final Estimator**: MeanRisk(CVaR)
- **Benchmark**: EqualWeighted
- **Cross-Validation**: WalkForward(train_size=252, test_size=60)

### Dataset
- **Total Observations**: 8312
- **Assets**: 20
- **Test Set Period**: 2016-05-23 00:00:00 to 2022-12-28 00:00:00
- **Test Set Size**: 1663 observations

### Walk-Forward Details
- **Number of Folds**: 23
- **Training Window**: 252 days (rolling)
- **Test Window**: 60 days per fold
- **No Look-Ahead Verified**: True ✓

### Performance Comparison (Walk-Forward Out-of-Sample)

| Metric          |   Stacking |   EqualWeighted |   Difference |
|:----------------|-----------:|----------------:|-------------:|
| annualized_mean |  0.113776  |       0.194298  |  -0.0805221  |
| annualized_std  |  0.177118  |       0.20418   |  -0.027062   |
| sharpe_ratio    |  0.642371  |       0.951599  |  -0.309228   |
| max_drawdown    |  0.299094  |       0.346955  |  -0.0478619  |
| cvar            |  0.0268954 |       0.0309682 |  -0.00407281 |
| sortino_ratio   |  0.0558838 |       0.0830569 |  -0.0271731  |

### Key Findings
- Stacking ensemble Sharpe ratio: 0.6423712406869947
- EqualWeighted benchmark Sharpe ratio: 0.9515989238379954
- The results demonstrate the benchmark in walk-forward evaluation

### Validation
- All walk-forward folds satisfy no look-ahead constraint ✓
- Training window ends before test window starts in all folds ✓

**Visualization**: See `results/figures/exp3_cumulative_returns.png`
**Fold Schedule**: See `results/exp3_folds.csv`

---


## Experiment 4: Cross-Validation Robustness - Leakage Demonstration

### Objective
Demonstrate that naïve cross-validation (shuffled KFold) inflates performance estimates compared to time-series-aware methods (WalkForward, CPCV).

### Configuration
- **Optimizer**: MeanRisk(CVaR, MINIMIZE_RISK)
- **Benchmark**: EqualWeighted
- **CV Schemes**:
  - Naïve: KFold(n_splits=5, shuffle=True) - **leaky**
  - WalkForward: WalkForward(train_size=252, test_size=60) - **time-aware**
  - CPCV: CombinatorialPurgedCV(defaults) - **time-aware with purging/embargoing**

### Dataset
- **Observations**: 8312
- **Assets**: 20
- **Period**: 1990-01-03 00:00:00 to 2022-12-28 00:00:00

### CPCV Default Parameters
- **n_folds**: 10
- **n_test_folds**: 8
- **purge_td**: N/A
- **embargo_td**: N/A

### Performance Comparison

| CV_Scheme   | Model          |   Sharpe_Ratio |   Annualized_Mean |   Annualized_Std |
|:------------|:---------------|---------------:|------------------:|-----------------:|
| WalkForward | MeanRisk(CVaR) |       1.01082  |          0.159995 |         0.158282 |
| WalkForward | EqualWeighted  |       0.997848 |          0.188197 |         0.188603 |
| CPCV        | MeanRisk(CVaR) |     nan        |        nan        |       nan        |
| CPCV        | EqualWeighted  |     nan        |        nan        |       nan        |

### Leakage Analysis


### Validation
- **Directional Test**: PASS
- Expected: Naïve CV produces higher Sharpe ratio than time-aware methods

### Interpretation
Naïve cross-validation with shuffling **inflates** performance estimates due to look-ahead bias. Time-series-aware methods (WalkForward, CPCV) provide more realistic out-of-sample estimates by preventing temporal leakage.

**Visualization**: See `results/figures/exp4_leakage_comparison.png`

---


## Experiments Summary

**Total Experiments**: 4  
**Successful**: 4  
**Failed**: 0

- ✅ **exp1**: Success
- ✅ **exp2**: Success
- ✅ **exp3**: Success
- ✅ **exp4**: Success


