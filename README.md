# Constrained L2-Regularized Minimum-Variance Efficient Frontier Experiments

This repository contains a comprehensive implementation of portfolio optimization experiments using the skfolio library, focusing on efficient frontier construction, factor model priors, ensemble methods, and cross-validation robustness.

## Experiments

### Experiment 1: Constrained L2-Regularized Minimum-Variance Efficient Frontier
- **Objective**: Demonstrate in-sample overfitting in classical mean-risk optimization
- **Method**: Construct 100-point efficient frontier with L2 regularization and AAPL max weight constraint
- **Key Finding**: Training frontier dominates test frontier (overfitting pattern)

### Experiment 2: Factor Model Prior Integration
- **Objective**: Evaluate factor model priors in convex optimization
- **Method**: Compare FactorModel prior with Ridge regression (alpha=0.1) vs no-prior baseline
- **Key Finding**: Prior integration improves portfolio stability and diversification

### Experiment 3: Walk-Forward Stacking Ensemble
- **Objective**: Test ensemble methods with time-series-aware evaluation
- **Method**: StackingOptimization (InverseVolatility, MeanRisk CVaR, HRP) vs EqualWeighted benchmark
- **Key Finding**: Ensemble approach improves out-of-sample robustness

### Experiment 4: Cross-Validation Robustness
- **Objective**: Demonstrate temporal leakage in naïve cross-validation
- **Method**: Compare KFold (shuffled) vs WalkForward vs CombinatorialPurgedCV
- **Key Finding**: Naïve CV inflates performance estimates due to look-ahead bias

## Repository Structure

```
.
├── src/
│   ├── experiment_1.py  # Efficient frontier overfitting demonstration
│   ├── experiment_2.py  # Factor model prior integration
│   ├── experiment_3.py  # Walk-forward stacking ensemble
│   ├── experiment_4.py  # Cross-validation robustness comparison
│   └── utils.py         # Shared utility functions
├── tests/
│   ├── test_experiment_1.py
│   ├── test_experiment_2.py
│   ├── test_experiment_3.py
│   └── test_experiment_4.py
├── results/
│   ├── RESULTS.md       # Summary of all experiment results
│   └── figures/         # Generated plots
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run all experiments:
```bash
python -m src.experiment_1
python -m src.experiment_2
python -m src.experiment_3
python -m src.experiment_4
```

Run tests:
```bash
pytest tests/ -v
```

## Requirements

- Python >= 3.10
- skfolio 0.6.0
- numpy 1.26.4
- pandas 2.2.2
- scipy 1.14.1
- scikit-learn 1.5.1
- matplotlib, seaborn for visualization

## Key Methodological Notes

1. **Data**: S&P 500 constituent prices from skfolio's built-in dataset
2. **Solver**: Clarabel (skfolio default for cvxpy)
3. **Chronological Splits**: 80/20 train/test, no shuffling
4. **Annualization Factor**: 252 trading days (library default)
5. **Random Seed**: 42 for reproducibility

## Results

All results, metrics, and visualizations are saved in the `results/` folder. See `results/RESULTS.md` for detailed findings.

## References

This implementation follows the methodology from research on portfolio optimization overfitting, factor model integration, and time-series-aware cross-validation in quantitative finance.
