# M³: minimal direct-product simulation

This package contains the M³ matrix-product estimator and the synthetic direct-product experiment for **Beyond Imputation: Rethinking Matrix Multiplication under Missing Data**.

## Experiment

- Matrix sizes: `A: 16 x 256`, `B: 256 x 16`
- Distributions: Gaussian, Student-t5, shifted mixture, skewed, Laplace
- Missingness: MCAR at 20%, 30%, 50%, 70%
- Seeds: 0-9
- M³ shrinkage parameter: `lambda_tau = 10`
- Metric: relative Frobenius product error

## Run

```bash
python simulate_direct.py
```

The script writes `results/raw.csv` and `results/summary.csv`.

## Requirement

- Python 3.10+
- NumPy 1.24+
