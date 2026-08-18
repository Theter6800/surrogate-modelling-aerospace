# Surrogate Modelling of a Nonlinear Response Function

A Python implementation of surrogate-modelling methods studied as part of aerospace coursework at IIST.

## Problem

Approximate the nonlinear function

\[
y(x) = (6x-2)^2 \sin(12x-4), \qquad x \in [0,1]
\]

using different sampling strategies and surrogate models, then compare their performance using mean-squared error (MSE).

## Methods Implemented

### Sampling
- Equi-spaced sampling
- Uniform random sampling
- Latin Hypercube Sampling (LHS)

Each method is evaluated with:
- 5 samples
- 10 samples
- 15 samples

### Surrogate Models
- Linear regression with polynomial bases
- Linear regression with Chebyshev bases
- Linear regression with sine bases
- Nonlinear regression using two candidate functional forms
- Natural cubic-spline interpolation

> Note: the assignment material contains inconsistent numbering for the two nonlinear model forms, so this repository names them `nonlinear_model_a` and `nonlinear_model_b` instead of assigning Model 1 / Model 2 labels.

## Repository Structure

```text
IIST_Surrogate_Modelling/
├── main.py
├── requirements.txt
├── README.md
├── src/
│   └── surrogate_models.py
└── outputs/
```

`outputs/` is populated when the script is run.

## Run

```bash
pip install -r requirements.txt
python main.py
```

The script generates:
- `outputs/mse_summary.csv`
- comparison plots for each surrogate family
- a printed ranking of the best-performing configurations

## Key Concepts Demonstrated

- Design of Experiments
- Latin Hypercube Sampling
- Basis-function regression
- Moore-Penrose pseudoinverse / least squares
- Nonlinear curve fitting
- Natural cubic splines
- Model-error comparison using MSE
- Reproducible numerical experiments

## Tools

Python, NumPy, SciPy, Matplotlib, pandas

## Academic Context

Personal implementation based on an IIST aerospace coursework problem in multidisciplinary design optimization / surrogate modelling.
