from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.surrogate_models import (
    NaturalCubicSpline,
    chebyshev_design_matrix,
    fit_linear_basis,
    fit_nonlinear,
    mse,
    nonlinear_model_a,
    nonlinear_model_b,
    polynomial_design_matrix,
    predict_linear_basis,
    sample_points,
    sine_design_matrix,
    true_function,
)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

SAMPLE_METHODS = ["equispaced", "random", "lhs"]
SAMPLE_SIZES = [5, 10, 15]


def evaluate_linear_family(
    family_name,
    basis_builder,
    complexities,
    x_train,
    y_train,
    x_test,
    y_test,
):
    rows = []
    predictions = {}

    for complexity in complexities:
        phi_train = basis_builder(x_train, complexity)
        phi_test = basis_builder(x_test, complexity)

        weights = fit_linear_basis(phi_train, y_train)
        y_pred = predict_linear_basis(phi_test, weights)

        rows.append((complexity, mse(y_test, y_pred)))
        predictions[complexity] = y_pred

    return rows, predictions


def save_family_plot(
    filename,
    title,
    x_train,
    y_train,
    x_test,
    y_test,
    predictions,
):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x_test, y_test, linewidth=2, label="True function")
    ax.scatter(x_train, y_train, s=35, label="Samples", zorder=5)

    for label, y_pred in predictions.items():
        ax.plot(x_test, y_pred, label=str(label))

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=180)
    plt.close(fig)


def run():
    x_test = np.linspace(0.0, 1.0, 2000)
    y_test = true_function(x_test)

    records = []

    for method in SAMPLE_METHODS:
        for n in SAMPLE_SIZES:
            x_train = sample_points(method, n=n, seed=42 + n)
            y_train = true_function(x_train)

            # Polynomial bases: degrees 2, 3, 4
            rows, preds = evaluate_linear_family(
                "Polynomial",
                polynomial_design_matrix,
                [2, 3, 4],
                x_train,
                y_train,
                x_test,
                y_test,
            )
            for complexity, err in rows:
                records.append({
                    "sampling": method,
                    "n_samples": n,
                    "model_family": "Polynomial regression",
                    "complexity": f"degree_{complexity}",
                    "mse": err,
                })

            # Chebyshev bases: degrees 2, 4, 5
            rows, _ = evaluate_linear_family(
                "Chebyshev",
                chebyshev_design_matrix,
                [2, 4, 5],
                x_train,
                y_train,
                x_test,
                y_test,
            )
            for complexity, err in rows:
                records.append({
                    "sampling": method,
                    "n_samples": n,
                    "model_family": "Chebyshev regression",
                    "complexity": f"degree_{complexity}",
                    "mse": err,
                })

            # Sine bases: 2, 3, 4 harmonics
            rows, _ = evaluate_linear_family(
                "Sine",
                sine_design_matrix,
                [2, 3, 4],
                x_train,
                y_train,
                x_test,
                y_test,
            )
            for complexity, err in rows:
                records.append({
                    "sampling": method,
                    "n_samples": n,
                    "model_family": "Sine-basis regression",
                    "complexity": f"{complexity}_harmonics",
                    "mse": err,
                })

            # Nonlinear model A
            try:
                p = fit_nonlinear(nonlinear_model_a, x_train, y_train)
                y_pred = nonlinear_model_a(x_test, *p)
                records.append({
                    "sampling": method,
                    "n_samples": n,
                    "model_family": "Nonlinear regression",
                    "complexity": "model_a",
                    "mse": mse(y_test, y_pred),
                })
            except RuntimeError:
                pass

            # Nonlinear model B
            try:
                p = fit_nonlinear(nonlinear_model_b, x_train, y_train)
                y_pred = nonlinear_model_b(x_test, *p)
                records.append({
                    "sampling": method,
                    "n_samples": n,
                    "model_family": "Nonlinear regression",
                    "complexity": "model_b",
                    "mse": mse(y_test, y_pred),
                })
            except RuntimeError:
                pass

            # Natural cubic spline
            if n >= 3:
                spline = NaturalCubicSpline().fit(x_train, y_train)
                y_pred = spline.predict(x_test)
                records.append({
                    "sampling": method,
                    "n_samples": n,
                    "model_family": "Natural cubic spline",
                    "complexity": "piecewise_cubic",
                    "mse": mse(y_test, y_pred),
                })

            # Save one representative comparison plot per sampling-size combination:
            # polynomial family
            save_family_plot(
                f"polynomial_{method}_{n}.png",
                f"Polynomial Surrogates | {method.title()} Sampling | n={n}",
                x_train,
                y_train,
                x_test,
                y_test,
                preds,
            )

    df = pd.DataFrame(records).sort_values("mse", ascending=True)
    df.to_csv(OUTPUT_DIR / "mse_summary.csv", index=False)

    print("\nTop 15 configurations by test-grid MSE:\n")
    print(df.head(15).to_string(index=False))

    best_by_family = (
        df.sort_values("mse")
        .groupby("model_family", as_index=False)
        .first()
        .sort_values("mse")
    )
    best_by_family.to_csv(OUTPUT_DIR / "best_by_family.csv", index=False)

    print("\nBest configuration from each model family:\n")
    print(best_by_family.to_string(index=False))


if __name__ == "__main__":
    run()
