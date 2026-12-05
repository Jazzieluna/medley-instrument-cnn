"""Linea base: MFCC (media y desviacion) + regresion logistica.

Uso:
    python train_baseline.py           # elige C con validacion
    python train_baseline.py --test    # ademas evalua en prueba (una sola vez, al final)
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROCESSED_DIR = Path("data/processed")
RESULTS_DIR = Path("results")
C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
SEED = 42


def load_split(split: str) -> tuple:
    X = np.load(PROCESSED_DIR / f"X_{split}_mfcc.npy")
    y = np.load(PROCESSED_DIR / f"y_{split}.npy")
    return X, y


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="evaluar en prueba")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "figures").mkdir(exist_ok=True)

    X_train, y_train = load_split("training")
    X_val, y_val = load_split("validation")

    best = None
    history = []
    for c in C_VALUES:
        # El escalador se ajusta solo con entrenamiento
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c, class_weight="balanced", max_iter=5000, random_state=SEED
            ),
        )
        model.fit(X_train, y_train)
        scores = metrics(y_val, model.predict(X_val))
        history.append({"C": c, **scores})
        print(f"C={c:<7} F1 macro val={scores['f1_macro']:.4f}  acc val={scores['accuracy']:.4f}")
        if best is None or scores["f1_macro"] > best["f1_macro"]:
            best = {"C": c, "model": model, **scores}

    print(f"\nMejor C={best['C']} (F1 macro val={best['f1_macro']:.4f})")
    pd.DataFrame(history).to_csv(RESULTS_DIR / "baseline_validation.csv", index=False)
    joblib.dump(best["model"], RESULTS_DIR / "baseline.joblib")

    results = {
        "C": best["C"],
        "validation": {k: best[k] for k in ("f1_macro", "accuracy")},
    }

    if args.test:
        X_test, y_test = load_split("test")
        y_pred = best["model"].predict(X_test)
        results["test"] = metrics(y_test, y_pred)

        classes = pd.read_csv(PROCESSED_DIR / "classes.csv").sort_values("instrument_id")
        ids = classes["instrument_id"].tolist()
        names = classes["instrument"].tolist()
        report = classification_report(
            y_test, y_pred, labels=ids, target_names=names, digits=4, zero_division=0
        )
        print("\nPrueba:\n" + report)
        (RESULTS_DIR / "baseline_test_report.txt").write_text(report)
        np.save(RESULTS_DIR / "baseline_test_pred.npy", y_pred)

        fig, ax = plt.subplots(figsize=(8, 7))
        ConfusionMatrixDisplay.from_predictions(
            y_test, y_pred, labels=ids, display_labels=names,
            normalize="true", values_format=".2f", cmap="Greys",
            xticks_rotation=45, ax=ax,
        )
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "figures" / "confusion_baseline.png", dpi=300)
        plt.close()

    (RESULTS_DIR / "baseline_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()