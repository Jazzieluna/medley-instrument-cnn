"""Regenera la tabla principal de resultados a partir de results/.

Uso (desde la raiz del repositorio):
    python scripts/make_results_table.py

Lee:
    results/baseline_results.json   (linea base: validacion y prueba)
    results/val_runs.csv            (CNN: mejor epoca por corrida, validacion)
    results/test_runs.csv           (CNN: prueba, una fila por variante y semilla)
Escribe:
    results/results_table.md
    results/results_table.tex
"""
import argparse
import json
from pathlib import Path

import pandas as pd

NOMBRES = {"sin_aug": "CNN sin aumento", "specaugment": "CNN + SpecAugment"}


def fmt(mean, std=None):
    return f"{mean:.3f}" if std is None else f"{mean:.3f} ± {std:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    res = Path(args.results)

    base = json.loads((res / "baseline_results.json").read_text())
    if "test" not in base:
        raise SystemExit("baseline_results.json no tiene 'test': corre src/train_baseline.py --test")
    val = pd.read_csv(res / "val_runs.csv").groupby("variante")[["val_f1_macro", "val_acc"]].agg(["mean", "std"])
    test = pd.read_csv(res / "test_runs.csv").groupby("variante")[["test_f1_macro", "test_acc"]].agg(["mean", "std"])

    elegida = val[("val_f1_macro", "mean")].idxmax()      # eleccion por validacion
    filas = [(
        "Línea base (MFCC + reg. logística)",
        fmt(base["validation"]["f1_macro"]), fmt(base["validation"]["accuracy"]),
        fmt(base["test"]["f1_macro"]), fmt(base["test"]["accuracy"]),
    )]
    for v in val.index:
        nombre = NOMBRES.get(v, v) + (" *" if v == elegida else "")
        filas.append((
            nombre,
            fmt(val.loc[v, ("val_f1_macro", "mean")], val.loc[v, ("val_f1_macro", "std")]),
            fmt(val.loc[v, ("val_acc", "mean")], val.loc[v, ("val_acc", "std")]),
            fmt(test.loc[v, ("test_f1_macro", "mean")], test.loc[v, ("test_f1_macro", "std")]),
            fmt(test.loc[v, ("test_acc", "mean")], test.loc[v, ("test_acc", "std")]),
        ))

    dif = (test.loc[elegida, ("test_f1_macro", "mean")] - base["test"]["f1_macro"]) * 100
    nota = (f"* Variante elegida con validación. Diferencia de F1 macro en prueba contra la línea base: "
            f"{dif:+.1f} puntos. CNN: media ± desviación estándar de las semillas.")

    enc = ("Modelo", "F1 macro val.", "Exactitud val.", "F1 macro prueba", "Exactitud prueba")
    md = ["| " + " | ".join(enc) + " |", "| " + " | ".join(["---"] * len(enc)) + " |"]
    md += ["| " + " | ".join(f) + " |" for f in filas]
    md_text = "\n".join(md) + "\n\n" + nota + "\n"
    (res / "results_table.md").write_text(md_text, encoding="utf-8")

    tex_enc = ("Modelo", "F1 macro val.", "Exactitud val.", "F1 macro prueba", "Exactitud prueba")
    tex_rows = []
    for f in filas:
        celdas = [f[0].replace("í", "{\\'\\i}").replace("ó", "\\'o").replace("*", "$^*$")]
        celdas += [c.replace("±", "$\\pm$") for c in f[1:]]
        tex_rows.append(" & ".join(celdas) + " \\\\")
    tex = ("\\begin{tabular}{lcccc}\n\\hline\n" + " & ".join(tex_enc) + " \\\\\n\\hline\n"
           + "\n".join(tex_rows) + "\n\\hline\n\\end{tabular}\n")
    (res / "results_table.tex").write_text(tex, encoding="utf-8")

    print(md_text)
    print(f"Escrito: {res / 'results_table.md'} y {res / 'results_table.tex'}")


if __name__ == "__main__":
    main()