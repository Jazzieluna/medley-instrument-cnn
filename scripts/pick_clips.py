"""Separa clips de prueba para escucharlos: confusiones vs aciertos.

Uso (desde la raiz del repositorio):
    python scripts/pick_clips.py
    python scripts/pick_clips.py --n 10 --seed 1

Crea la carpeta listening/ con subcarpetas como:
    flute__mal_como_clarinet/   clips de flauta que el modelo clasifico como clarinete
    flute__bien/                clips de flauta clasificados correctamente
    clarinet__bien/             clips de clarinete clasificados correctamente
y un listening/lista.csv con el nombre de cada archivo copiado.
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

PAIRS = [
    ("flute", "clarinet"),
    ("flute", "violin"),
    ("tenor saxophone", "distorted electric guitar"),
    ("trumpet", "clarinet"),
]


def slug(name: str) -> str:
    return name.replace(" ", "_")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--meta", default="data/processed/meta_test.csv")
    ap.add_argument("--errors", default="results/cnn_test_errors.csv")
    ap.add_argument("--out", default="listening")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    wavs = {p.name: p for p in raw.rglob("*.wav") if not p.name.startswith("._")}

    meta = pd.read_csv(args.meta)
    meta["archivo_wav"] = [
        f"Medley-solos-DB_{s}-{i}_{u}.wav"
        for s, i, u in zip(meta["subset"], meta["instrument_id"], meta["uuid4"])
    ]
    errs = pd.read_csv(args.errors)
    meta["correcto"] = ~meta["archivo_wav"].isin(set(errs["archivo_wav"]))

    log, copied = [], {}

    def copy_group(folder: str, files: list, etiqueta: str) -> None:
        dest = out / folder
        dest.mkdir(parents=True, exist_ok=True)
        for k, name in enumerate(files, 1):
            if name not in wavs:
                print(f"  No se encontro {name} en {raw}")
                continue
            shutil.copy(wavs[name], dest / f"{k:02d}_{name}")
            log.append({"carpeta": folder, "etiqueta": etiqueta, "archivo_wav": name})

    for real, pred in PAIRS:
        bad = errs[(errs["real"] == real) & (errs["predicho"] == pred)]
        copy_group(
            f"{slug(real)}__mal_como_{slug(pred)}",
            bad.sample(min(args.n, len(bad)), random_state=args.seed)["archivo_wav"].tolist(),
            f"{real} clasificado como {pred}",
        )
        for cls in (real, pred):
            folder = f"{slug(cls)}__bien"
            if folder in copied:
                continue
            ok = meta[(meta["instrument"] == cls) & meta["correcto"]]
            files = ok.sample(min(args.n, len(ok)), random_state=args.seed)["archivo_wav"].tolist()
            copy_group(folder, files, f"{cls} clasificado correctamente")
            copied[folder] = True

    pd.DataFrame(log).to_csv(out / "lista.csv", index=False)
    print(f"Listo. Clips copiados en {out}/ (lista en {out / 'lista.csv'})")


if __name__ == "__main__":
    main()