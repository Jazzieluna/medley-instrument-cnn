import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
FIGURES_DIR = Path("results/figures")
METADATA_PATH = RAW_DIR / "Medley-solos-DB_metadata.csv"

SR = 22050
DURATION_SAMPLES = int(round(SR * 2.972))
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128
N_MFCC = 20


def build_wav_index(raw_dir: Path) -> dict:
    index = {}
    for p in raw_dir.rglob("*.wav"):
        if not p.name.startswith("._"):
            index[p.name] = p
    return index


def resolve_wav_path(row: pd.Series, wav_index: dict) -> Path:
    expected_name = f"Medley-solos-DB_{row['subset']}-{row['instrument_id']}_{row['uuid4']}.wav"
    if expected_name in wav_index:
        return wav_index[expected_name]
    raise FileNotFoundError(f"No se encontro el audio: {expected_name}")


def process_single_clip(args: tuple) -> tuple:
    idx, wav_path_str = args
    y, _ = librosa.load(wav_path_str, sr=SR, mono=True)

    if len(y) < DURATION_SAMPLES:
        y = np.pad(y, (0, DURATION_SAMPLES - len(y)))
    else:
        y = y[:DURATION_SAMPLES]

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=SR,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )
    mfcc_feat = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]).astype(np.float32)

    return idx, log_mel, mfcc_feat


def check_leakage(df: pd.DataFrame) -> None:
    id_col = None
    for candidate in ("song_id", "track_id"):
        if candidate in df.columns:
            id_col = candidate
            break

    if id_col is None:
        print("Advertencia: no se encontro columna song_id ni track_id en el CSV.")
        print("Columnas disponibles:", list(df.columns))
        return

    subsets = df["subset"].unique()
    sets_by_subset = {s: set(df.loc[df["subset"] == s, id_col].dropna()) for s in subsets}

    print(f"\nVerificacion de fuga de datos usando '{id_col}':")
    leak_found = False
    subset_list = list(subsets)
    for i in range(len(subset_list)):
        for j in range(i + 1, len(subset_list)):
            s1, s2 = subset_list[i], subset_list[j]
            overlap = sets_by_subset[s1].intersection(sets_by_subset[s2])
            print(f"  Interseccion {s1} vs {s2}: {len(overlap)} ids repetidos")
            if overlap:
                leak_found = True

    if not leak_found:
        print("  OK: No hay fuga de canciones entre particiones.")


def plot_class_distribution(df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    counts = df.groupby(["instrument", "subset"]).size().unstack(fill_value=0)
    cols = [c for c in ("training", "validation", "test") if c in counts.columns]
    counts = counts[cols]

    print("\nDistribucion de clips por clase y particion:")
    print(counts)
    print(f"Total de clips en metadatos: {len(df)}")

    ax = counts.plot(kind="bar", figsize=(10, 5), colormap="Greys", edgecolor="black")
    ax.set_title("Distribucion de clips por instrumento y particion (Medley-solos-DB)")
    ax.set_xlabel("Instrumento")
    ax.set_ylabel("Numero de clips")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    out_path = FIGURES_DIR / "class_distribution.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Grafica guardada en: {out_path}")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(METADATA_PATH)

    check_leakage(df)
    plot_class_distribution(df)

    print("\nIndexando archivos .wav...")
    wav_index = build_wav_index(RAW_DIR)
    print(f"Archivos .wav validos indexados: {len(wav_index)}")

    tasks = []
    for idx, row in df.iterrows():
        wav_path = resolve_wav_path(row, wav_index)
        tasks.append((idx, str(wav_path)))

    num_workers = max(1, (os.cpu_count() or 4) - 2)
    print(f"\nExtrayendo log-mel y MFCC usando {num_workers} procesos...")

    # Muestra inicial para conocer dimensiones exactas del espectrograma
    _, sample_mel, _ = process_single_clip(tasks[0])
    mel_shape = sample_mel.shape
    print(f"Dimensiones de cada espectrograma log-mel: {mel_shape}")

    n_clips = len(df)
    all_mel = np.empty((n_clips, *mel_shape), dtype=np.float32)
    all_mfcc = np.empty((n_clips, N_MFCC * 2), dtype=np.float32)

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for idx, log_mel, mfcc_feat in tqdm(
            executor.map(process_single_clip, tasks, chunksize=32),
            total=n_clips,
            desc="Preprocesando",
        ):
            all_mel[idx] = log_mel
            all_mfcc[idx] = mfcc_feat

    labels = df["instrument_id"].to_numpy(dtype=np.int64)
    subsets = df["subset"].to_numpy()

    train_mask = subsets == "training"
    train_mean = float(all_mel[train_mask].mean())
    train_std = float(all_mel[train_mask].std())
    print(f"\nEstadisticas log-mel (solo training): media={train_mean:.4f}, std={train_std:.4f}")

    all_mel_norm = (all_mel - train_mean) / (train_std + 1e-8)

    np.savez(
        PROCESSED_DIR / "mel_norm_stats.npz",
        mean=train_mean,
        std=train_std,
        sr=SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )

    class_map = (
        df[["instrument_id", "instrument"]]
        .drop_duplicates()
        .sort_values("instrument_id")
    )
    class_map.to_csv(PROCESSED_DIR / "classes.csv", index=False)

    for split in ("training", "validation", "test"):
        mask = subsets == split
        np.save(PROCESSED_DIR / f"X_{split}_mel.npy", all_mel_norm[mask])
        np.save(PROCESSED_DIR / f"X_{split}_mfcc.npy", all_mfcc[mask])
        np.save(PROCESSED_DIR / f"y_{split}.npy", labels[mask])
        df.loc[mask, ["subset", "instrument_id", "instrument", "uuid4"]].to_csv(
            PROCESSED_DIR / f"meta_{split}.csv", index=False
        )
        print(f"Guardado {split}: {mask.sum()} clips")

    print("\nPreprocesamiento completado.")


if __name__ == "__main__":
    main()