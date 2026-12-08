from pathlib import Path

import gradio as gr
import librosa
import numpy as np
import torch
import torch.nn as nn


MODEL_PATH = Path("models/cnn_final.pt")
STATS_PATH = Path("models/mel_norm_stats.npz")
WINDOW_SEC = 2.972


class Block(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class InstrumentCNN(nn.Module):
    def __init__(self, n_classes: int = 8, dropout: float = 0.3):
        super().__init__()
        ch = [1, 32, 64, 128, 128]
        self.features = nn.Sequential(*[Block(ch[i], ch[i + 1]) for i in range(4)])
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(ch[-1], n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x).mean(dim=(2, 3))
        return self.fc(self.drop(x))


def load_artifacts():
    stats = np.load(STATS_PATH)
    cfg = {
        "mean": float(stats["mean"]),
        "std": float(stats["std"]),
        "sr": int(stats["sr"]),
        "n_fft": int(stats["n_fft"]),
        "hop_length": int(stats["hop_length"]),
        "n_mels": int(stats["n_mels"]),
    }

    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    dropout = float(ckpt.get("dropout", 0.3))

    model = InstrumentCNN(n_classes=len(classes), dropout=dropout)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, classes, cfg


MODEL, CLASSES, CFG = load_artifacts()
WIN_SAMPLES = int(round(CFG["sr"] * WINDOW_SEC))


def audio_to_windows(y: np.ndarray) -> list:
    if len(y) <= WIN_SAMPLES:
        if len(y) < WIN_SAMPLES:
            y = np.pad(y, (0, WIN_SAMPLES - len(y)))
        return [y]

    step = WIN_SAMPLES // 2
    windows = []
    for start in range(0, len(y) - WIN_SAMPLES + 1, step):
        windows.append(y[start : start + WIN_SAMPLES])

    if (len(y) - WIN_SAMPLES) % step != 0:
        windows.append(y[-WIN_SAMPLES:])
    return windows


def extract_log_mel(chunk: np.ndarray) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=chunk,
        sr=CFG["sr"],
        n_fft=CFG["n_fft"],
        hop_length=CFG["hop_length"],
        n_mels=CFG["n_mels"],
    )
    log_mel = librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    return (log_mel - CFG["mean"]) / (CFG["std"] + 1e-8)


@torch.no_grad()
def predict_instrument(audio_path: str):
    if not audio_path:
        return {}, "Sube o graba un archivo de audio para analizar."

    y, _ = librosa.load(audio_path, sr=CFG["sr"], mono=True)
    if len(y) == 0 or np.max(np.abs(y)) < 1e-6:
        return {}, "El audio esta vacio o en silencio."

    duration = len(y) / CFG["sr"]
    windows = audio_to_windows(y)

    specs = [extract_log_mel(w) for w in windows]
    batch = torch.from_numpy(np.stack(specs)).unsqueeze(1)

    logits = MODEL(batch)
    probs = torch.softmax(logits, dim=1).mean(dim=0).numpy()

    scores = {cls: float(p) for cls, p in zip(CLASSES, probs)}
    top_idx = int(np.argmax(probs))
    info = (
        f"Prediccion principal: {CLASSES[top_idx]} ({probs[top_idx] * 100:.1f}%) | "
        f"Duracion: {duration:.2f} s | Ventanas de ~3 s promediadas: {len(windows)}"
    )
    return scores, info


demo = gr.Interface(
    fn=predict_instrument,
    inputs=gr.Audio(
        sources=["upload", "microphone"],
        type="filepath",
        label="Sube un audio (.wav, .mp3) o graba con tu microfono",
    ),
    outputs=[
        gr.Label(num_top_classes=8, label="Probabilidad por instrumento"),
        gr.Textbox(label="Resumen del analisis"),
    ],
    title="Reconocimiento de Instrumentos Musicales (CNN sobre Log-Mel)",
    description=(
        "Clasifica grabaciones solistas entre 8 instrumentos usando una CNN entrenada en Medley-solos-DB. "
        "Para audios mayores a 3 segundos, promedia las predicciones por ventanas deslizantes."
    ),
)

if __name__ == "__main__":
    demo.launch()