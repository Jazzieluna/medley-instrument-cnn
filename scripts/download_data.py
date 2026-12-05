import tarfile
from pathlib import Path
import requests
from tqdm import tqdm


RAW_DIR = Path("data/raw")
ZENODO_API_URL = "https://zenodo.org/api/records/3464194"


def download_file(url: str, dest_path: Path) -> None:
    if dest_path.exists():
        print(f"Archivo ya existe, se omite descarga: {dest_path}")
        return

    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    total_size = int(response.headers.get("content-length", 0))

    with open(dest_path, "wb") as f, tqdm(
        desc=dest_path.name,
        total=total_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))


def extract_tar(tar_path: Path, extract_to: Path) -> None:
    marker = extract_to / f".extracted_{tar_path.name}"
    if marker.exists():
        print(f"Archivo ya extraido previamente: {tar_path.name}")
        return

    print(f"Extrayendo {tar_path.name} en {extract_to}...")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=extract_to)

    marker.touch()
    print(f"Extraccion completada: {tar_path.name}")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("Consultando archivos en Zenodo (v1.2)...")
    resp = requests.get(ZENODO_API_URL, timeout=30)
    resp.raise_for_status()
    files = resp.json().get("files", [])

    if not files:
        raise RuntimeError("No se encontraron archivos en el registro de Zenodo.")

    for file_info in files:
        filename = file_info["key"]
        download_url = file_info["links"]["self"]
        dest_path = RAW_DIR / filename

        download_file(download_url, dest_path)

        if filename.endswith((".tar.gz", ".tgz")):
            extract_tar(dest_path, RAW_DIR)

    wav_count = len(list(RAW_DIR.rglob("*.wav")))
    print(f"Total de archivos .wav encontrados: {wav_count}")


if __name__ == "__main__":
    main()