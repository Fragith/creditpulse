"""Scarica il dataset 'Give Me Some Credit' in data/raw/cs-training.csv.

Fonte primaria: Kaggle API (https://www.kaggle.com/c/GiveMeSomeCredit).
Override: env var CREDITPULSE_DATA_URL può puntare a un mirror (CSV o ZIP).

LICENZA — perché non bundliamo il CSV nel repo:
Il dataset appartiene alla competizione Kaggle 'Give Me Some Credit' (2011) e i
termini Kaggle vietano la redistribuzione non autorizzata. Per questo:
- data/ è in .gitignore (mai committato);
- non hardcodiamo un mirror GitHub di terzi (può sparire ed è in violazione
  dei TOS originali del dataset);
- l'utente scarica per sé via Kaggle API, con un account che ha accettato le
  regole della competizione.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
TARGET_FILE = DATA_DIR / "cs-training.csv"

# Il CSV reale pesa ~7 MB. Un file < 1 MB significa quasi sempre che il mirror
# ha restituito una pagina HTML di errore con status 200.
MIN_BYTES = 1_000_000


def already_present() -> bool:
    return TARGET_FILE.exists() and TARGET_FILE.stat().st_size > MIN_BYTES


def _http_get(url: str, dest: Path) -> None:
    import requests

    print(f"[download] GET {url}")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 16):
                if chunk:
                    f.write(chunk)


def _extract_training_csv(zip_path: Path, dest: Path) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        match = next((n for n in names if n.endswith("cs-training.csv")), None)
        if not match:
            raise FileNotFoundError(f"cs-training.csv non trovato nello zip: {names}")
        with zf.open(match) as src, open(dest, "wb") as dst:
            shutil.copyfileobj(src, dst)


def _try_url_override() -> bool:
    url = os.environ.get("CREDITPULSE_DATA_URL")
    if not url:
        return False
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if url.lower().endswith(".zip"):
        tmp = DATA_DIR / "_mirror.zip"
        try:
            _http_get(url, tmp)
            _extract_training_csv(tmp, TARGET_FILE)
        finally:
            tmp.unlink(missing_ok=True)
    else:
        _http_get(url, TARGET_FILE)
    if TARGET_FILE.stat().st_size < MIN_BYTES:
        TARGET_FILE.unlink(missing_ok=True)
        raise RuntimeError(
            "download troppo piccolo: il mirror ha probabilmente restituito una pagina d'errore."
        )
    return True


def _try_kaggle_cli() -> bool:
    # Invochiamo via `python -m kaggle` invece di `shutil.which("kaggle")`:
    # su Windows il binario kaggle.exe finisce in Scripts/ e spesso NON è in PATH,
    # mentre `python -m kaggle` funziona ovunque sia installato il pacchetto.
    try:
        import kaggle  # noqa: F401
    except ImportError:
        return False
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("[download] python -m kaggle competitions download -c GiveMeSomeCredit")
    proc = subprocess.run(
        [
            sys.executable, "-m", "kaggle", "competitions", "download",
            "-c", "GiveMeSomeCredit",
            "-p", str(DATA_DIR),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        return False
    zip_path = DATA_DIR / "GiveMeSomeCredit.zip"
    if not zip_path.exists():
        return False
    try:
        _extract_training_csv(zip_path, TARGET_FILE)
    finally:
        zip_path.unlink(missing_ok=True)
    return True


def _print_instructions() -> None:
    print(
        "\n[errore] Impossibile scaricare il dataset.\n"
        "\nOpzione A — Kaggle API (consigliata):\n"
        "  1) pip install kaggle  (già in requirements? no — installa manualmente se serve)\n"
        "  2) crea un token API: https://www.kaggle.com/settings/account → 'Create New Token'\n"
        "  3) salva il file 'kaggle.json' scaricato in:\n"
        "     - Linux/Mac: ~/.kaggle/kaggle.json   (poi: chmod 600 ~/.kaggle/kaggle.json)\n"
        "     - Windows:   %USERPROFILE%\\.kaggle\\kaggle.json\n"
        "  4) accetta le regole della competizione (una tantum, serve un account Kaggle):\n"
        "     https://www.kaggle.com/c/GiveMeSomeCredit/rules\n"
        "  5) rilancia: make data\n"
        "\nOpzione B — Mirror diretto (se hai un URL fidato a un CSV o ZIP):\n"
        "  CREDITPULSE_DATA_URL=<url> make data\n",
        file=sys.stderr,
    )


def main() -> int:
    if already_present():
        size = TARGET_FILE.stat().st_size
        print(f"[skip] {TARGET_FILE} già presente ({size:,} bytes).")
        return 0

    for attempt in (_try_url_override, _try_kaggle_cli):
        try:
            if attempt():
                size = TARGET_FILE.stat().st_size
                print(f"[ok] scaricato in {TARGET_FILE} ({size:,} bytes).")
                return 0
        except Exception as e:
            print(f"[warn] {attempt.__name__} fallito: {e}", file=sys.stderr)

    _print_instructions()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
