"""Convert .doc files to .txt using macOS textutil."""

import subprocess
from pathlib import Path

from app.config import settings


def convert_doc_to_txt(doc_path: Path, output_dir: Path) -> Path:
    """Convert a single .doc file to .txt using textutil (macOS)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{doc_path.stem}.txt"

    result = subprocess.run(
        ["textutil", "-convert", "txt", "-stdout", str(doc_path)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"textutil failed for {doc_path}: {result.stderr}")

    output_path.write_text(result.stdout, encoding="utf-8")
    return output_path


def convert_all_docs() -> list[Path]:
    """Convert all .doc files in raw/NG-FW-BLLD/ to txt."""
    doc_dir = settings.data_raw_dir / "NG-FW-BLLD"
    output_dir = settings.data_processed_dir / "txt"
    output_dir.mkdir(parents=True, exist_ok=True)

    doc_files = sorted(doc_dir.glob("*.doc"))
    if not doc_files:
        raise FileNotFoundError(f"No .doc files found in {doc_dir}")

    converted = []
    for doc_path in doc_files:
        txt_path = convert_doc_to_txt(doc_path, output_dir)
        chars = len(txt_path.read_text(encoding="utf-8"))
        print(f"  {txt_path.name}: {chars:,} chars")
        converted.append(txt_path)

    print(f"\nConverted {len(converted)} files to {output_dir}")
    return converted
