from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Mapping

from .paths import ARTIFACTS_DIR


def timestamped_dir(parent: Path, prefix: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return parent / f"{prefix}-{stamp}"


def prepare_output_dir(path: Path, overwrite: bool = False) -> Path:
    path = ensure_artifact_parent(path)
    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory already exists and is not empty: {path}. "
            "Choose a new path or pass --overwrite."
        )
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_artifact_parent(path: Path) -> Path:
    resolved = path.resolve()
    artifacts_root = ARTIFACTS_DIR.resolve()
    try:
        resolved.relative_to(artifacts_root)
    except ValueError as exc:
        raise ValueError(
            f"Output path must stay under artifacts/: {resolved}"
        ) from exc
    return resolved


def write_json(path: Path, payload: Mapping[str, Any], overwrite: bool = False) -> Path:
    path = ensure_artifact_parent(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return path


def write_metric_frames(output_dir: Path, frames: Mapping[str, Any], overwrite: bool = False) -> Dict[str, Path]:
    output_dir = ensure_artifact_parent(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}
    for filename, frame in frames.items():
        path = output_dir / filename
        if path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing file: {path}")
        frame.to_csv(path, index=False)
        written[filename] = path
    return written


def zip_directory(source_dir: Path, output_zip: Path, overwrite: bool = False) -> Path:
    source_dir = source_dir.resolve()
    if not source_dir.is_dir():
        raise NotADirectoryError(f"Source directory does not exist: {source_dir}")

    output_zip = ensure_artifact_parent(output_zip)
    if output_zip.suffix.lower() != ".zip":
        output_zip = output_zip.with_suffix(".zip")
    try:
        output_zip.resolve().relative_to(source_dir)
    except ValueError:
        pass
    else:
        raise ValueError(f"Archive path cannot be inside the source directory: {output_zip}")
    if output_zip.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing archive: {output_zip}")

    output_zip.parent.mkdir(parents=True, exist_ok=True)
    archive_base = str(output_zip.with_suffix(""))
    created = shutil.make_archive(archive_base, "zip", root_dir=str(source_dir))
    return Path(created)
