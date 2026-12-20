"""Shared helpers for the builder scripts (run on the training machine, need PyTorch)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent / "app"
CODE_ENV = "OTR_CODE_DIR"


def find_code_dir() -> Path:
    """The folder holding difficulty_nn and taiko_pipeline (taiko_app itself can live elsewhere):
    the OTR_CODE_DIR environment variable, else "code_dir" in builder/local_paths.json (private,
    ignored by git), else the folder that contains taiko_app -- the first of these that really
    contains difficulty_nn (if none does, the first one given, for the error message)."""
    candidates = []
    env = os.environ.get(CODE_ENV, "").strip()
    if env:
        candidates.append(Path(env))
    try:
        cfg = json.loads((HERE / "local_paths.json").read_text(encoding="utf-8"))["paths"]
        if cfg.get("code_dir") and not str(cfg["code_dir"]).startswith("<"):
            candidates.append(Path(cfg["code_dir"]))
    except (OSError, ValueError, KeyError, TypeError):
        pass
    candidates.append(HERE.parent.parent)
    return next((c for c in candidates if (c / "difficulty_nn").is_dir()), candidates[0])


CODE_DIR = find_code_dir()
CLAUDE_DIR = CODE_DIR                   # (old name)
for p in (APP_DIR, CODE_DIR / "difficulty_nn", CODE_DIR / "taiko_pipeline"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def missing_code_message() -> str:
    missing = [n for n in ("difficulty_nn", "taiko_pipeline") if not (CODE_DIR / n).is_dir()]
    if not missing:
        return ""
    return (f"error: {' and '.join(missing)} not found in {CODE_DIR}. Set \"code_dir\" in "
            f"builder/local_paths.json to the folder that contains difficulty_nn and taiko_pipeline "
            f"(or the environment variable {CODE_ENV}).")

from taiko_core.importer import PIPELINE_VERSION  # noqa: E402
from taiko_core.packages import ATTRIBUTION, MODEL_FORMAT  # noqa: E402,F401

SUBNET_PREFIX = "object_subnet."


OLD_HEAD_MESSAGE = ("this checkpoint has the old accuracy-only head; the app needs the great/ok/miss model. "
                    "Convert it with difficulty_nn/convert_to_judgments.py (and train it a while) first: "
                    "see HOW_TO_TRAIN.md")


def checkpoint_is_judgments(ckpt) -> bool:
    return bool(ckpt["config"].get("judgments", False))


def load_checkpoint_model(path, device="cpu"):
    """-> (DifficultyModel in eval mode, checkpoint dict). Refuses old-head checkpoints."""
    import torch
    if missing_code_message():
        raise SystemExit(missing_code_message())
    from model import DifficultyModel, config_from_checkpoint

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if not checkpoint_is_judgments(ckpt):
        raise SystemExit(f"error: {OLD_HEAD_MESSAGE}")
    cfg = config_from_checkpoint(ckpt)
    model = DifficultyModel(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)
    return model, ckpt


def subnet_state(ckpt) -> dict:
    return {k[len(SUBNET_PREFIX):]: v for k, v in ckpt["model"].items() if k.startswith(SUBNET_PREFIX)}


def compute_model_id(ckpt, feature_mean, feature_std) -> str:
    """Identifies the note subnet + feature normalization + pipeline: every package and
    chart database made from them carries this id, and the app refuses to mix ids."""
    import numpy as np

    h = hashlib.sha256()
    for k, v in sorted(subnet_state(ckpt).items()):
        h.update(k.encode())
        h.update(v.detach().cpu().float().numpy().tobytes())
    h.update(np.asarray(feature_mean, np.float64).tobytes())
    h.update(np.asarray(feature_std, np.float64).tobytes())
    h.update(PIPELINE_VERSION.encode())
    return h.hexdigest()[:16]


def load_dataset_meta(dataset_dir) -> dict:
    meta = json.loads((Path(dataset_dir) / "meta.json").read_text())
    if "strainer_formula" not in meta or meta.get("time_axis") != "per_player":
        raise SystemExit(f"error: {Path(dataset_dir) / 'meta.json'} was not written by the current "
                         "build_training_data.py (no strainer_formula / per-player time axis): this looks like "
                         "the old dataset. Build the packages from the new dataset and its checkpoint.")
    formula = meta["strainer_formula"]
    order = meta.get("feature_column_order", "congregal")
    if formula != "congregal" or order != "congregal":
        raise SystemExit(f"error: the dataset uses strainer formula {formula!r} / order {order!r}; the app "
                         "pipeline computes the intended formula in congregal order. Use a dataset built with "
                         "build_training_data.py defaults.")
    return meta


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(folder: Path, package: str, version: str, model_id: str, files: list[str], extra=None) -> dict:
    m = {"package": package, "version": version, "model_id": model_id, "pipeline_version": PIPELINE_VERSION,
         "model_format": MODEL_FORMAT, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
         "files": {f: {"size": (folder / f).stat().st_size, "sha256": sha256_file(folder / f)} for f in files}}
    if extra:
        m.update(extra)
    (folder / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    return m


def prepare_out(folder, overwrite: bool, files: list[str]) -> Path:
    folder = Path(folder)
    existing = [f for f in files + ["manifest.json"] if (folder / f).exists()]
    if existing and not overwrite:
        raise SystemExit(f"error: {folder} already has {existing} (pass --overwrite)")
    folder.mkdir(parents=True, exist_ok=True)
    for f in existing:
        (folder / f).unlink()
    return folder
