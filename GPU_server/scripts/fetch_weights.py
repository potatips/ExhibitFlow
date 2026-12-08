#!/usr/bin/env python3
"""Download ExhibitFlow model weights from HuggingFace into GPU_server/weights.

Usage:
    python scripts/fetch_weights.py [dst_dir] [repo_id]
Private HF repos use HF_TOKEN from environment.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NEED = ["best_ckpt.pth", "osnet_x0_25.pth", "ltc_motion_mot17.pth", "dma_gbm_mot17.gbm"]


def required_weights(models: dict | None = None) -> list[str]:
    """Return configured detector/tracker weight filenames from exhibitflow_gpu.settings.MODELS."""
    if models is None:
        try:
            root_str = str(ROOT)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            import exhibitflow_gpu.settings as ef_settings

            models = ef_settings.MODELS
        except Exception:  # noqa: BLE001
            return list(DEFAULT_NEED)

    out: list[str] = []
    det = models.get("detector") or {}
    if (det.get("backend") == "yolox" or "ckpt" in det) and det.get("ckpt"):
        out.append(str(det["ckpt"]))

    trk = models.get("tracker") or {}
    if str(trk.get("backend") or "").startswith("bytetrack_dma_ltc"):
        if trk.get("with_reid", True) and trk.get("reid_ckpt"):
            out.append(str(trk["reid_ckpt"]))
        if trk.get("ltc_ckpt"):
            out.append(str(trk["ltc_ckpt"]))
        if trk.get("dma_ckpt"):
            out.append(str(trk["dma_ckpt"]))

    return list(dict.fromkeys(out))


NEED = required_weights()


def _has_weight(dst: Path, weight: str) -> bool:
    p = Path(weight)
    return p.exists() or any(dst.rglob(p.name))


def missing_weights(dst: Path, need: list[str]) -> list[str]:
    return [w for w in need if not _has_weight(dst, w)]


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    dst = Path(args[0]) if len(args) > 0 else (ROOT / "weights")
    repo = args[1] if len(args) > 1 else os.environ.get("HF_REPO", "hungnguyen190204/model_exhibitflow")
    dst.mkdir(parents=True, exist_ok=True)

    need = required_weights()
    miss = missing_weights(dst, need)
    if not miss:
        print(f"[weights] All {len(need)} weight files already present in {dst}: {', '.join(need)}")
        return

    from huggingface_hub import snapshot_download

    allow_patterns = list(
        dict.fromkeys(pat for w in miss for pat in (Path(w).name, f"**/{Path(w).name}"))
    )
    print(f"[weights] Downloading {repo} ({', '.join(miss)}) -> {dst}", flush=True)
    try:
        snapshot_download(
            repo,
            local_dir=str(dst),
            allow_patterns=allow_patterns,
            token=os.environ.get("HF_TOKEN") or None,
        )
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"[weights] Failed ({type(exc).__name__}: {exc}). Set HF_TOKEN if repo is private.")

    still_missing = missing_weights(dst, need)
    if still_missing:
        sys.exit("[weights] HuggingFace repo missing required files: " + ", ".join(still_missing))
    print("[weights] Done")


if __name__ == "__main__":
    main()
