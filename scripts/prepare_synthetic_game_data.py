#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Additional Terms: see LICENSE-ADDITIONAL_TERMS-zh-CN.md (v1.6.7-r4)
"""Materialize license-clean synthetic game-scene training triplets or clips.

Everything is rendered procedurally by ``frameflow.synth_game`` (no third-party
video, screenshots, sprites or fonts). Triplet mode writes RGB PNG frames plus a
``*_gt.npz`` containing exact midpoint-to-A/B optical flow (full-res pixels),
visibility masks and the static HUD mask. Clip mode writes sequential frames
that the existing ``SequenceFrameDataset`` can read directly.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frameflow.synth_game import (
    GENERATOR_VERSION,
    ProceduralGameScene,
    materialize_triplets,
)


def _parse_floats(text: str, name: str) -> tuple[float, ...]:
    values = tuple(float(x) for x in text.split(",") if x.strip())
    if not values:
        raise SystemExit(f"--{name} must contain at least one number")
    return values


def _preview_sheet(out_dir: Path, split_dir: Path, records: list[dict], max_samples: int = 4) -> None:
    if not records:
        return
    rows = []
    for rec in records[:max_samples]:
        stem = rec["sample"]
        imgs = [Image.open(split_dir / f"{stem}_{s}.png").convert("RGB") for s in ("A", "GT", "B")]
        rows.append(np.concatenate([np.asarray(im, dtype=np.uint8) for im in imgs], axis=1))
    sheet = Image.fromarray(np.concatenate(rows, axis=0), mode="RGB")
    sheet.save(out_dir / "preview_triplets.png")


def _make_clips(root: Path, split: str, count: int, *, seed: int, width: int, height: int,
                frames: int, fps: float, motion_scales: tuple[float, ...],
                hud: bool, quantize: bool) -> list[dict]:
    split_dir = root / split
    split_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    duration = frames / float(fps)
    for ci in range(count):
        rng = np.random.default_rng(seed * 100003 + (0 if split == "train" else 7777) + ci)
        sample_seed = int(rng.integers(0, 2**31 - 1))
        mscale = float(motion_scales[int(rng.integers(0, len(motion_scales)))])
        scene = ProceduralGameScene(
            seed=sample_seed, width=width, height=height, duration=duration,
            motion_scale=mscale, hud=hud, quantize=quantize,
        )
        clip_dir = split_dir / f"clip_{ci:05d}"
        clip_dir.mkdir(parents=True, exist_ok=True)
        for k in range(frames):
            frame = scene.render_frame(k / float(fps))
            Image.fromarray(frame, mode="RGB").save(clip_dir / f"{k:04d}.png")
        records.append({
            "generator": GENERATOR_VERSION, "sample": f"clip_{ci:05d}", "split": split,
            "seed": sample_seed, "motion_scale": mscale, "width": width, "height": height,
            "frames": frames, "fps": fps, "duration_s": duration,
            "theme": scene.theme_name, "action": getattr(scene, "primary_action", "custom"),
            "render_scale": scene.render_scale, "hud": scene.hud_overlay is not None,
        })
        if ci + 1 == count or (ci + 1) % max(1, count // 10) == 0:
            print(f"[synth-game] {split} clip {ci + 1}/{count} ({scene.theme_name}, "
                  f"{getattr(scene, 'primary_action', 'custom')})", flush=True)
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate self-owned synthetic game-scene data")
    ap.add_argument("--out", default="data/synth_game", help="Output directory (gitignored)")
    ap.add_argument("--mode", choices=["triplets", "clips", "both"], default="triplets")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=288)
    ap.add_argument("--train", type=int, default=200, help="Number of train triplets")
    ap.add_argument("--val", type=int, default=32, help="Number of val triplets")
    ap.add_argument("--dt", type=float, default=1.0 / 30.0,
                    help="Time span in seconds between frames A and B")
    ap.add_argument("--t-values", default="0.5,0.3333333333333333,0.6666666666666666,0.25,0.75")
    ap.add_argument("--motion-scales", default="0.7,1.2,2.0,3.2,4.5")
    ap.add_argument("--no-hud", action="store_true", help="Disable the static HUD overlay")
    ap.add_argument("--no-quantize", action="store_true", help="Disable color quantization")
    ap.add_argument("--no-preview", action="store_true", help="Skip preview_triplets.png")
    ap.add_argument("--clip-train", type=int, default=24)
    ap.add_argument("--clip-val", type=int, default=4)
    ap.add_argument("--clip-frames", type=int, default=24)
    ap.add_argument("--clip-fps", type=float, default=60.0)
    args = ap.parse_args()

    if args.width < 32 or args.height < 32:
        raise SystemExit("width and height must be at least 32")
    if args.width % 32 != 0 or args.height % 32 != 0:
        print(f"[synth-game] note: GameFI expects H,W % 32 == 0; got {args.width}x{args.height}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_values = _parse_floats(args.t_values, "t-values")
    motion_scales = _parse_floats(args.motion_scales, "motion-scales")
    hud = not args.no_hud
    quantize = not args.no_quantize

    manifest: dict = {
        "schema": 1,
        "generator": GENERATOR_VERSION,
        "origin": "100% procedural synthetic game frames; no third-party media, screenshots, sprites or fonts",
        "license_note": "Frames and ground-truth tensors are produced by this repository's code "
                        "and may be used for training/testing under the project license.",
        "seed": args.seed,
        "width": args.width,
        "height": args.height,
        "motion_scales": list(motion_scales),
        "modes": [],
    }

    if args.mode in ("triplets", "both"):
        manifest["modes"].append("triplets")
        manifest["dt_s"] = args.dt
        manifest["t_values"] = list(t_values)
        manifest["splits"] = {}
        for split, count in (("train", args.train), ("val", args.val)):
            if count <= 0:
                continue
            records = materialize_triplets(
                out, split, count, seed=args.seed, width=args.width, height=args.height,
                t_values=t_values, duration=args.dt, motion_scales=motion_scales,
                hud=hud, quantize=quantize,
            )
            split_dir = out / split
            with (split_dir / "meta.jsonl").open("w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            manifest["splits"][split] = len(records)
            if split == "train" and not args.no_preview:
                _preview_sheet(out, split_dir, records)

    if args.mode in ("clips", "both"):
        manifest["modes"].append("clips")
        manifest["clip_frames"] = args.clip_frames
        manifest["clip_fps"] = args.clip_fps
        manifest["clip_splits"] = {}
        clips_root = out / "clips"
        for split, count in (("train", args.clip_train), ("val", args.clip_val)):
            if count <= 0:
                continue
            records = _make_clips(
                clips_root, split, count, seed=args.seed, width=args.width, height=args.height,
                frames=args.clip_frames, fps=args.clip_fps, motion_scales=motion_scales,
                hud=hud, quantize=quantize,
            )
            split_dir = clips_root / split
            with (split_dir / "clips_meta.jsonl").open("w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            manifest["clip_splits"][split] = len(records)

    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[synth-game] wrote {out}/manifest.json", flush=True)


if __name__ == "__main__":
    main()
