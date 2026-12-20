#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
# Additional Terms: see LICENSE-ADDITIONAL_TERMS-zh-CN.md (v1.6.7-r4)
"""Evaluate GameFI checkpoints on materialized synthetic game-scene triplets.

Reports PSNR (model and naive time-linear blend), HUD fidelity, and exact-flow
endpoint error on the visibility masks. Optionally writes a comparison montage.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from frameflow.config import get_preset
from frameflow.dataset import SyntheticGameFileDataset
from frameflow.model import FrameFlowNet


def psnr_u8(pred: np.ndarray, gt: np.ndarray) -> float:
    diff = pred.astype(np.float64) - gt.astype(np.float64)
    mse = float(np.mean(diff * diff))
    return 99.0 if mse < 1e-10 else 20.0 * math.log10(255.0 / math.sqrt(mse))


def load_model(ckpt_path: Path, device: torch.device) -> tuple[FrameFlowNet, str]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    preset = ck.get("preset", "std")
    model = FrameFlowNet(get_preset(preset)).to(device).eval()
    model.load_state_dict(ck.get("ema", ck["model"]))
    return model, f"{preset}@{ck.get('step', '?')}"


def flow_epe(pred_flow: torch.Tensor, flow_gt: torch.Tensor, vis_gt: torch.Tensor) -> float:
    pf = pred_flow.float()
    hq, wq = pf.shape[-2:]
    target = F.interpolate(flow_gt.float(), size=(hq, wq), mode="area")
    vq = F.interpolate(vis_gt.float(), size=(hq, wq), mode="area").clamp(0.0, 1.0)
    ea = torch.linalg.vector_norm(pf[:, 0:2] - target[:, 0:2], dim=1, keepdim=True) * vq[:, 0:1]
    eb = torch.linalg.vector_norm(pf[:, 2:4] - target[:, 2:4], dim=1, keepdim=True) * vq[:, 1:2]
    denom = vq[:, 0:1].sum() + vq[:, 1:2].sum()
    return float((ea.sum() + eb.sum()) / denom) if float(denom) > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate GameFI on synthetic game-scene triplets")
    ap.add_argument("--ckpts", nargs="+", required=True, help="Checkpoint .pt files")
    ap.add_argument("--data", required=True, help="Directory from prepare_synthetic_game_data.py (triplets mode)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", default="eval_outputs/synth_game")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-samples", type=int, default=0, help="0 = all samples")
    ap.add_argument("--preview-samples", type=int, default=4)
    args = ap.parse_args()

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    ds = SyntheticGameFileDataset(args.data, split=args.split)
    count = len(ds) if args.max_samples <= 0 else min(len(ds), args.max_samples)
    models = [load_model(Path(p), device) for p in args.ckpts]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict = {
        "split": args.split, "samples": count,
        "models": [{"ckpt": str(p), "label": label} for p, (_, label) in zip(args.ckpts, models)],
    }
    per_model = {label: {"psnr": [], "psnr_t05": [], "psnr_arb": [], "blend_psnr": [], "hud_mad": [], "epe": []}
                 for _, label in models}
    preview_rows: list[list[np.ndarray]] = []

    for i in range(count):
        item = ds[i]
        a = item["A"].unsqueeze(0).to(device)
        b = item["B"].unsqueeze(0).to(device)
        gt = item["GT"].unsqueeze(0).to(device)
        t = item["t"].view(1).to(device)
        hm = item["hud_mask"].unsqueeze(0).to(device)
        flow_gt = item["flow_gt"].unsqueeze(0).to(device)
        vis_gt = item["vis_gt"].unsqueeze(0).to(device)

        def to_rgb(x: torch.Tensor) -> np.ndarray:
            arr = x.detach().clamp(0, 1).float().cpu().numpy()[0]
            return np.clip(np.rint(arr[::-1].transpose(1, 2, 0) * 255.0), 0, 255).astype(np.uint8)

        gt_rgb = to_rgb(gt)
        a_rgb, b_rgb = to_rgb(a), to_rgb(b)
        tf = float(t.item())
        blend = ((1.0 - tf) * a + tf * b).clamp(0, 1)
        blend_psnr = psnr_u8(to_rgb(blend), gt_rgb)
        preds_for_preview = []

        with torch.no_grad():
            for model, label in models:
                out = model(a, b, t, k=model.cfg.k_default, still_test=False)
                pred_rgb = to_rgb(out["render"])
                p = psnr_u8(pred_rgb, gt_rgb)
                st = per_model[label]
                st["psnr"].append(p)
                (st["psnr_t05"] if abs(tf - 0.5) < 1e-3 else st["psnr_arb"]).append(p)
                st["blend_psnr"].append(blend_psnr)
                if float(hm.sum()) > 0:
                    err = ((out["render"].clamp(0, 1) - gt).abs() * hm).sum() / (hm.sum() * 3.0 + 1e-6)
                    st["hud_mad"].append(float(err.item()) * 255.0)
                st["epe"].append(flow_epe(out["flow_tq"], flow_gt, vis_gt))
                preds_for_preview.append(pred_rgb)

        if i < args.preview_samples:
            preview_rows.append([a_rgb, to_rgb(blend), gt_rgb, *preds_for_preview])
        if (i + 1) % max(1, count // 10) == 0 or i + 1 == count:
            print(f"[eval-synth] {i + 1}/{count}", flush=True)

    def avg(xs: list[float]) -> float:
        return round(float(sum(xs) / len(xs)), 3) if xs else 0.0

    summary["results"] = []
    header = f"{'model':16s} {'PSNR':>7s} {'t=0.5':>7s} {'arb-t':>7s} {'blend':>7s} {'gain':>7s} {'EPE(px)':>8s} {'HUD/255':>8s}"
    print(header)
    print("-" * len(header))
    for _, label in models:
        st = per_model[label]
        entry = {
            "label": label,
            "psnr": avg(st["psnr"]), "psnr_t05": avg(st["psnr_t05"]), "psnr_arb": avg(st["psnr_arb"]),
            "blend_psnr": avg(st["blend_psnr"]), "gain_over_blend": round(avg(st["psnr"]) - avg(st["blend_psnr"]), 3),
            "flow_epe_px": avg(st["epe"]), "hud_mad255": avg(st["hud_mad"]),
        }
        summary["results"].append(entry)
        print(f"{label:16s} {entry['psnr']:7.2f} {entry['psnr_t05']:7.2f} {entry['psnr_arb']:7.2f} "
              f"{entry['blend_psnr']:7.2f} {entry['gain_over_blend']:+7.2f} {entry['flow_epe_px']:8.2f} "
              f"{entry['hud_mad255']:8.2f}")

    if preview_rows:
        sheet = np.concatenate([np.concatenate(row, axis=1) for row in preview_rows], axis=0)
        Image.fromarray(sheet, mode="RGB").save(out_dir / "preview_compare.png")
        summary["preview"] = "preview_compare.png"
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[eval-synth] wrote {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
