"""CPU unit tests for the self-owned procedural synthetic game-scene renderer."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from frameflow.dataset import (
    SequenceFrameDataset,
    SyntheticGameDataset,
    SyntheticGameFileDataset,
)
from frameflow.losses import FrameFlowLoss
from frameflow.model import FrameFlowNet
from frameflow.ops import backward_warp
from frameflow.synth_game import (
    ProceduralGameScene,
    materialize_triplets,
    render_synthetic_game_triplet,
)


def _to_bgr(arr: np.ndarray) -> torch.Tensor:
    a = arr.astype(np.float32) / 255.0
    return torch.from_numpy(a[:, :, ::-1].transpose(2, 0, 1).copy()).unsqueeze(0)


class TestSynthGame(unittest.TestCase):
    def test_triplet_contract_and_determinism(self) -> None:
        args = dict(seed=1234, width=192, height=128, t=0.5, motion_scale=1.5, render_scale=1.0)
        d1 = render_synthetic_game_triplet(**args)
        d2 = render_synthetic_game_triplet(**args)
        self.assertEqual(d1["A"].shape, (128, 192, 3))
        self.assertEqual(d1["A"].dtype, np.uint8)
        self.assertEqual(d1["flow_gt"].shape, (4, 128, 192))
        self.assertEqual(d1["vis_gt"].shape, (2, 128, 192))
        self.assertEqual(d1["hud_mask"].shape, (128, 192))
        self.assertTrue(np.isfinite(d1["flow_gt"]).all())
        self.assertTrue(np.array_equal(d1["A"], d2["A"]))
        self.assertTrue(np.array_equal(d1["flow_gt"], d2["flow_gt"]))
        self.assertTrue(np.array_equal(d1["vis_gt"], d2["vis_gt"]))
        self.assertTrue(np.array_equal(d1["hud_mask"], d2["hud_mask"]))
        self.assertFalse(np.array_equal(d1["A"], d1["B"]))
        self.assertGreater(float(d1["hud_mask"].mean()), 0.0)
        self.assertLess(float(d1["hud_mask"].mean()), 0.5)
        hud = d1["hud_mask"] > 0.5
        self.assertTrue(np.all(d1["flow_gt"][:, hud] == 0.0))
        self.assertTrue(np.all(d1["vis_gt"][:, hud] > 0.5))
        self.assertTrue(set(np.unique(d1["vis_gt"]).tolist()) <= {0.0, 1.0})

    def test_flow_matches_backward_warp(self) -> None:
        for i, t in enumerate((0.5, 1.0 / 3.0, 2.0 / 3.0, 0.25)):
            with self.subTest(t=t):
                d = render_synthetic_game_triplet(
                    seed=40 + i, width=192, height=128, t=t,
                    motion_scale=1.4, render_scale=1.0,
                )
                a = _to_bgr(d["A"])
                b = _to_bgr(d["B"])
                gt = _to_bgr(d["GT"])
                flow = torch.from_numpy(d["flow_gt"]).unsqueeze(0)
                vis = torch.from_numpy(d["vis_gt"]).unsqueeze(0)
                hud = torch.from_numpy(d["hud_mask"]).unsqueeze(0)
                for side, src, sl in ((0, a, slice(0, 2)), (1, b, slice(2, 4))):
                    warped = backward_warp(src, flow[:, sl], mode="bilinear")
                    mask = ((vis[:, side:side + 1] > 0.5) & (hud < 0.5)).float()
                    # erode one pixel to exclude motion boundaries mixed by bilinear sampling
                    mask = F.max_pool2d(mask, 3, stride=1, padding=1)
                    if float(mask.sum()) < 50:
                        continue
                    err = (warped - gt).abs().mean(dim=1, keepdim=True)
                    mae = float((err * mask).sum() / mask.sum())
                    self.assertLess(mae, 0.035, f"warp mismatch side={side} t={t}")

    def test_high_motion_oscillations_do_not_alias(self) -> None:
        # At large motion_scale, camera shake / zoom / rotation and rig gait frequencies must
        # stay below ~0.3 cycles per frame interval; otherwise A and B land near the same
        # phase while GT sits at another, so GT is no longer an in-between frame.
        for seed in (602404531, 1128847425, 591164239, 1352881855, 1501878410, 1900414352):
            scene = ProceduralGameScene(
                seed=seed, width=480, height=288, duration=1.0 / 30.0,
                motion_scale=4.5, render_scale=1.0,
            )
            freqs = [scene.zoom_freq, scene.rot_freq, scene.shake_freq, *scene.rig_freqs]
            self.assertTrue(freqs)
            for f in freqs:
                self.assertLessEqual(2.0 * math.pi * f * scene.duration,
                                     2.0 * math.pi * 0.30 + 1e-6, f"aliasing freq {f}")

    def test_motion_scale_lowres_and_arbitrary_t(self) -> None:
        low = render_synthetic_game_triplet(seed=5, width=192, height=128, t=0.5,
                                            motion_scale=0.6, render_scale=1.0)
        high = render_synthetic_game_triplet(seed=5, width=192, height=128, t=0.5,
                                             motion_scale=3.5, render_scale=1.0)
        self.assertGreater(high["meta"]["max_flow_px"], low["meta"]["max_flow_px"] * 2.0)
        self.assertGreater(high["meta"]["p95_flow_px"], low["meta"]["p95_flow_px"])
        lr = render_synthetic_game_triplet(seed=5, width=192, height=128, t=0.5,
                                           motion_scale=1.2, render_scale=0.5)
        self.assertEqual(lr["A"].shape, (128, 192, 3))
        self.assertEqual(lr["meta"]["internal_size"], [96, 64])
        self.assertGreater(float(np.abs(lr["flow_gt"]).max()), 0.0)
        d = ProceduralGameScene(seed=31, width=160, height=96, duration=0.4,
                                motion_scale=1.3, render_scale=1.0)
        f0 = d.render_frame(0.0)
        f1 = d.render_frame(0.2)
        self.assertEqual(f0.shape, (96, 160, 3))
        self.assertFalse(np.array_equal(f0, f1))

    def test_gpu_agnostic_datasets(self) -> None:
        ds = SyntheticGameDataset(length=3, width=192, height=128, seed=9,
                                  motion_scales=(1.0,), render_scale=1.0)
        self.assertEqual(len(ds), 3)
        item = ds[0]
        expected = {
            "A": (3, 128, 192), "GT": (3, 128, 192), "B": (3, 128, 192),
            "flow_gt": (4, 128, 192), "vis_gt": (2, 128, 192), "hud_mask": (1, 128, 192),
        }
        for key, shape in expected.items():
            self.assertEqual(tuple(item[key].shape), shape, key)
            self.assertTrue(torch.isfinite(item[key]).all(), key)
        self.assertTrue(0.0 < float(item["t"]) < 1.0)
        self.assertTrue(torch.equal(item["A"], ds[0]["A"]))
        self.assertFalse(torch.equal(item["A"], ds[1]["A"]))
        val = SyntheticGameDataset(length=2, width=192, height=128, seed=9,
                                   split="val", motion_scales=(1.0,), render_scale=1.0)
        self.assertEqual(tuple(val[0]["flow_gt"].shape), (4, 128, 192))

    def test_materialize_files_and_loader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            records = materialize_triplets(
                out, "train", 1, seed=77, width=160, height=96,
                t_values=(0.5,), motion_scales=(1.0,), progress=False,
            )
            self.assertEqual(len(records), 1)
            with (out / "train" / "meta.jsonl").open("w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec) + "\n")
            self.assertTrue((out / "train" / "sample_000000_A.png").is_file())
            self.assertTrue((out / "train" / "sample_000000_GT.png").is_file())
            self.assertTrue((out / "train" / "sample_000000_B.png").is_file())
            npz = np.load(out / "train" / "sample_000000_gt.npz")
            self.assertEqual(npz["flow_gt"].shape, (4, 96, 160))
            self.assertEqual(npz["flow_gt"].dtype, np.float16)
            self.assertEqual(npz["vis_gt"].shape, (2, 96, 160))
            self.assertEqual(npz["hud_mask"].shape, (96, 160))
            loader = SyntheticGameFileDataset(out, split="train")
            item = loader[0]
            self.assertEqual(tuple(item["A"].shape), (3, 96, 160))
            self.assertEqual(tuple(item["flow_gt"].shape), (4, 96, 160))
            self.assertEqual(tuple(item["hud_mask"].shape), (1, 96, 160))
            self.assertAlmostEqual(float(item["t"]), 0.5, places=6)
            self.assertTrue(torch.isfinite(item["flow_gt"]).all())
            cropped = SyntheticGameFileDataset(out, split="train", crop_size=64)
            citem = cropped[0]
            self.assertEqual(tuple(citem["A"].shape), (3, 64, 64))
            self.assertEqual(tuple(citem["flow_gt"].shape), (4, 64, 64))
            self.assertEqual(tuple(citem["vis_gt"].shape), (2, 64, 64))
            self.assertEqual(tuple(citem["hud_mask"].shape), (1, 64, 64))

    def test_prepare_cli_triplets_and_clips(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            script = ROOT / "scripts" / "prepare_synthetic_game_data.py"
            subprocess.run(
                [
                    sys.executable, str(script), "--out", str(out), "--mode", "both",
                    "--train", "1", "--val", "1", "--width", "160", "--height", "96",
                    "--seed", "9", "--motion-scales", "1.0", "--no-preview",
                    "--clip-train", "1", "--clip-val", "0", "--clip-frames", "3", "--clip-fps", "60",
                ],
                check=True, capture_output=True, text=True,
            )
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["splits"], {"train": 1, "val": 1})
            self.assertEqual(manifest["clip_splits"], {"train": 1})
            self.assertTrue((out / "train" / "meta.jsonl").is_file())
            self.assertTrue((out / "val" / "sample_000000_gt.npz").is_file())
            clip_dir = out / "clips" / "train" / "clip_00000"
            self.assertEqual(sorted(p.name for p in clip_dir.glob("*.png")), ["0000.png", "0001.png", "0002.png"])
            seq = SequenceFrameDataset([out / "clips" / "train"], crop_size=64, samples_per_epoch=2)
            self.assertEqual(len(seq.clips), 1)
            self.assertEqual(seq[0]["A"].shape, (3, 64, 64))

    def test_gt_flow_loss_and_validation_metric(self) -> None:
        model = FrameFlowNet("lite").eval()
        d = render_synthetic_game_triplet(seed=3, width=64, height=64, t=0.5,
                                          motion_scale=1.2, render_scale=1.0, hud=False)
        a = _to_bgr(d["A"])
        b = _to_bgr(d["B"])
        gt = _to_bgr(d["GT"])
        flow_gt = torch.from_numpy(d["flow_gt"]).unsqueeze(0)
        vis_gt = torch.from_numpy(d["vis_gt"]).unsqueeze(0)
        t = torch.tensor([0.5])
        with torch.no_grad():
            out = model(a, b, t, k=1, still_test=False)
        base_loss, base_metrics = FrameFlowLoss().forward(out, a, b, gt, t)
        self.assertNotIn("flow_gt", base_metrics)
        supervised, metrics = FrameFlowLoss(w_flow_gt=0.5).forward(
            out, a, b, gt, t, flow_gt=flow_gt, vis_gt=vis_gt,
        )
        self.assertIn("flow_gt", metrics)
        self.assertGreaterEqual(float(metrics["flow_gt"]), 0.0)
        self.assertGreater(float(supervised), float(base_loss))
        # Hidden flow GT should match the analytic zero-flow assumption on static HUD pixels.
        d2 = render_synthetic_game_triplet(seed=4, width=64, height=64, t=0.5,
                                           motion_scale=1.2, render_scale=1.0, hud=True)
        self.assertTrue(np.all(d2["flow_gt"][:, d2["hud_mask"] > 0.5] == 0.0))

    def test_cross_resolution_kd_anchor(self) -> None:
        torch.manual_seed(0)
        a = torch.rand(2, 3, 64, 64)
        b = torch.rand(2, 3, 64, 64)
        gt = torch.rand(2, 3, 64, 64)
        t = torch.tensor([0.5, 1.0 / 3.0])
        with torch.no_grad():
            out_s = FrameFlowNet("lite_v2").eval()(a, b, t)
            out_t = FrameFlowNet("lite").eval()(a, b, t)
        self.assertNotEqual(out_s["flow_tq"].shape[-1], out_t["flow_tq"].shape[-1])
        vis = torch.zeros(2, 2, 64, 64)
        vis[0] = 1.0  # sample 0 is synthetic (has flow GT), sample 1 mimics a movie crop
        crit = FrameFlowLoss(w_flow_gt=0.1, kd_unlabeled_only=True)
        loss, metrics = crit(
            out_s, a, b, gt, t,
            flow_gt=torch.zeros(2, 4, 64, 64), vis_gt=vis, teacher_out=out_t,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("kd_flow", metrics)
        self.assertIn("kd_ren", metrics)
        loss_all, _ = FrameFlowLoss(w_kd_flow=0.1, w_kd_render=0.3)(
            out_s, a, b, gt, t, teacher_out=out_t,
        )
        self.assertTrue(torch.isfinite(loss_all))


if __name__ == "__main__":
    unittest.main()
