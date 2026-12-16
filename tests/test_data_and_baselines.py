"""Unit tests for Member 1: data pipeline, corruptions, trainer, and baselines."""

from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.corruptions import (
    CorruptedDataset,
    apply_brightness_contrast,
    apply_gaussian_noise,
    apply_random_occlusion,
)
from src.data.dataset import CLASS_NAMES, CLASS_NAMES_ZH, stratified_split_indices
from src.engine.trainer import evaluate_model, train_model
from src.models.baselines import BASELINE_REGISTRY
from src.utils.config import load_config
from src.utils.metrics import compute_classification_metrics
from src.utils.seed import set_seed


class TestMember1DataAndBaselines(unittest.TestCase):
    def setUp(self) -> None:
        set_seed(42)
        self.cfg = load_config()

    def test_class_names_and_stratified_split(self) -> None:
        self.assertEqual(len(CLASS_NAMES), 10)
        self.assertEqual(len(CLASS_NAMES_ZH), 10)

        targets = np.repeat(np.arange(10), 50)
        train_idx, val_idx = stratified_split_indices(targets, val_ratio=0.1, seed=42)
        self.assertEqual(len(train_idx), 450)
        self.assertEqual(len(val_idx), 50)
        self.assertEqual(len(set(train_idx).intersection(val_idx)), 0)
        # Every class should have exactly 5 validation samples
        val_counts = np.bincount(targets[val_idx], minlength=10)
        self.assertTrue(np.all(val_counts == 5))

    def test_corruptions_bounds_and_determinism(self) -> None:
        raw_imgs = torch.rand(16, 1, 28, 28)
        labels = torch.randint(0, 10, (16,))
        base_ds = TensorDataset(raw_imgs, labels)

        # Direct function bounds in [0, 1]
        gen = torch.Generator().manual_seed(123)
        noisy = apply_gaussian_noise(raw_imgs[0], sigma=0.2, generator=gen)
        occ = apply_random_occlusion(raw_imgs[0], area_ratio=0.25, generator=gen)
        bright = apply_brightness_contrast(raw_imgs[0], shift=0.25)
        for img in (noisy, occ, bright):
            self.assertEqual(tuple(img.shape), (1, 28, 28))
            self.assertGreaterEqual(float(img.min()), 0.0)
            self.assertLessEqual(float(img.max()), 1.0)

        # Dataset wrapper determinism
        for ctype, sev in [
            ("gaussian_noise", 0.15),
            ("occlusion", 0.20),
            ("brightness_contrast", -0.20),
        ]:
            ds1 = CorruptedDataset(base_ds, ctype, sev, seed=42)
            ds2 = CorruptedDataset(base_ds, ctype, sev, seed=42)
            x1, y1 = ds1[3]
            x2, y2 = ds2[3]
            self.assertTrue(torch.allclose(x1, x2))
            self.assertEqual(y1, y2)
            self.assertEqual(x1.dtype, torch.float32)

    def test_baseline_models_interface(self) -> None:
        x = torch.randn(4, 1, 28, 28)
        for name, cls in BASELINE_REGISTRY.items():
            model = cls(num_classes=10)
            logits = model(x)
            feats = model.extract_features(x)
            cam_layer = model.get_cam_target_layer()

            self.assertEqual(tuple(logits.shape), (4, 10), f"{name} logits shape mismatch")
            self.assertEqual(feats.ndim, 2, f"{name} features must be 2D")
            self.assertEqual(feats.shape[0], 4)
            if name == "mlp":
                self.assertIsNone(cam_layer)
            else:
                self.assertIsNotNone(cam_layer, f"{name} must expose CAM layer")

    def test_metrics_and_trainer_smoke(self) -> None:
        m = compute_classification_metrics([0, 1, 2, 0], [0, 1, 1, 0], num_classes=3)
        self.assertAlmostEqual(m["accuracy"], 0.75)
        self.assertEqual(len(m["confusion_matrix"]), 3)

        x = torch.randn(32, 1, 28, 28)
        y = torch.randint(0, 10, (32,))
        loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=False)

        model = BASELINE_REGISTRY["lenet5"](num_classes=10)
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt = str(Path(tmpdir) / "lenet5.pt")
            train_res = train_model(
                model=model,
                train_loader=loader,
                val_loader=loader,
                cfg=self.cfg,
                save_path=ckpt,
                device=torch.device("cpu"),
                epochs=2,
                verbose=False,
            )
            self.assertTrue(Path(ckpt).exists())
            self.assertEqual(len(train_res["history"]["val_acc"]), 2)
            self.assertGreaterEqual(train_res["best_epoch"], 1)

            eval_res = evaluate_model(model, loader, device=torch.device("cpu"))
            self.assertEqual(eval_res["logits"].shape, (32, 10))
            self.assertEqual(eval_res["targets"].shape, (32,))
            self.assertIn("macro_f1", eval_res)


if __name__ == "__main__":
    unittest.main()
