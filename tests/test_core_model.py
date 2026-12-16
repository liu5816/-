"""Unit tests for Member 2: MS-ECA-ResNet, ablations, calibration, profiler, Grad-CAM."""

import unittest
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.analysis.interpretability import GradCAM, compute_tsne, extract_embeddings
from src.engine.calibration import (
    TemperatureScaler,
    compute_ece,
    evaluate_selective_prediction,
    softmax_numpy,
)
from src.models import build_model, list_available_models
from src.models.ms_eca_resnet import ECALayer, MSECAResNet
from src.utils.complexity import profile_model


class TestMember2CoreModelAndCalibration(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        np.random.seed(42)

    def test_factory_and_ablation_variants(self) -> None:
        self.assertIn("ms_eca_resnet", list_available_models())
        x = torch.randn(4, 1, 28, 28)
        y = torch.randint(0, 10, (4,))

        configs = [
            {"use_multiscale": True, "use_eca": True, "use_residual": True, "width_mult": 1.0},
            {"use_multiscale": False, "use_eca": True, "use_residual": True, "width_mult": 1.0},
            {"use_multiscale": True, "use_eca": False, "use_residual": True, "width_mult": 1.0},
            {"use_multiscale": True, "use_eca": True, "use_residual": False, "width_mult": 1.0},
            {"use_multiscale": True, "use_eca": True, "use_residual": True, "width_mult": 0.5},
        ]
        for cfg in configs:
            model = build_model("ms_eca_resnet", num_classes=10, **cfg)
            logits = model(x)
            feats = model.extract_features(x)
            self.assertEqual(tuple(logits.shape), (4, 10))
            self.assertEqual(feats.ndim, 2)
            self.assertEqual(feats.shape[0], 4)
            self.assertIsNotNone(model.get_cam_target_layer())

            # Verify gradient flow
            loss = torch.nn.functional.cross_entropy(logits, y)
            loss.backward()
            grad_norm = sum(
                float(p.grad.abs().sum().item())
                for p in model.parameters()
                if p.grad is not None
            )
            self.assertGreater(grad_norm, 0.0)

        # Verify ECA cached weights on full model
        full_model = MSECAResNet()
        _ = full_model(x)
        eca_w = full_model.get_eca_weights()
        self.assertEqual(set(eca_w.keys()), {"stage1", "stage2", "stage3"})
        self.assertTrue(isinstance(full_model.stage3.eca, ECALayer))

    def test_temperature_scaling_and_selective_prediction(self) -> None:
        # Synthesize deliberately overconfident logits (high scale -> high ECE/NLL)
        rng = np.random.RandomState(42)
        n = 500
        targets = rng.randint(0, 10, size=n)
        raw_logits = rng.randn(n, 10) * 1.2
        raw_logits[np.arange(n), targets] += 2.2
        overconfident_logits = raw_logits * 4.0  # artificially sharp

        uncal_probs = softmax_numpy(overconfident_logits)
        uncal_metrics = compute_ece(uncal_probs, targets, n_bins=15)

        scaler = TemperatureScaler()
        best_t = scaler.fit(overconfident_logits, targets)
        cal_probs = scaler.predict_proba(overconfident_logits)
        cal_metrics = compute_ece(cal_probs, targets, n_bins=15)

        self.assertGreater(best_t, 1.0)
        self.assertLess(cal_metrics["nll"], uncal_metrics["nll"])
        self.assertLess(cal_metrics["ece"], uncal_metrics["ece"])

        # Top-1 predictions must remain identical after temperature scaling
        self.assertTrue(
            np.array_equal(np.argmax(uncal_probs, axis=1), np.argmax(cal_probs, axis=1))
        )

        # Selective prediction: lower coverage should yield >= accuracy on synthetic confident data
        sel = evaluate_selective_prediction(cal_probs, targets, coverages=[1.0, 0.8, 0.5])
        self.assertEqual(len(sel), 3)
        self.assertGreaterEqual(sel[-1]["selective_acc"], sel[0]["selective_acc"])

    def test_complexity_profiler(self) -> None:
        model = build_model("ms_eca_resnet", num_classes=10, width_mult=1.0)
        perf = profile_model(model, input_size=(1, 1, 28, 28), batch_size=16, runs=5, warmup=2)
        expected_keys = {
            "params",
            "macs",
            "flops",
            "model_size_mb",
            "latency_b1_ms",
            "latency_b1_std",
            "latency_b64_ms",
            "fps_b64",
        }
        self.assertEqual(set(perf.keys()), expected_keys)
        self.assertGreater(perf["params"], 10000)
        self.assertGreater(perf["macs"], 100000)
        self.assertEqual(perf["flops"], 2 * perf["macs"])
        self.assertGreater(perf["latency_b1_ms"], 0.0)
        self.assertGreater(perf["fps_b64"], 0.0)

    def test_gradcam_and_tsne(self) -> None:
        model = build_model("ms_eca_resnet", num_classes=10)
        sample = torch.randn(1, 1, 28, 28)
        with GradCAM(model, model.get_cam_target_layer()) as cam:
            heatmap = cam.generate(sample)
        self.assertEqual(heatmap.shape, (28, 28))
        self.assertGreaterEqual(float(heatmap.min()), 0.0)
        self.assertLessEqual(float(heatmap.max()), 1.0)

        x = torch.randn(40, 1, 28, 28)
        y = torch.arange(40) % 4
        loader = DataLoader(TensorDataset(x, y), batch_size=16)
        emb, lbl = extract_embeddings(model, loader, max_samples=32)
        self.assertEqual(emb.shape[0], 32)
        self.assertEqual(lbl.shape[0], 32)

        tsne_res = compute_tsne(emb, lbl, random_state=42, perplexity=8.0)
        self.assertEqual(tsne_res["coords"].shape, (32, 2))
        self.assertIsInstance(tsne_res["silhouette_score"], float)


if __name__ == "__main__":
    unittest.main()
