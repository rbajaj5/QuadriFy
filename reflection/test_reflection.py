"""CPU regression tests for the reflection benchmark, using width 32."""
import base64
import math
import unittest

import numpy as np
import torch

from reflection import experiment as ex


WIDTH = 32
NEW = ("half", "folded", "oriented")


class ReflectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = ex.make_env("cpu")
        cls.x, cls.y = cls.env["make_dataset"](8, 10, "cross_serial")

    def test_overlay_reflection_and_equal_norm(self):
        folded = ex.overlay("folded", 21, "cpu")
        oriented = ex.overlay("oriented", 21, "cpu")
        # For each visible prefix, mirror j across its own midpoint i/2.
        for i in range(21):
            for j in range(21):
                z = (2*j - i) / i if i and j <= i else 0.
                a = torch.tensor([1., 1., -1., -1.])
                b = torch.tensor([1., -1., 1., -1.])
                torch.testing.assert_close(folded[:, i, j], abs(z)*a)
                torch.testing.assert_close(oriented[:, i, j], abs(z)*(a if z >= 0 else b))
            left = folded[:, i, :i+1]
            right = oriented[:, i, :i+1]
            torch.testing.assert_close(left.flip(-1), left)
            torch.testing.assert_close(right.flip(-1), right[[0, 2, 1, 3]])
        torch.testing.assert_close(folded.square().sum(0), oriented.square().sum(0))
        self.assertFalse(torch.equal(folded, oriented))

    @torch.no_grad()
    def test_half_power_bias_in_both_layers(self):
        t = torch.arange(21)
        slopes = torch.tensor([1/4, 1/16, 1/64, 1/256])
        base = -slopes[:, None, None] * (t[:, None] - t).abs().sqrt()
        for arm in NEW:
            with self.subTest(arm=arm):
                expected = base if arm == "half" else base + ex.overlay(arm, 21, "cpu")
                torch.testing.assert_close(ex.extra_bias(self.env, arm, 21, "cpu"), expected)
                model = ex.build(self.env, arm, WIDTH).eval()
                h = model.tok(self.x)
                for block in model.blocks:
                    h = block(h, expected)
                torch.testing.assert_close(model(self.x), model.head(model.ln(h)))

    @torch.no_grad()
    def test_no_future_token_leakage(self):
        for arm in ex.ARMS:
            model = ex.build(self.env, arm, WIDTH).eval()
            logits = model(self.x)
            for end in (1, 11, 16, 20):
                with self.subTest(arm=arm, end=end):
                    changed = self.x.clone()
                    changed[:, end:] = (changed[:, end:] + 1) % 70
                    torch.testing.assert_close(model(changed)[:, :end], logits[:, :end])

    @torch.no_grad()
    def test_prefix_independence_of_total_length(self):
        # v1 Quadrify normalizes by total length. Test the new arms here.
        for arm in NEW:
            model = ex.build(self.env, arm, WIDTH).eval()
            logits = model(self.x)
            bias = ex.extra_bias(self.env, arm, 21, "cpu")
            for end in (1, 11, 16):
                with self.subTest(arm=arm, end=end):
                    short = ex.extra_bias(self.env, arm, end, "cpu")
                    torch.testing.assert_close(short, bias[:, :end, :end])
                    torch.testing.assert_close(model(self.x[:, :end]), logits[:, :end])

    @torch.no_grad()
    def test_v1_baselines_and_rope_without_absolute_embeddings(self):
        for arm in ("alibi", "quadrify", "rope_only"):
            with self.subTest(arm=arm):
                torch.manual_seed(42)
                model = ex.build(self.env, arm, WIDTH).eval()
                torch.manual_seed(42)
                mode = "rope" if arm == "rope_only" else arm
                ref = self.env["BracketLM"](72, WIDTH, 4, 2, mode, 0.1).eval()
                if mode == "rope":
                    # Remove v1's extra absolute embedding and match shared weights.
                    ref.pos = None
                    self.assertIsNone(model.pos)
                    self.assertIsNone(model.poly_exp)
                    ref.load_state_dict(model.state_dict())
                torch.testing.assert_close(model(self.x), ref(self.x))

    def test_cross_serial_splits_and_teacher_forcing(self):
        rng = np.random.RandomState(42)
        splits = ex.prepare(self.env, 42)
        self.assertEqual(len(splits), 3)
        for (x, y), (n, d) in zip(splits, ((8000, 5), (1000, 5), (2000, 10))):
            opens = torch.from_numpy(rng.randint(0, 35, (n, d)))
            expected = torch.cat([torch.full((n, 1), 70), opens, opens+35], dim=1)
            targets = torch.full_like(expected, -100)
            targets[:, d:2*d] = opens+35
            torch.testing.assert_close(x, expected)
            torch.testing.assert_close(y, targets)

    def test_paired_initialization_and_training_rng(self):
        paths = set()
        batch = self.env["make_dataset"](8, 5, "cross_serial")
        for arm in ex.ARMS:
            with self.subTest(arm=arm):
                torch.manual_seed(42)
                model = ex.build(self.env, arm, WIDTH)
                init = ex.digest(model.parameters())
                before = ex.digest([torch.get_rng_state()])
                opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
                loss = self.env["train_epoch"](model, *batch, opt)
                self.assertTrue(math.isfinite(loss))
                after = ex.digest([torch.get_rng_state()])
                self.assertNotEqual(before, after)
                self.assertNotEqual(init, ex.digest(model.parameters()))
                paths.add((model.nparams(), init, before, after))
        self.assertEqual(len(paths), 1)

    def test_scores_only_count_closing_targets(self):
        model = ex.build(self.env, "oriented", WIDTH).eval()
        result = ex.score(model, (self.x, self.y))
        with torch.no_grad():
            pred = model(self.x).argmax(-1)[:, 10:20]
        hits = pred == self.y[:, 10:20]
        self.assertEqual(result["targets"], 80)
        self.assertEqual(result["correct"], int(hits.sum()))
        self.assertEqual(result["exact_sequences"], int(hits.all(1).sum()))
        self.assertEqual(result["by_position"], hits.sum(0).tolist())
        self.assertEqual(base64.b64decode(result["predictions"]), pred.byte().numpy().tobytes())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    @torch.no_grad()
    def test_cuda_smoke(self):
        for arm in ex.ARMS:
            with self.subTest(arm=arm):
                model = ex.build(self.env, arm, WIDTH).cuda().eval()
                logits = model(self.x.cuda())
                self.assertTrue(logits.is_cuda)
                self.assertTrue(torch.isfinite(logits).all())


if __name__ == "__main__":
    unittest.main()
