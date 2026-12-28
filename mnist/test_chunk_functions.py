import math
from pathlib import Path
import unittest

import numpy as np
import torch

import chunk_functions as cf
import chunk_train as train
import chunk_score as score


class ChunkTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(183)
        torch.set_num_threads(1)

    def test_exact_quadratic_recovery_and_pixel_centers(self):
        z = torch.randn(4, 3, 6, dtype=torch.float64)
        self.assertEqual(cf.render(z).shape, (4, 3, 7, 7))
        torch.testing.assert_close(cf.fit(cf.render(z)), z)
        x = torch.tensor([0., 1., 0., 0., 0., 0.])
        self.assertAlmostEqual(float(cf.render(x)[6, 0]), .5/7)
        self.assertAlmostEqual(float(cf.render(x)[0, 6]), 6.5/7)
        with self.assertRaises(ValueError):
            cf.fit(torch.rand(6, 7))
        with self.assertRaises(ValueError):
            cf.chunks(torch.rand(1, 28, 28))

    def test_triples_keep_rows_separate_and_only_use_context(self):
        pixels = torch.arange(16, dtype=torch.uint8).reshape(1, 4, 4)
        pixels = pixels.repeat_interleave(7, 1).repeat_interleave(7, 2)
        a, b, y = cf.triples(cf.chunks(pixels))
        for i, t in enumerate((a, b, y)):
            torch.testing.assert_close(t[:, 0]*255, torch.tensor([0,1,4,5,8,9,12,13]).float()+i)
        pixels[:, :7, 14:] = 255
        u, v, w = cf.triples(cf.chunks(pixels))
        self.assertTrue(torch.equal(a[0], u[0]) and torch.equal(b[0], v[0]))
        self.assertFalse(torch.equal(y[0], w[0]))

    def test_integral_matches_gauss_quadrature(self):
        # The three-point rule integrates the squared polynomial exactly.
        d = math.sqrt(.6)/2
        t = torch.tensor([.5-d, .5, .5+d], dtype=torch.float64)
        weights = torch.tensor([5, 8, 5], dtype=t.dtype)/18
        y, x = torch.meshgrid(t, t, indexing="ij")
        a, b = torch.randn(2, 20, 6, dtype=t.dtype)
        c = (a-b).T[:, :, None, None]
        value = c[0] + c[1]*x + c[2]*y + c[3]*x*x + c[4]*x*y + c[5]*y*y
        actual = (value.square() * weights[:, None] * weights).sum((1, 2))
        torch.testing.assert_close(cf.integral_error(a, b), actual)

    def test_literal_continuation_table_and_probability(self):
        w = torch.zeros(2, 7, 13, dtype=torch.float64)
        w[0, :6, 6:12] = torch.eye(6)
        w[0, 0, [7, 9]] = 1
        w[0, 1, 9] = 2
        w[0, 2, 10] = 1
        w[0, -1, 6:] = torch.tensor([4, 4, 2, 4, 2, 1, -2])
        a, b = torch.randn(2, 6, dtype=w.dtype)
        f, p = cf.predict(a, b, w)
        x, y = .37, .88
        def value(c, x, y):
            return sum(c[k]*x**i*y**j for k,(i,j) in enumerate(cf.POWERS))
        torch.testing.assert_close(value(f[0], x, y), value(b, 1+x, y))
        torch.testing.assert_close(p[0], (4*value(b, 1, .5)-2).sigmoid())
        self.assertAlmostEqual(float(p.sum()), 1)

    def test_training_and_export_agree_and_both_heads_learn(self):
        data = tuple(torch.randn(40, 6) for _ in range(3))
        mapping = train.input_map(data)
        batch = train.prepare(data, mapping)
        net = cf.Predictors()
        self.assertEqual(net.tables.shape, (5, 7, 13))
        self.assertEqual(net.tables.numel(), 5*91)
        loss = train.loss(net, batch, .07)
        loss.backward()
        grad = net.tables.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertTrue((grad.abs().sum(-1) > 0).all())
        out, logits = net(*batch[:, :12].split(6, 1))
        surfaces, prob = cf.predict(*data[:2], net.export(mapping))
        torch.testing.assert_close(surfaces @ cf.L, out.double(), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(prob, logits.softmax(-1).double())
        errors = cf.integral_error(surfaces, data[2][:, None])
        nll = -cf.log_joint(prob.log(), errors, .07).logsumexp(1).mean()
        torch.testing.assert_close(nll, loss.double(), atol=1e-5, rtol=1e-5)

    def test_posterior_rewards_accuracy_and_respects_priors(self):
        z = torch.tensor([1., 0.])
        e = torch.tensor([1., 0.])
        self.assertLess(float(cf.log_joint(z, e, .07).softmax(0)[0]), .01)
        torch.testing.assert_close(cf.log_joint(z, e*0, .07).softmax(0), z.softmax(0))
        with self.assertRaises(ValueError):
            cf.log_joint(z, e, 0)

    def test_replay_if_available(self):
        out = Path(__file__).parent / "run/chunk-functions"
        if not (out/"results.json").exists() or not (train.b.ROOT / "data/mnist.npz").exists():
            self.skipTest("Saved experiment and MNIST needed")
        _, selected, baseline = score.load_selected(out, (train.b.ROOT / "data/mnist.npz"))
        results = train.b.read(out/"results.json")
        with np.load((train.b.ROOT / "data/mnist.npz"), allow_pickle=False) as data:
            features = cf.triples(cf.chunks(torch.as_tensor(data["x_test"])))
        replay, _ = score.evaluate(features, selected, baseline)
        expected = next(r for r in results["rows"] if r["seed"] == selected["seed"])
        self.assertEqual(replay["all"]["count"], 80000)
        for group in ("all", "ink"):
            for name, value in replay[group]["rmse"].items():
                self.assertAlmostEqual(value, expected[group]["rmse"][name], places=5)
            self.assertAlmostEqual(replay[group]["nll"], expected[group]["nll"], places=5)


if __name__ == "__main__":
    unittest.main()
