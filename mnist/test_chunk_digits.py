from pathlib import Path
import unittest

import numpy as np
import torch

import chunk_digits as cd
import chunk_digit_score as scoring
from chunk_digits import b, cf


class DigitPredictors(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(183)
        torch.set_num_threads(2)

    def test_sites_and_padding(self):
        grid = torch.arange(16).reshape(1, 4, 4, 1).expand(1, 4, 4, 6)+1
        above, left, y = cd.windows(grid, "neighbors")
        self.assertEqual(y[0, :, 0].tolist(), list(range(1, 17)))
        self.assertEqual(above[0, :, 0].tolist(), [0]*4+list(range(1, 13)))
        self.assertEqual(left[0, :, 0].tolist(), [0,1,2,3,0,5,6,7,0,9,10,11,0,13,14,15])
        for pair in zip(cd.windows(grid, "rows"), cf.triples(grid)):
            torch.testing.assert_close(pair[0][0], pair[1])

    def test_no_target_or_future_leak(self):
        for layout in cd.LAYOUTS:
            a = torch.randn(2, 4, 4, 6)
            old = cd.windows(a, layout)
            for i in range(old[0].size(1)):
                index = i if layout == "neighbors" else 4*(i//2)+2+i%2
                changed = a.clone()
                changed.flatten(1, 2)[:, index:] += 1
                new = cd.windows(changed, layout)
                for k in (0, 1):
                    torch.testing.assert_close(new[k][:, :i+1], old[k][:, :i+1])
                self.assertFalse(torch.equal(new[2][:, i], old[2][:, i]))

    def test_own_digit_only(self):
        x = torch.randn(27, 4, 4, 6)
        y = torch.arange(27) % 10
        for layout in cd.LAYOUTS:
            for digit in range(10):
                selected = cd.by_digit(cd.windows(x, layout), y, digit)
                expected = cd.windows(x[y == digit], layout)
                for a, d in zip(selected, expected):
                    torch.testing.assert_close(a, d.flatten(0, 1))

    def test_scoring_rules_can_disagree(self):
        # Network 2 places its modes away from zero but averages to zero.
        # Network 7 puts all its mass close to zero. All other digits are worse.
        weights = torch.zeros(10, 5, 7, 13, dtype=torch.float64)
        weights[:, :, 0, -1] = 2.
        weights[2, :, 0, -1] = torch.tensor([-1., -1., -1., 1.5, 1.5])
        weights[7, :, 0, -1] = .05
        raw = torch.zeros(3, 28, 28, dtype=torch.uint8)
        for layout in cd.LAYOUTS:
            m = dict(tables=weights, rule="likelihood", sigma=.055, layout=layout)
            self.assertEqual(cd.predict(raw, m).tolist(), [7]*3)
            self.assertEqual(cd.predict(raw, m, "error").tolist(), [2]*3)
            tied = dict(m, tables=torch.zeros_like(weights))
            self.assertEqual(cd.predict(raw, tied).tolist(), [0]*3)

    def test_likelihood_and_integrated_error(self):
        X = torch.randn(4, 4, 4, 6, dtype=torch.float64)
        a, d, y = cd.windows(X, "neighbors")
        w = torch.randn(5, 7, 13, dtype=torch.float64)*.05
        f, p = cf.predict(a, d, w)
        e = cf.integral_error(f, y.unsqueeze(-2))
        density = torch.distributions.Normal(0., .5).log_prob(torch.zeros(1)).double()
        expected = -(p * torch.exp(-e/(2*.5**2))).sum(-1).log()-6*density
        got = cd.costs((a,d,y), w, .5)
        torch.testing.assert_close(got[..., 0], expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(got[..., 1], cf.integral_error((f*p[..., None]).sum(-2), y))

    def test_replay_if_available(self):
        out = Path(__file__).parent/"run/chunk-digits"
        if not (out/"results.json").exists() or not (b.ROOT / "data/mnist.npz").exists():
            self.skipTest("Requires saved run and MNIST")
        res = b.read(out/"results.json")
        with np.load((b.ROOT / "data/mnist.npz"), allow_pickle=False) as data, np.load(out/"scores.npz") as scores:
            images = torch.as_tensor(data["x_test"])
            labels = torch.as_tensor(data["y_test"]).long()
            for layout, info in res["layouts"].items():
                key = info["seed"]
                model = torch.load(out/f"{layout}-{key}.pt", map_location="cpu", weights_only=True)
                actual = cd.scores(images, model)
                expected = torch.as_tensor(scores[f"{layout}_{key}"])
                # CPU and CUDA fit the input functions in float32. Bound the
                # accumulated score drift and require exact winning digits.
                torch.testing.assert_close(actual[..., 0], expected[..., 0], rtol=1e-5, atol=1e-3)
                torch.testing.assert_close(actual[..., 1], expected[..., 1], rtol=1e-5, atol=2e-5)
                self.assertTrue(torch.equal(actual.argmin(1), expected.argmin(1)))
                row = next(r for r in res["runs"] if r["layout"] == layout and r["seed"] == key)
                self.assertEqual(scoring.summarize(actual, labels), row["metrics"])
                for rule in cd.RULES:
                    self.assertEqual(sum(sum(line) for line in row["metrics"][rule]["confusion"]), 10000)


if __name__ == "__main__":
    unittest.main()
