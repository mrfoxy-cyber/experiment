import unittest

import numpy as np
import torch

import chunk_accuracy as ex
from chunk_accuracy import b, cf
from score import paired


class Quadratics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(183)
        self.images = torch.randint(0, 256, (5,28,28), dtype=torch.uint8)
        self.x = self.images.float()/255

    def test_tiles_reuse_original_surfaces(self):
        expected = (cf.chunks(self.images).double() @ cf.L).flatten(1).float()
        torch.testing.assert_close(ex.Measure("tiles")(self.x), expected, atol=2e-6, rtol=0)

    def test_overlap_includes_first_and_last_patches(self):
        values = ex.Measure("overlap")(self.x).reshape(-1,8,8,6)
        for i,j in [(0,0), (3,1), (7,7)]:
            patch = self.x[:,3*i:3*i+7,3*j:3*j+7].double()
            torch.testing.assert_close(values[:,i,j], (cf.fit(patch) @ cf.L).float())

    def test_derivatives_at_center(self):
        coeff = torch.tensor([0.,1.,2.,3.,4.,5.], dtype=torch.float64)
        projected = (coeff @ ex.directions()).float()
        torch.testing.assert_close(projected[[0,2,4,6]], torch.tensor([6.,9.,-6.,-9.]))
        torch.testing.assert_close(projected[8:12], torch.tensor([6.,12.,10.,4.]))
        torch.testing.assert_close(projected[12:], -projected[8:12])

    def test_stroke_direction_on_horizontal_ramp(self):
        x = torch.arange(28).expand(1,28,28)/28
        out = ex.Measure("strokes")(x).view(16,7,7)
        torch.testing.assert_close(out[0], torch.full((7,7), .5))
        # Both diagonals facing right also see the positive slope.
        torch.testing.assert_close(out[[1,7]], out[[0,0]] * 2**(-.75))
        self.assertLess(float(out[2:7].abs().max()), .002)
        self.assertLess(float(out[8:].abs().max()), .002)
        self.assertEqual(int(ex.Measure("strokes")(x*0).count_nonzero()), 0)

    def test_all_ten_digits_available(self):
        for method in ex.METHODS:
            measure = ex.Measure(method)
            self.assertFalse(list(measure.parameters()))
            net = torch.nn.Sequential(measure, ex.classifier(method)).eval()
            self.assertEqual(net(self.x).shape, (5,10))
            torch.testing.assert_close(net(self.x)[:1], net(self.x[:1]))
            with self.assertRaises(ValueError):
                ex.predict(net, self.x)

    def test_paired_statistics_preserve_images(self):
        y = np.array([3,5,6])
        a = np.array([[3,5,9],[3,0,9]])
        z = np.array([[3,0,6],[1,0,6]])
        result = paired(a,z,y)
        self.assertEqual(result["fixed"], [1,1])
        self.assertEqual(result["lost"], [1,1])
        self.assertEqual(result["change_pp"], 0)
        repeated = paired(np.tile(a,(2,1)), np.tile(z,(2,1)), y)
        self.assertEqual(repeated["paired_95_pp"], result["paired_95_pp"])


class SavedPredictions(unittest.TestCase):
    @unittest.skipUnless((ex.HERE/"run/results.json").exists(), "No completed run")
    def test_replay_on_cpu(self):
        out = ex.HERE/"run"
        result = b.read(out/"results.json")
        self.assertEqual(result["predictions"], b.digest(out/"predictions.npz"))
        with np.load((b.ROOT / "data/mnist.npz"), allow_pickle=False) as data:
            images, truth = data["x_test"], data["y_test"]
        with np.load(out/"predictions.npz", allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["truth"], truth)
            for name, row in result["methods"].items():
                for i, seed in enumerate(result["seeds"]):
                    model = ex.restore(out/f"{name}-{seed}.pt")
                    guesses = ex.predict(model, images).numpy()
                    np.testing.assert_array_equal(guesses, saved[name][i])
                    self.assertEqual(int((guesses == truth).sum()), row["correct"][i])


if __name__ == "__main__":
    b.configure("cpu")
    unittest.main()
