from pathlib import Path
import math
import unittest

import numpy as np
import torch

import chunk_direction_train as train
import chunk_directions as dirs
from chunk_direction_score import paired
from chunk_digits import b, cf, training


class DirectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(183)
        torch.set_num_threads(2)

    def test_exact_baseline_and_no_target_input(self):
        x = torch.randn(3, 4, 4, 6)
        for actual, old in zip(dirs.windows(x, "above_left"), dirs.cd.windows(x, "neighbors")):
            torch.testing.assert_close(actual, old)
        for d in dirs.DIRECTIONS:
            a, b1, y = dirs.windows(x, d)
            torch.testing.assert_close(y, x.flatten(1,2))
            for i in range(16):
                altered = x.clone()
                altered.flatten(1,2)[:,i] += 5
                c, d1, _ = dirs.windows(altered, d)
                self.assertTrue(torch.equal(a[:,i], c[:,i]) and torch.equal(b1[:,i], d1[:,i]))

    def test_boundary_and_alignment(self):
        self.assertEqual(dirs.indices("above_right")[5], [1,6])
        self.assertEqual(dirs.indices("below_left")[5], [9,4])
        self.assertEqual(dirs.indices("below_right")[15], [16,16])
        self.assertEqual(dirs.indices("above")[5], [16,1])
        self.assertEqual(dirs.indices("below")[5], [13,9])
        self.assertEqual(dirs.indices("right")[5], [7,6])
        self.assertEqual(dirs.indices("left")[5], [16,4])
        for i in range(16):
            for d in ("right","left"):
                for j in dirs.indices(d)[i]:
                    self.assertTrue(j==16 or j//4==i//4)
            for d in ("above","below"):
                for j in dirs.indices(d)[i]:
                    self.assertTrue(j==16 or j%4==i%4)
        with self.assertRaises(ValueError):
            dirs.indices("diagonal")

    def test_independent_directional_loss_and_gradients(self):
        sample = torch.randn(3, 81, 18)
        nets = [cf.Predictors() for _ in sample]
        tables = torch.stack([n.tables.detach() for n in nets]).requires_grad_()
        loss = train.parallel_losses(tables, sample)
        loss.sum().backward()
        for i, net in enumerate(nets):
            direct = training.loss(net, sample[i], dirs.cd.SIGMA)
            direct.backward()
            torch.testing.assert_close(direct, loss[i])
            torch.testing.assert_close(net.tables.grad, tables.grad[i], rtol=2e-5, atol=2e-5)

    def test_density_matches_original_per_site(self):
        x = torch.randn(4,4,4,6)
        tables = torch.randn(10,5,7,13,dtype=torch.float64)*.1
        for direction in dirs.DIRECTIONS:
            features = dirs.windows(x, direction)
            actual = dirs.log_density(x,direction,tables)
            for i,w in enumerate(tables):
                torch.testing.assert_close(actual[:,i], -dirs.cd.costs(features,w)[...,0])

    def test_pool_per_chunk_before_scoring(self):
        p = torch.tensor([[.9,.1],[.1,.9],[.7,.3],[.3,.7]],dtype=torch.float64)
        geometric = dirs.combine(p.log(), "geometric")
        mixture = dirs.combine(p.log(), "arithmetic")
        torch.testing.assert_close(geometric.exp(), p.prod(0).pow(.25))
        torch.testing.assert_close(mixture.exp(), p.mean(0))
        self.assertAlmostEqual(float(mixture.sum()), math.log(.25))
        self.assertNotAlmostEqual(float(mixture.sum()), float(p.prod(1).mean().log()))
        for mode in dirs.POOLS:
            self.assertTrue(torch.isfinite(dirs.combine(p.log()-10000, mode)).all())
        with self.assertRaises(ValueError):
            dirs.combine(p, "unknown")

    def test_paired_difference(self):
        new = torch.eye(4)[[0,1,2,0]]
        old = torch.eye(4)[[1,0,2,3]]
        change = paired(new, old, torch.arange(4))
        self.assertEqual((change["fixed"],change["lost"],change["change_pp"]), (2,1,25))

    def test_saved_models_if_present(self):
        out = Path(__file__).parent/"run/chunk-directions"
        if not (out/"results.json").exists() or not (b.ROOT / "data/mnist.npz").exists():
            self.skipTest("Requires saved run and MNIST")
        with np.load((b.ROOT / "data/mnist.npz"), allow_pickle=False) as data, np.load(out/"scores.npz") as saved:
            images = torch.as_tensor(data["x_test"])
            for group in dirs.GROUPS:
                model = torch.load(out/f"{group}.pt", map_location="cpu", weights_only=True)
                self.assertEqual(model["tables"].numel(),18200)
                self.assertEqual(model["directions"],dirs.GROUPS[group])
                for mode in dirs.POOLS:
                    values = dirs.scores(images, model, mode)
                    expected = torch.as_tensor(saved[f"{model['seed']}_{group}_{mode}"])
                    torch.testing.assert_close(values, expected, rtol=1e-5, atol=1e-3)
                    self.assertTrue(torch.equal(values.argmax(1),expected.argmax(1)))
                self.assertTrue(torch.equal(dirs.predict(images[:3], model),
                    torch.as_tensor(saved[f"{model['seed']}_{group}_{model['pool']}"][:3]).argmax(1)))


if __name__ == "__main__":
    unittest.main()
