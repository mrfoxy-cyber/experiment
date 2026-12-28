from pathlib import Path
import unittest

import numpy as np
import torch

import chunk_chooser as cc
import chunk_chooser_train as train
from chunk_chooser_score import outcomes
from chunk_chooser import b, cf, dirs


class ChooserTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(183)
        torch.set_num_threads(2)

    def test_exact_frozen_shortlist_and_directional_features(self):
        grid = torch.randn(4,4,4,6)
        logs = torch.randn(4,4,10,16,dtype=torch.float64)
        logs[:,0] = 0
        x = cc.shortlist(grid,logs)
        self.assertEqual(x.pair[0].tolist(),[0,1])
        for i in range(len(grid)):
            score = logs[:,i].sum((0,2))/4
            a,d = score.argsort(descending=True, stable=True)[:2]
            self.assertEqual(x.pair[i].tolist(), [int(a),int(d)])
            diff = logs[:,i,a] - logs[:,i,d]
            torch.testing.assert_close(x.gap[i,:64].double().sinh(),diff.flatten(),atol=1e-6,rtol=1e-6)
            torch.testing.assert_close(x.gap[i,64:].double().sinh(),diff.sum(1)/8,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(x.shape, (grid.double()@cf.L).flatten(1).float())

    def test_pair_symmetry_and_two_readouts_only(self):
        net = cc.Chooser().eval()
        pair = torch.tensor([[2,8],[4,2],[8,4]])
        x = cc.Inputs(torch.randn(3,96), pair, torch.randn(3,68))
        with torch.no_grad():
            net.evidence.weight.normal_()
        scores = net(x)
        swapped = cc.Inputs(x.shape,pair.flip(1),-x.gap)
        torch.testing.assert_close(net(swapped),-scores)
        self.assertTrue(torch.equal(cc.decide(pair,scores),cc.decide(swapped.pair,net(swapped))))
        scores.square().sum().backward()
        used = net.readout.weight.grad.abs().sum(1).nonzero().flatten().tolist()
        self.assertEqual(used,[2,4,8])
        self.assertTrue(torch.equal(cc.decide(pair,torch.zeros(3)),pair[:,0]))

    def test_outside_pair_stays_in_denominator(self):
        pair = torch.tensor([[0,1],[0,2],[0,3],[2,4],[4,5],[6,7]])
        y = torch.tensor([0,2,3,7,4,1])
        x = cc.Inputs(torch.zeros(6,96),pair,torch.zeros(6,68))
        eligible, target = cc.trainable(x,y)
        self.assertEqual(eligible.pair.tolist(),pair[[0,1,2,4]].tolist())
        self.assertEqual(target.tolist(),[0,1,1,0])
        m = outcomes(pair,torch.tensor([0,2,0,4,5,6]),y)
        self.assertEqual([m[k] for k in ("count","before","second","reachable","correct")],[6,2,2,4,2])
        self.assertEqual([m[k] for k in ("switches","fixed","lost","outside_switches")],[3,1,1,1])
        with self.assertRaises(ValueError):
            outcomes(pair,y,y)

    def test_epoch_and_run_selection(self):
        rows = [dict(epoch=e,correct=c,loss=loss) for e,c,loss in
                [(1,81,.1),(2,82,.2),(3,82,.1),(4,82,.1)]]
        self.assertEqual(max(rows,key=train.rank)["epoch"],3)
        self.assertEqual(train.choose([dict(selected=r,file=str(r["epoch"])) for r in rows]),"3")

    def test_batched_predictions_use_same_two_candidates(self):
        images = torch.randint(0,256,(12,28,28),dtype=torch.uint8)
        m = dict(first=dict(directions=dirs.CORNERS, pool="geometric", sigma=.055,
                           tables=.01*torch.randn(4,10,5,7,13,dtype=torch.float64)),
                 chooser=cc.Chooser().state_dict())
        expected = dirs.scores(images,m["first"]).argsort(1,descending=True)[:,:2]
        detail = cc.predict(images,m,details=True)
        self.assertTrue(torch.equal(detail["pair"],expected))
        self.assertTrue((detail["prediction"][:,None] == expected).any(1).all())
        self.assertTrue(torch.equal(detail["prediction"],torch.cat([cc.predict(x,m) for x in images.split(4)])))
        with self.assertRaises(ValueError):
            cc.predict(images.float(),m)

    def test_replay_if_available(self):
        out = Path(__file__).parent/"run/chunk-chooser"
        if not (out/"results.json").exists() or not (b.ROOT / "data/mnist.npz").exists():
            self.skipTest("Requires saved run and MNIST")
        report = b.read(out/"results.json")
        model = torch.load(out/"chooser.pt",map_location="cpu",weights_only=True)
        self.assertTrue(torch.equal(cc.original()["tables"],model["first"]["tables"]))
        with np.load((b.ROOT / "data/mnist.npz"),allow_pickle=False) as data, np.load(out/"predictions.npz") as reference:
            images = torch.as_tensor(data["x_test"])
            y = torch.as_tensor(data["y_test"]).long()
            replay = cc.predict(images,model,details=True)
            for key in ("pair","prediction"):
                np.testing.assert_array_equal(replay[key].numpy(),reference[key])
            for key in ("shape","evidence"):
                np.testing.assert_allclose(replay[key].numpy(),reference[key],atol=.001,rtol=1e-5)
        self.assertEqual(report["metrics"],outcomes(replay["pair"],replay["prediction"],y))


if __name__ == "__main__":
    unittest.main()
