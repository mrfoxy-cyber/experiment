import unittest

import numpy as np
import torch

import chunk_unknown as u
from chunk_unknown import b, ca


class Decisions(unittest.TestCase):
    def test_exact_threshold_and_output_names(self):
        x = torch.zeros(3,10,dtype=torch.float64)
        x[:,2] = torch.tensor([.9989,.999,.9991],dtype=x.dtype)
        x[:,6] = 1-x[:,2]
        result, score = u.decide(x)
        self.assertEqual(u.labels(result), ["Unknown","2","2"])
        torch.testing.assert_close(score, x[:,2])
        self.assertEqual(u.decide(x,0)[0].tolist(), [2,2,2])

    def test_no_answers_is_not_perfect(self):
        row = u.counts(torch.tensor([-1,-1]),torch.tensor([5,2]))
        self.assertIsNone(row["accuracy"])
        self.assertEqual(row["coverage"],0)
        self.assertEqual(row["unknown"],2)

    def test_invalid_cutoffs_and_scores(self):
        x = torch.full((2,10),.1)
        for value in (99.9,-1,float("nan")):
            with self.assertRaises(ValueError):
                u.decide(x,value)
        for bad in (x[:,:9],x*2,x*float("nan")):
            with self.assertRaises(ValueError):
                u.decide(bad)


class SavedModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = u.load()

    def test_flat_frames_and_invalid_input(self):
        for n in (0,128,255):
            image = torch.full((1,28,28), n, dtype=torch.uint8)
            self.assertEqual(u.predict(self.model,image)[0].item(), u.UNKNOWN)
        for batch in (image[0],image[:0],image.float(),image[:,:27]):
            with self.assertRaises(ValueError):
                u.predict(self.model,batch)

    def test_original_heads(self):
        with np.load((b.ROOT / "data/mnist.npz"),allow_pickle=False) as data:
            x = data["x_train"][:40]
        probs = torch.stack([ca.logits(ca.restore(u.SOURCE/f"strokes-{seed}.pt"),
                                       torch.from_numpy(x).float()/255).double().softmax(-1)
                             for seed in b.SEEDS])
        torch.testing.assert_close(u.scores(self.model,x),probs.mean(0))

    def test_cpu_replay(self):
        out = ca.HERE/"unknown"
        result = b.read(out/"results.json")
        self.assertEqual(b.digest(out/"predictions.npz"),result["predictions"])
        self.assertEqual(b.digest(out/"validation.json"),result["validation"])
        self.assertEqual(u.validate(self.model,(b.ROOT / "data/mnist.npz"))["rows"],b.read(out/"validation.json")["rows"])
        with np.load((b.ROOT / "data/mnist.npz"),allow_pickle=False) as data, np.load(out/"predictions.npz") as p:
            truth = torch.from_numpy(data["y_test"])
            probs = u.scores(self.model,data["x_test"])
            self.assertEqual(u.summarize(probs,truth),result["rows"])
            np.testing.assert_array_equal(p["truth"],truth.numpy())
            np.testing.assert_array_equal(p["decision"],u.decide(probs)[0].numpy())
            for c in u.CUTOFFS:
                decisions,_ = u.decide(probs,c)
                np.testing.assert_array_equal(decisions.numpy(),
                                              np.where(p["score"]>=c,p["guess"],u.UNKNOWN))


if __name__ == "__main__":
    b.configure("cpu")
    unittest.main()
