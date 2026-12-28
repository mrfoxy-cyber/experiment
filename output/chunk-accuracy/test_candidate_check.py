import unittest
from unittest.mock import patch

import numpy as np
import torch

import candidate_check as cc
import candidate_score as score
from candidate_check import b,ca


def example():
    p = torch.zeros((1,10),dtype=torch.float64)
    p[0,[4,7,9,0]] = torch.tensor([.995,.003,.0015,.0005],dtype=p.dtype)
    det = torch.full((1,2,10),.25,dtype=p.dtype)
    det[:,:,4] = .75
    return cc.Evidence(p,det)


class Rules(unittest.TestCase):
    def test_only_confirm_the_original_prediction(self):
        readings = torch.zeros(9,10,dtype=torch.float64)
        readings[:,1] = torch.tensor([.99901,.999,.99,.90,.90,.90,.90,.90,.90],dtype=readings.dtype)
        readings[:,2] = 1-readings[:,1]
        votes = torch.zeros(9,2,10,dtype=readings.dtype)
        votes[:,:,1] = .50
        votes[:,:,9] = .05
        votes[2,0,1] = 0
        votes[3,1,9] = .050001
        votes[4,:,1] = .01
        votes[4,:,2] = .99
        votes[5,1,2] = .99
        votes[6,0,1] = .01
        votes[6,0,2] = .99
        votes[7,:,1:3] = .999
        calls = []
        def detector(ids):
            calls.append(ids.tolist())
            return votes[ids]
        expected = [1,1,1,-2,-2,-2,-2,-2,1]
        self.assertEqual(cc.cascade(readings,detector,"two_view").tolist(),expected)
        self.assertEqual(calls,[[1,2],list(range(3,9))])
        ev = cc.Evidence(readings,votes)
        self.assertEqual(cc.decisions(ev)[cc.DEFAULT_RULE].tolist(),expected)
        self.assertTrue(cc.checks(ev)[4].eq(cc.AMBIGUOUS).all())

    def test_high_confidence_only_checks_the_large_view(self):
        readings = torch.zeros(8,10,dtype=torch.float64)
        readings[:,1] = torch.tensor([.989999,.99,.999,.99,.99,.99,.99,.999001],dtype=readings.dtype)
        readings[:,2] = 1-readings[:,1]
        votes = torch.zeros(8,2,10,dtype=readings.dtype)
        votes[:,:,1] = .40
        votes[:,:,9] = .04
        votes[0,0,9] = .05
        votes[2,1,9] = .039999
        votes[3,1,9] = .040001
        votes[4,1,9] = .40
        votes[5,1,9] = .41
        votes[6:,0,9] = .99
        def both(ids):
            self.assertEqual(ids.tolist(),[0])
            return votes[ids]
        def large(ids):
            self.assertEqual(ids.tolist(),[1,2,3,4,5,6])
            return votes[ids,1]
        result = cc.cascade(readings,both,"two_view",large_only=large)
        self.assertEqual(result.tolist(),[-2,1,1,-2,-2,-2,1,1])
        self.assertEqual(cc.decisions(cc.Evidence(readings,votes))["two_view"].tolist(),result.tolist())

    def test_ratio_without_absolute_floors_and_skipped_bands(self):
        readings = torch.zeros(8,10,dtype=torch.float64)
        readings[:,1] = torch.tensor([.749999,.75,.75,.899999,.899999,.90,.999,.999001],dtype=readings.dtype)
        readings[:,2] = 1-readings[:,1]
        votes = torch.zeros(8,2,10,dtype=readings.dtype)
        votes[:,:,1] = .20
        votes[:,:,9] = .02
        votes[2,1,1] = .199999
        votes[3,0,9] = .020001
        votes[4] = 0
        votes[5,:,9] = 0
        votes[6:,:,1] = 0
        calls = []
        def detector(ids):
            calls.append(ids.tolist())
            return votes[ids]
        labels = cc.cascade(readings,detector,"two_view")
        self.assertEqual(labels.tolist(),[-2,1,-2,-2,-2,1,-2,1])
        self.assertEqual(calls,[[6],[1,2,3,4,5]])

    def test_dual_confirmation_strict_cutoffs_and_selective_retry(self):
        readings = torch.zeros(9,10,dtype=torch.float64)
        readings[:,1] = torch.tensor([.95,.950001,.98,.98,.99,.999,.999,.999,.999001],dtype=readings.dtype)
        readings[:,2] = 1-readings[:,1]
        votes = torch.zeros(9,2,10,dtype=readings.dtype)
        votes[:,:,1] = .990001
        votes[:,:,9] = .999
        votes[2,0,1] = votes[3,1,1] = .99
        votes[5,0,1] = votes[6,1,1] = .99
        votes[7,1,9] = .01
        calls = []
        def detect(ids,view):
            calls.append((view,ids.tolist()))
            return votes[ids] if view is None else votes[ids,view]
        result = cc.cascade(readings,lambda ids:detect(ids,None),"two_view",
                            large_only=lambda ids:detect(ids,1),small_only=lambda ids:detect(ids,0))
        self.assertEqual(calls,[(1,[4,5,6,7]),(0,[4,5]),(None,[0,1,2,3])])
        self.assertEqual(result.tolist(),[-2,1,-2,-2,1,-2,-2,1,1])
        self.assertEqual(cc.decisions(cc.Evidence(readings,votes))["two_view"].tolist(),result.tolist())

    def test_released_predictions_never_change_digit(self):
        root = ca.HERE/"verify"
        with np.load(root/"predictions.npz") as p, np.load(root/"two_view.npz") as saved:
            ev=cc.Evidence(torch.from_numpy(p["strokes"]),torch.from_numpy(p["detectors"]))
            prediction=cc.decisions(ev)[cc.DEFAULT_RULE]
            accepted=prediction>=0
            torch.testing.assert_close(prediction[accepted], ev.strokes.argmax(1)[accepted])
            np.testing.assert_array_equal(prediction.numpy(),saved["decision"])
            np.testing.assert_array_equal(cc.checks(ev).numpy(),saved["answers"])
            best=ev.strokes.max(1).values.numpy()
            np.testing.assert_array_equal((best>=.75)&(best<=.999),saved["forwarded"])
            self.assertEqual(prediction[[3073,6011,339,4497,115]].tolist(),[-2,-2,-2,-2,-2])
            self.assertEqual(prediction[214].item(),9)
            self.assertEqual(prediction[[844,160,8,791,1822]].tolist(),[8,4,-2,5,-2])
            self.assertEqual(prediction[[542,1292,1737,1901,8408]].tolist(),[8,-2,5,-2,5])

    def test_strong_votes_count_distinct_digits_across_both_views(self):
        ev = example()
        ev.detectors[:,:,4] = .999
        self.assertEqual(cc.agreement(ev).item(),4)
        ev.detectors[0,1,2] = .949999
        self.assertEqual(cc.agreement(ev).item(),cc.UNKNOWN)
        ev.detectors[0,1,2] = .95
        self.assertEqual(cc.agreement(ev).item(),cc.AMBIGUOUS)
        self.assertTrue(cc.checks(ev,"agreement").eq(cc.AMBIGUOUS).all())
        self.assertEqual(cc.decisions(ev)["cascade"].item(),4)
        ev.strokes[0,4],ev.strokes[0,7] = .98,.018
        ev.detectors[0,1,4] = .3
        self.assertEqual(cc.decisions(ev)["cascade"].item(),cc.AMBIGUOUS)
        self.assertTrue(cc.checks(ev,"cascade").eq(cc.AMBIGUOUS).all())

    def test_agreement_vetoes_even_a_confident_leader(self):
        ev = example()
        ev.strokes[0] = 0
        ev.strokes[0,4] = 1
        ev.detectors[:,:,4] = .99
        self.assertEqual(cc.agreement(ev).item(),4)
        ev.detectors[0,1,2] = .5  # outside the stroke shortlist
        self.assertEqual(cc.agreement(ev).item(),-1)
        self.assertTrue(cc.checks(ev,"agreement").eq(-1).all())
        self.assertEqual(cc.decisions(ev)["cascade"].item(),4)
        ev.detectors[0,1,2] = .499
        ev.detectors[0,0,4] = .98999
        self.assertEqual(cc.agreement(ev).item(),-1)
        ev.detectors[:,:,4] = 1
        ev.strokes[0,4],ev.strokes[0,7] = .98999,.01001
        self.assertEqual(cc.agreement(ev).item(),-1)
        ev.strokes[0,4],ev.strokes[0,7] = .99,.01
        self.assertEqual(cc.agreement(ev).item(),4)

    def test_exact_cutoff_and_referral(self):
        ev = example()
        scores = ev.strokes.repeat(4,1)
        scores[:,4] = torch.tensor([.99,.98999,.60,.85],dtype=scores.dtype)
        scores[:,7] = 1-scores[:,4]-scores[:,9]-scores[:,0]
        votes = ev.detectors.repeat(4,1,1)
        votes[1:,:,7] = .99
        votes[2,0,7] = .98999
        votes[3,1,4] = .99
        calls = []
        def detector(ids):
            calls.append(ids.tolist())
            return votes[ids]
        self.assertEqual(cc.cascade(scores,detector).tolist(),[4,7,-1,-2])
        self.assertEqual(cc.cascade(scores[:1],detector).tolist(),[4])
        self.assertEqual(calls,[[1,2,3]])
        combined = cc.Evidence(scores,votes)
        self.assertEqual(cc.check(combined,7,"cascade").tolist(),[0,1,-1,-2])
        self.assertTrue(cc.checks(combined,"cascade")[2].eq(-1).all())

    def test_disagree_or_outside_four(self):
        ev = example()
        ev.strokes[0,4],ev.strokes[0,7] = .55,.448
        ev.detectors[:,:,2] = 1
        self.assertEqual(cc.decisions(ev)["cascade"].item(),-1)
        ev.detectors[0,0,4] = .99
        ev.detectors[0,1,7] = .99
        self.assertEqual(cc.decisions(ev)["cascade"].item(),cc.AMBIGUOUS)

    def test_strict_boundaries(self):
        ev = example()
        self.assertEqual(cc.check(ev,4,"strict").item(),cc.YES)
        self.assertEqual(cc.check(ev,7,"strict").item(),cc.NO)
        ev.detectors[0,1,7] = .251
        self.assertEqual(cc.check(ev,4,"strict").item(),cc.UNKNOWN)
        self.assertEqual(cc.check(ev,7,"strict").item(),cc.UNKNOWN)
        self.assertEqual(cc.check(ev,0,"strict").item(),cc.UNKNOWN)
        self.assertEqual(cc.check(ev,1,"strict").item(),cc.NO)
        ev.detectors[0,1,1] = .251
        self.assertEqual(cc.check(ev,1,"strict").item(),cc.UNKNOWN)

    def test_keep_original_decision(self):
        ev = example()
        ev.strokes[0] = 0
        ev.strokes[0,6] = .999
        ev.strokes[0,3] = .001
        ev.detectors.fill_(.7)
        self.assertEqual(cc.check(ev,6).item(),cc.AMBIGUOUS)
        ev.strokes[0,6],ev.strokes[0,3] = .99901,.00099
        self.assertEqual(cc.check(ev,6).item(),cc.YES)

    def test_both_views_and_unique_support(self):
        ev = example()
        ev.detectors[0,1] = .05
        ev.detectors[0,1,4] = .75
        ev.detectors[0,0,9] = .5
        # A change in the small view cannot affect the high confidence band.
        self.assertEqual(cc.decisions(ev)["two_view"].item(),4)
        self.assertTrue(all(int(a)==-1 for k,a in cc.decisions(ev).items() if k not in ("cascade","two_view")))
        ev.detectors[0,0,4] = .1
        self.assertEqual(cc.decisions(ev)["two_view"].item(),4)
        self.assertEqual(cc.decisions(ev)["override"].item(),-1)
        ev.detectors[0,1,4] = .1
        ev.detectors[0,1,9] = .9
        self.assertEqual(cc.decisions(ev)["two_view"].item(),cc.AMBIGUOUS)
        self.assertEqual(cc.decisions(ev)["override"].item(),9)
        self.assertEqual(cc.check(ev,9,"strict").item(),cc.UNKNOWN)

    def test_invalid_queries(self):
        for digit in (-1,10,True,2.1,[2,3],[[3]]):
            with self.assertRaises(ValueError):
                cc.check(example(),digit)

    def test_saved_questions(self):
        root = ca.HERE/"verify"
        with np.load(root/"predictions.npz") as p:
            ev=cc.Evidence(torch.from_numpy(p["strokes"]), torch.from_numpy(p["detectors"]))
            y=torch.from_numpy(p["truth"])
            self.assertEqual(score.summarize(ev,y),b.read(root/"results.json")["rows"])
            answers = cc.checks(ev,"cascade")
            for d in range(10):
                torch.testing.assert_close(cc.check(ev,d,"cascade"),answers[:,d])
            truth = torch.arange(10)[None,:]==y[:,None]
            report = b.read(root/"cascade.json")
            self.assertEqual(score.stages(ev,y),report["stages"])
            self.assertEqual(b.digest(root/"cascade.npz"),report["predictions"])
            with np.load(root/"cascade.npz") as saved:
                np.testing.assert_array_equal(saved["decision"],cc.decisions(ev)["cascade"].numpy())
                np.testing.assert_array_equal(saved["answers"],answers.numpy())
                np.testing.assert_array_equal(saved["forwarded"],ev.strokes.max(1).values.numpy()<.99)
            counts = report["counts"]
            self.assertEqual(int(((answers==1)&~truth).sum()),counts["false_yes"])
            self.assertEqual(int(((answers==0)&truth).sum()),counts["false_no"])
            self.assertEqual(int((answers==-1).sum()),counts["unknown"])
            self.assertEqual(int((answers==cc.AMBIGUOUS).sum()),counts["ambiguous"])
            self.assertEqual(int((answers==1).sum()),counts["yes"])
            self.assertEqual(int((answers==0).sum()),counts["no"])
            self.assertTrue((answers==1).sum(1).le(1).all())

    def test_live_batch_and_blank_frame(self):
        model = cc.load()
        with np.load((b.ROOT / "data/mnist.npz")) as ar:
            x = ar["x_test"][[6,6576,8408,1901]]
        pixels = np.concatenate((x,np.zeros_like(x[:1])))
        self.assertEqual(cc.predict(model,pixels,"strict").tolist(),[4,-1,-1,-1,-1])
        self.assertEqual(cc.is_digit(model,pixels,[4,0,8,4,0],"strict").tolist(),[1,0,-1,-1,-1])
        self.assertEqual(cc.predict(model,pixels,"cascade").tolist(),[4,-2,5,-1,-1])
        self.assertEqual(cc.is_digit(model,pixels,[4,0,8,4,0],"cascade").tolist(),[1,-2,0,-1,-1])
        self.assertEqual(cc.is_digit(model,pixels,7,"cascade").tolist()[:2],[0,-2])
        with patch.object(cc.native,"grid",wraps=cc.native.grid) as grid:
            self.assertEqual(cc.predict(model,pixels).tolist(),[4,-2,5,-2,-2])
        self.assertCountEqual([tuple(call.args[0].shape) for call in grid.call_args_list],
                              [(2,56,56),(1,28,28),(1,56,56)])
        self.assertEqual(cc.is_digit(model,pixels,7).tolist(),[0,-2,0,-2,-2])


if __name__=="__main__":
    b.configure("cpu")
    unittest.main()
