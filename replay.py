"""Check the released model against the complete MNIST test split on CPU or CUDA."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
LAB = ROOT / "output" / "chunk-accuracy"
sys.path.insert(0, str(LAB))
import candidate_check as cc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--rule", choices=["two_view", "cascade", "agreement"], default=cc.DEFAULT_RULE)
    args = parser.parse_args()
    cc.b.configure(args.device)
    archive = ROOT / "data/mnist.npz"
    report = cc.b.read(LAB / "verify" / f"{args.rule}.json")
    predictions = LAB / "verify" / f"{args.rule}.npz"
    if cc.b.digest(archive) != cc.b.CHECKSUM or cc.b.digest(predictions) != report["predictions"]:
        raise ValueError("Unexpected data or predictions. Check the files against this release.")
    model = cc.load(args.device)
    with np.load(archive, allow_pickle=False) as data, np.load(predictions, allow_pickle=False) as reference:
        x, y = data["x_test"], data["y_test"]
        np.testing.assert_array_equal(y, reference["truth"])
        answer = cc.predict(model, x, args.rule).cpu().numpy()
        np.testing.assert_array_equal(answer, reference["decision"])
        questions = (answer[:, None] == np.arange(10)).astype(int)
        questions[answer < 0] = answer[answer < 0, None]
        np.testing.assert_array_equal(questions, reference["answers"])
    correct = int((answer == y).sum())
    answered = int((answer >= 0).sum())
    wrong = answered - correct
    unknown = int((answer == cc.UNKNOWN).sum())
    ambiguous = int((answer == cc.AMBIGUOUS).sum())
    expected = report["test"] if args.rule == "agreement" else report["stages"]["overall"]
    if (correct, wrong, unknown, ambiguous) != tuple(expected[k] for k in ("correct", "wrong", "unknown", "ambiguous")):
        raise ValueError("Test totals differ from the stage report")
    print(f"Matched {len(y):,} predictions and {questions.size:,} digit queries.")
    print(f"{correct:,} correct, {wrong:,} wrong, {unknown:,} unknown, {ambiguous:,} ambiguous")
    print(f"Coverage {answered / len(y):.2%}. Accuracy among answers {correct / answered:.3%}.")


if __name__ == "__main__":
    main()
