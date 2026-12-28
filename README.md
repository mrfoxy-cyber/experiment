# Digit Lab · A digit, Ambiguous or Unknown?

[Draw a digit](https://mrfoxy-cyber.github.io/experiment/#draw) · [Inspect the test set](https://mrfoxy-cyber.github.io/experiment/#test) · [Procedure](PROCEDURE.md) · [All results and earlier rules](output/chunk-accuracy/README.md)

Three neural networks read stroke direction and curvature. Ten independent detectors check individual digits. The browser runs both stages locally. The drawing stays on the device.

**10× votes** is the default in the browser and Python. Each view compares the original digit with its strongest rival out of nine. A positive score at least ten times the rival’s score earns a Yes. For example, 80% against 8% qualifies. Each required view must pass separately.

| Leading stroke score | How to confirm the first digit |
|---|---|
| Above 99.9% | Accept immediately and skip the detectors. |
| 99% through 99.9% | Check for a 10× lead at 56 × 56. |
| 75% to below 99% | Require a 10× lead at both 28 × 28 and 56 × 56. |
| Below 75% | Return Ambiguous and skip the detectors. |

**An additional way to confirm** applies when the stroke score is strictly above 95%. If both views give the original digit a score strictly above 99%, accept it even with a close rival. A different digit cannot replace the original. If neither check succeeds, return **Ambiguous**.

See [two votes above 99%](https://mrfoxy-cyber.github.io/experiment/index.html?image=160#test), [a 10× lead in both views](https://mrfoxy-cyber.github.io/experiment/index.html?image=1737#test) and [the remaining error](https://mrfoxy-cyber.github.io/experiment/index.html?image=8408#test).

| Rule on 10,000 MNIST test images | Correct | Wrong | Ambiguous | Unknown | Coverage | Accuracy among answers |
|---|---:|---:|---:|---:|---:|---:|
| [10× votes](output/chunk-accuracy/verify/two_view.json) | 9,351 | 1 | 648 | 0 | 93.52% | 99.989% |
| [Agreement](output/chunk-accuracy/verify/agreement.json) | 7,895 | 0 | 127 | 1,978 | 78.95% | 100% |
| [99% → 99%](output/chunk-accuracy/verify/cascade.json) | 9,624 | 6 | 38 | 332 | 96.30% | 99.938% |

The default reader accepted 8,838 images directly, 318 through the 10× rule and another 196 through the two votes above 99%. Compared with the [previous rule](https://github.com/mrfoxy-cyber/experiment/blob/904eae3/docs/two_view.json), it made one fewer mistake and gave 214 fewer correct answers. The test images were reused while refining the rules. Accuracy on new handwriting may differ.

## Run locally

Open [docs/index.html](docs/index.html) in a browser after downloading this repository. The embedded weights and examples work offline. Select **Test digits** for labeled examples or **Draw a digit** for the pad. The [interactive procedure](docs/procedure.html) walks through seventeen decisions.

To replay the trained model from the repository root, use Python with PyTorch and NumPy. The recorded environment used Python 3.14.7, PyTorch 2.14.1 and NumPy 2.5.5.

```sh
python -m pip install -r requirements.txt
python replay.py
python replay.py --rule agreement
python replay.py --rule cascade
```

The CPU replay checks 10,000 decisions and 100,000 digit questions. For a CUDA installation use `python replay.py --device cuda`.

## Files

- [Training and inference](output/chunk-accuracy) contains the Python and browser implementations, tests, validation records, results and report generators.
- [Stroke checkpoints](output/chunk-accuracy/run) and [digit detectors](mnist/run/specialists) contain the trained weights.
- [Procedure and reproducibility](PROCEDURE.md) explains the training stages, thresholds, earlier experiments and test commands.
- [Default decisions](output/chunk-accuracy/verify/two_view.npz), [Agreement](output/chunk-accuracy/verify/agreement.npz) and [99% → 99%](output/chunk-accuracy/verify/cascade.npz) record the released predictions.
- [GitHub Pages](docs) contains only static files. Rebuild the viewers with `python build_site.py`.

## Dataset

[MNIST](https://keras.io/api/datasets/mnist/) by Yann LeCun and Corinna Cortes, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The [archive](data/mnist.npz) is the original [Keras download](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz). The reports arrange the test images into an atlas and enlarge individual digits. The images and their adaptations retain the same attribution and license.
