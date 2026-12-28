# Digit Lab · A handwritten digit or Unknown?

[Draw a digit](https://mrfoxy-cyber.github.io/experiment/#draw) · [Inspect the test set](https://mrfoxy-cyber.github.io/experiment/#test) · [Procedure](PROCEDURE.md) · [All results and earlier rules](output/chunk-accuracy/README.md)

Three neural networks read stroke direction and curvature. Ten independent detectors check individual digits. The browser runs both stages locally. The drawing stays on the device.

**Agreement** opens by default on the drawing page. The same digit must reach 99% from the stroke readers and at both detector sizes. A different digit reaching 50% in either view triggers **Unknown**. The original **99% → 99%** option only sends uncertain stroke readings to the detectors.

| Rule on 10,000 MNIST test images | Correct | Wrong | Unknown | Coverage | Accuracy among answers |
|---|---:|---:|---:|---:|---:|
| [Agreement](output/chunk-accuracy/verify/agreement.json) | 7,895 | 0 | 2,105 | 78.95% | 100% |
| [99% → 99%](output/chunk-accuracy/verify/cascade.json) | 9,631 | 8 | 361 | 96.39% | 99.917% |

Agreement withheld 1,744 more answers, including all eight errors. The test set contains labeled digits and has appeared in earlier experiments. Zero observed mistakes among the accepted digits gives no guarantee for new handwriting or unrelated symbols.

## Run locally

Open [docs/index.html](docs/index.html) in a browser after downloading this repository. The embedded weights and examples work offline. Select **Test digits** for labeled examples or **Draw a digit** for the pad. The [interactive procedure](docs/procedure.html) walks through a recovery, an abstention and an error.

To replay the trained model from the repository root, use Python with PyTorch and NumPy. The recorded environment used Python 3.14.7, PyTorch 2.14.1 and NumPy 2.5.5.

```sh
python -m pip install -r requirements.txt
python replay.py
python replay.py --rule agreement
```

The CPU replay checks 10,000 decisions and 100,000 digit questions. For a CUDA installation use `python replay.py --device cuda`.

## Files

- [Training and inference](output/chunk-accuracy) contains the Python and browser implementations, tests, validation records, results and report generators.
- [Stroke checkpoints](output/chunk-accuracy/run) and [digit detectors](mnist/run/specialists) contain the trained weights.
- [Procedure and reproducibility](PROCEDURE.md) explains the training stages, thresholds, earlier experiments and test commands.
- [Agreement decisions](output/chunk-accuracy/verify/agreement.npz) and [99% → 99% decisions](output/chunk-accuracy/verify/cascade.npz) record the released predictions.
- [GitHub Pages](docs) contains only static files. Rebuild the viewers with `python build_site.py`.

## Dataset

[MNIST](https://keras.io/api/datasets/mnist/) by Yann LeCun and Corinna Cortes, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The [archive](data/mnist.npz) is the original [Keras download](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz). The reports arrange the test images into an atlas and enlarge individual digits. The images and their adaptations retain the same attribution and license.
