# Digit Lab · A digit, Ambiguous or Unknown?

[Draw a digit](https://mrfoxy-cyber.github.io/experiment/#draw) · [Inspect the test set](https://mrfoxy-cyber.github.io/experiment/#test) · [Procedure](PROCEDURE.md) · [All results and earlier rules](output/chunk-accuracy/README.md)

Three neural networks read stroke direction and curvature. Ten independent detectors check individual digits. The browser runs both stages locally. The drawing stays on the device.

**99.9% + votes** is the default in the browser and Python. The stroke reader proposes a digit. At 99.9% or higher, that digit is accepted immediately. Otherwise both detector views must score the original digit above 50% and every other digit below 25%. A rival at exactly 25% gives **Unknown**. The second stage can never substitute a different digit.

See [image 3073](https://mrfoxy-cyber.github.io/experiment/index.html?image=3073#test) and [image 6011](https://mrfoxy-cyber.github.io/experiment/index.html?image=6011#test). In both, the detectors strongly support a rival. Keeping both Unknown avoids an error on one image and withholds a correct alternative on the other.

| Rule on 10,000 MNIST test images | Correct | Wrong | Ambiguous | Unknown | Coverage | Accuracy among answers |
|---|---:|---:|---:|---:|---:|---:|
| [99.9% + votes](output/chunk-accuracy/verify/two_view.json) | 9,270 | 4 | 0 | 726 | 92.74% | 99.957% |
| [Agreement](output/chunk-accuracy/verify/agreement.json) | 7,895 | 0 | 127 | 1,978 | 78.95% | 100% |
| [99% → 99%](output/chunk-accuracy/verify/cascade.json) | 9,624 | 6 | 38 | 332 | 96.30% | 99.938% |

The default reader answered 8,838 images directly and confirmed another 436. Compared with the [previous 5% limit](https://github.com/mrfoxy-cyber/experiment/blob/443e30e/docs/two_view.json), it answered 301 more images, including 297 correct digits and four errors. The test images were reused while refining the rules. Accuracy on new handwriting may differ.

The earlier Agreement and 99% → 99% comparisons use Ambiguous for two or more distinct detectors reaching 95%. The default reader returns Unknown for those conflicts when the detectors run.

## Run locally

Open [docs/index.html](docs/index.html) in a browser after downloading this repository. The embedded weights and examples work offline. Select **Test digits** for labeled examples or **Draw a digit** for the pad. The [interactive procedure](docs/procedure.html) walks through six decisions.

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
