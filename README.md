# Digit Lab · A digit, Ambiguous or Unknown?

[Draw a digit](https://mrfoxy-cyber.github.io/experiment/#draw) · [Inspect the test set](https://mrfoxy-cyber.github.io/experiment/#test) · [Procedure](PROCEDURE.md) · [All results and earlier rules](output/chunk-accuracy/README.md)

Three neural networks read stroke direction and curvature. Ten independent detectors check individual digits. The browser runs both stages locally. The drawing stays on the device.

**Tiered votes** is the default in the browser and Python. Only the original stroke prediction can be accepted. If the required checks fail, the reader returns **Ambiguous**.

| Leading stroke score | Required evidence |
|---|---|
| Above 99.9% | Accept immediately and skip the detectors. |
| 90% through 99.9% | Both views must score the original digit above 50%. |
| 75% to below 90% | Both views must score the original digit at least 99%. |
| Below 75% | Return Ambiguous and skip the detectors. |

Whenever the detectors run, all nine rivals must stay strictly below 25% in both views. See [a confirmed 6](https://mrfoxy-cyber.github.io/experiment/index.html?image=339#test), [a 7 that falls short](https://mrfoxy-cyber.github.io/experiment/index.html?image=4497#test) and [a rival that wins both votes](https://mrfoxy-cyber.github.io/experiment/index.html?image=3073#test).

| Rule on 10,000 MNIST test images | Correct | Wrong | Ambiguous | Unknown | Coverage | Accuracy among answers |
|---|---:|---:|---:|---:|---:|---:|
| [Tiered votes](output/chunk-accuracy/verify/two_view.json) | 9,262 | 2 | 736 | 0 | 92.64% | 99.978% |
| [Agreement](output/chunk-accuracy/verify/agreement.json) | 7,895 | 0 | 127 | 1,978 | 78.95% | 100% |
| [99% → 99%](output/chunk-accuracy/verify/cascade.json) | 9,624 | 6 | 38 | 332 | 96.30% | 99.938% |

The default reader answered 8,838 images directly and confirmed another 426. Compared with the [previous rule](https://github.com/mrfoxy-cyber/experiment/blob/a45cb0b/docs/two_view.json), it avoided two errors and withheld eight correct answers. The test images were reused while refining the rules. Accuracy on new handwriting may differ.

## Run locally

Open [docs/index.html](docs/index.html) in a browser after downloading this repository. The embedded weights and examples work offline. Select **Test digits** for labeled examples or **Draw a digit** for the pad. The [interactive procedure](docs/procedure.html) walks through nine decisions.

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
