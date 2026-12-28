# Digit Lab · A digit, Ambiguous or Unknown?

[Draw a digit](https://mrfoxy-cyber.github.io/experiment/#draw) · [Inspect the test set](https://mrfoxy-cyber.github.io/experiment/#test) · [Procedure](PROCEDURE.md) · [All results and earlier rules](output/chunk-accuracy/README.md)

Three neural networks read stroke direction and curvature. Ten independent detectors check individual digits. The browser runs both stages locally. The drawing stays on the device.

**Tiered votes** is the default in the browser and Python. Only the original stroke prediction can be accepted. If the required checks fail, the reader returns **Ambiguous**.

| Leading stroke score | Required evidence |
|---|---|
| Above 99.9% | Accept immediately and skip the detectors. |
| 99% through 99.9% | Use only the 56 × 56 detector view. The original digit must rank first without a tie and every rival must stay below 95%. |
| 90% to below 99% | Both views must score the original digit above 50%. |
| 75% to below 90% | Both views must score the original digit at least 99%. |
| Below 75% | Return Ambiguous and skip the detectors. |

In the two confirmation ranges below 99%, all nine rivals must stay strictly below 25% in both views. At 99% through 99.9%, there is no minimum Yes score for the original digit. See [a 4 now accepted at 56 × 56](https://mrfoxy-cyber.github.io/experiment/index.html?image=160#test), [a strong rival that blocks 5](https://mrfoxy-cyber.github.io/experiment/index.html?image=791#test) and [a rival that wins both votes](https://mrfoxy-cyber.github.io/experiment/index.html?image=3073#test).

| Rule on 10,000 MNIST test images | Correct | Wrong | Ambiguous | Unknown | Coverage | Accuracy among answers |
|---|---:|---:|---:|---:|---:|---:|
| [Tiered votes](output/chunk-accuracy/verify/two_view.json) | 9,565 | 2 | 433 | 0 | 95.67% | 99.979% |
| [Agreement](output/chunk-accuracy/verify/agreement.json) | 7,895 | 0 | 127 | 1,978 | 78.95% | 100% |
| [99% → 99%](output/chunk-accuracy/verify/cascade.json) | 9,624 | 6 | 38 | 332 | 96.30% | 99.938% |

The default reader answered 8,838 images directly and confirmed another 729. Compared with the [previous rule](https://github.com/mrfoxy-cyber/experiment/blob/83c40b3/docs/two_view.json), it answered 29 more images correctly and made the same two mistakes. The test images were reused while refining the rules. Accuracy on new handwriting may differ.

## Run locally

Open [docs/index.html](docs/index.html) in a browser after downloading this repository. The embedded weights and examples work offline. Select **Test digits** for labeled examples or **Draw a digit** for the pad. The [interactive procedure](docs/procedure.html) walks through thirteen decisions.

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
