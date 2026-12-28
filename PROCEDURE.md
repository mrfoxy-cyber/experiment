# Training, verification and replay

[Draw a digit](https://mrfoxy-cyber.github.io/experiment/#draw) · [See thirteen decisions](https://mrfoxy-cyber.github.io/experiment/procedure.html) · [Detailed comparison](output/chunk-accuracy/README.md)

## 1. Prepare the images

The input is a batch of unsigned 8-bit grayscale images, 28 × 28 pixels, with bright ink on a black background. The browser keeps the original stroke on screen. After release it crops a copy around the ink, scales the longer side to 20 pixels and centers it in a 28 × 28 frame. A constant image returns Ambiguous in the default mode.

The [MNIST archive](data/mnist.npz) has SHA-256 `731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1`. NumPy's default generator with seed 2026 permutes 60,000 training rows. The [saved indices](mnist/run/indices.npz) assign 50,000 to fitting and 10,000 to validation. Each digit and its enlarged view stay together. The 10,000 official test images keep their original order. See [dataset credit and source](README.md#dataset).

## 2. Train the stroke readers

[Training code](output/chunk-accuracy/chunk_accuracy.py) · [Plan](output/chunk-accuracy/run/plan.json) · [Validation history](output/chunk-accuracy/run/selection.json)

1. Fit a quadratic surface in every 7 × 7 window at stride one. Project its coefficients onto eight slope directions and four curvature axes with separate sign channels.
2. Pool each of the 16 channels over 4 × 4 neighborhoods at stride three and take square roots. The 7 × 7 × 16 result gives 784 measurements per image.
3. Train a classifier with 256 and 128 hidden units, batch normalization, SiLU, dropout and ten output scores. Repeat with seeds 183, 184 and 185.
4. Use AdamW with batches of 500 for 48 epochs and cosine learning-rate decay from 0.004 to 0.00012. Keep roughly one fifth of examples clean. Vary translation, rotation, shear, scale and local shape for the rest.
5. For each seed select the checkpoint with the most correct validation labels, breaking ties by lower loss and then earlier epoch. Average the three softmax distributions at inference.

The [comparison](output/chunk-accuracy/run/results.json) includes a small CNN and two classifiers using fewer fitted surfaces. The earlier studies cover [quadratic patches](mnist/CHUNK_FUNCTIONS.md), [digit scores](mnist/CHUNK_DIGITS.md), [directional prediction](mnist/CHUNK_DIRECTIONS.md) and [the two-choice model](mnist/CHUNK_CHOOSER.md).

## 3. Train the independent digit detectors

[Drawing lessons](mnist/drawing_lessons.py) · [Curriculum](mnist/curriculum.py) · [Detector training](mnist/specialists.py) · [Selected checkpoints](mnist/run/specialists/selection.json)

The detector backbone learns from 50,000 synthetic stroke pairs followed by 50,000 synthetic shape pairs. Each lesson has a separate 2,500-pair check set. From the seed 184 shape checkpoint, copy the learned filters, ink layer and hidden curves into ten separate networks. Replace the shape output with a binary head for each digit. Each network has 1,830 trainable parameters.

The detectors use 20 filters with four regional maxima each, eight spatial relations and seven ink-grid signals. Each batch of 500 contains half positives and half rotating negatives. Each detector trains for 20 epochs with its own Adam state, using the mean binary cross-entropy over 28 × 28 and bilinear 56 × 56 views plus a curve penalty. Check epochs 5, 10, 14, 18 and 20. Select the lowest balanced validation loss per detector. The auxiliary connected networks in the saved comparison are separate from the independent detectors used here.

## 4. Route a reading

[Python decisions](output/chunk-accuracy/candidate_check.py) · [Browser decisions](output/chunk-accuracy/candidate.js) · [Recorded results](output/chunk-accuracy/verify/two_view.json)

### Tiered votes, the default

Use the top mean stroke score before rounding. The first digit is the only candidate for acceptance.

1. Above 99.9%, accept the digit without running the detectors. Below 75%, return Ambiguous without running the detectors.
2. From 99% through exactly 99.9%, check all ten digit detectors only on the 56 × 56 enlargement. The original digit must lead every other digit without a tie. There is no minimum Yes score. Any rival reaching 95% blocks acceptance. The 28 × 28 input still feeds the stroke readers and supplies the pixels for the enlargement. The separate 28 × 28 detector pass is skipped.
3. From 90% to below 99%, require a score above 50% for the original digit in both views. From 75% to below 90%, require at least 99% for it in both views. In these two ranges, any rival reaching 25% in either view blocks acceptance.
4. If any check fails, return Ambiguous (−2) for the reading and all ten proposed-digit questions. Even unanimous support for another digit cannot change the first choice.

| First score | Images | Accepted | Wrong among accepted | Ambiguous |
|---|---:|---:|---:|---:|
| Above 99.9% | 8,838 | 8,838 | 0 | 0 |
| 99% through 99.9% | 701 | 643 | 1 | 58 |
| 90% to below 99% | 301 | 77 | 1 | 224 |
| 75% to below 90% | 81 | 9 | 0 | 72 |
| Below 75% | 79 | 0 | 0 | 79 |
| Overall | 10,000 | 9,567 | 2 | 433 |

Validation produced 9,554 correct, zero wrong and 446 Ambiguous. Compared with the previous rule, 29 test images and 16 validation images changed from Ambiguous to correct. On the test set, the original prediction was wrong on [image 1901](https://mrfoxy-cyber.github.io/experiment/index.html?image=1901#test) and [image 8408](https://mrfoxy-cyber.github.io/experiment/index.html?image=8408#test) despite passing the required detector checks. Images 4497 and 7216 remain Ambiguous. No accepted answer changed digits. This is a retrospective evaluation on previously seen data.

### Earlier modes that distinguish strong conflicts from weak evidence

Whenever the detectors run under Agreement or 99% → 99%, compare each of the ten digits' highest detector scores across the two views with 95%. Count each digit once. Two or more qualifying digits trigger **Ambiguous**, even if one of them also exceeds 99%. The two votes can come from different views. The stroke ranking does not limit this check. Earlier comparison modes retain their original definitions.

The Python outputs use `-2` for Ambiguous and `-1` for Unknown. Both codes carry through to every proposed-digit question for that image. Neither counts as a wrong answer or an accepted digit. Blank input remains Unknown in these earlier modes.

### Agreement for freehand input

Use `rule="agreement"` to compare the stricter earlier rule. Evaluate all ten detectors on a 28 × 28 image and a bilinear enlargement to 56 × 56. After the ambiguity check, the first-stage winner must reach 99% on the mean stroke score and on both detector scores. If a different detector gives a positive vote (at least 50%) in either view, return Unknown. This also applies to competitors outside the first four.

The networks and weights are unchanged. On the [saved run](output/chunk-accuracy/verify/agreement.json) the rule answered 7,742 validation digits and 7,895 test digits with no observed errors. It flagged 173 validation and 127 test digits as Ambiguous. Another 2,085 validation and 1,978 test digits were Unknown. This is an exploratory comparison on previously seen data. It does not measure rejection of arbitrary non-digits.

### 99% → 99% for higher coverage

Use `rule="cascade"` for this comparison. At a leading mean score of at least 99%, the first stage immediately returns its digit and skips the detectors. For referred cases, check for ambiguity across all ten detectors. If there is no conflict, exactly one of the four leading stroke candidates must reach 99% at each size and both sizes must select the same digit. Otherwise return Unknown.

| Stage | Received | Correct | Wrong | Sent onward | Ambiguous | Unknown |
|---|---:|---:|---:|---:|---:|---:|
| Stroke readers | 10,000 | 9,538 | 1 | 461 | 0 | 0 |
| Digit detectors | 461 | 86 | 5 | 0 | 38 | 332 |

The 10,000 validation images produced 9,608 correct, 9 wrong, 59 Ambiguous and 324 Unknown. The scores are uncalibrated. The reused, digit-only test set cannot establish a rejection rate for arbitrary scribbles. The two views share the same source image.

## 5. Reproduce the results

Run from the root in an environment with the [requirements](requirements.txt) installed. The original source and JSON byte sequences are preserved because the checkpoint loaders verify their digests. The commands pass the local archive explicitly. The tests read that same archive.

```sh
python replay.py
python replay.py --rule agreement
python -m unittest discover -s output/chunk-accuracy -p "test_*.py"
python -m unittest discover -s mnist -p "test_chunk*.py"
```

To recalculate the comparisons from frozen weights, select fresh output directories. CPU is supported. Use `--device cuda` with a suitable PyTorch installation for faster scoring.

```sh
python output/chunk-accuracy/candidate_score.py scratch/verify --archive data/mnist.npz --device cpu
python output/chunk-accuracy/candidate_report.py scratch/verify --archive data/mnist.npz --device cpu
```

To retrain the stroke classifiers and the ten independent detectors from the released synthetic shape checkpoint, run the following from the root.

```sh
python output/chunk-accuracy/chunk_accuracy.py scratch/strokes --archive data/mnist.npz --device cpu
python output/chunk-accuracy/score.py scratch/strokes --archive data/mnist.npz --device cpu
python mnist/specialists.py mnist/run --out specialists-replay --archive data/mnist.npz --device cpu
```

These commands keep new runs separate from the published checkpoints. Hardware and library versions can affect training. The released loader continues to verify the recorded checkpoints. Supporting files under `biggergrid`, `combos`, `sigmoid` and `mnist/run` preserve the earlier architectures, baselines and checkpoint lineage that the loader checks.

## 6. Rebuild and test the website

The site uses the saved standalone reports, with a direct route to drawing and links to the examples. It has no application server. GitHub Pages serves `docs/` from `main`. Use Node.js and Playwright for browser tests.

```sh
python build_site.py
npm install --no-save --package-lock=false playwright
npx playwright install chromium
node test_site.cjs
node output/chunk-accuracy/test_candidate_report.cjs output/chunk-accuracy/verify --all
node output/chunk-accuracy/test_unknown_report.cjs output/chunk-accuracy/unknown --all
```

The original reader and verifier have separate pages. The [detailed results](output/chunk-accuracy/README.md) include all historical cutoffs and instructions for rebuilding the underlying reports.
