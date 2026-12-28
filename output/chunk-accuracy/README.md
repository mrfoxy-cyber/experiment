# Can quadratic chunks reach 99% on MNIST?

**Yes.** Even the original 16 fitted surfaces averaged **99.02%** when a neural network used them to score all ten digits directly. Measuring stroke direction and curvature on overlapping surfaces raised the mean to **99.43%**. The [stroke model selected on validation](run/strokes-185.pt) missed 53 of the 10,000 test images.

## Check a proposed digit

[Open the verifier](verify/Report.html) · [Draw a digit](verify/Draw.html) · [Stage results](verify/two_view.json) · [Decisions](verify/two_view.npz) · [Python verifier](candidate_check.py)

### Tiered votes

The default accepts the original digit immediately above 99.9% and returns Ambiguous below 75%. From 99% through 99.9%, only the 56 × 56 view votes. The original digit must rank first without a tie. It has no minimum Yes score, but any rival reaching 95% blocks the answer. From 90% to below 99%, the original digit needs over 50% in both views. From 75% to below 90%, it needs at least 99% in both. In those two lower ranges, every rival must stay below 25% in each view. All failed checks give Ambiguous, even if both views favor the same rival.

On the reused 10,000-image test set, the first stage answered 8,838 directly. The second stage confirmed 643 in the highest range, 77 in the middle range and 9 in the lowest range. Of 9,567 answers, 9,565 were correct and two were wrong. The remaining 433 images were Ambiguous. No prediction switched to a rival. The validation split had 9,554 correct, zero wrong and 446 Ambiguous. These are exploratory results after inspecting the test data.

### Agreement for ambiguous drawings

Select **Agreement** for this comparison. Two or more distinct digits with a detector score of 95% or higher in either view trigger Ambiguous. Count each digit once. Otherwise the mean stroke score and both sizes of the same detector must reach 99%, with all rivals below 50%. Insufficient evidence gives Unknown. Use `cc.predict(model, images, "agreement")` in Python.

On the reused 10,000-image test set, 7,895 digits were accepted with zero observed errors. Another 127 were Ambiguous and 1,978 returned Unknown. This was an exploratory change to the decision rule. See [counts](verify/agreement.json), [decisions](verify/agreement.npz) and the [procedure](../../PROCEDURE.md).

### 99% at both stages

The earlier `rule="cascade"` accepts a digit as soon as the leading mean stroke score reaches 99%. Only lower scores go to the second machine. There, apply the 95% ambiguity check across all ten detectors. If there is no conflict, the same digit must be the sole candidate reaching a 99% Yes score in each of the 28 × 28 and 56 × 56 views. Any of the four leaders can win. Missing votes and blank inputs return Unknown.

| Stage | Received | Correct | Wrong | Forwarded | Ambiguous | Unknown |
|---|---:|---:|---:|---:|---:|---:|
| Stroke readers | 10,000 | 9,538 | 1 | 461 | 0 | 0 |
| Individual detectors | 461 | 86 | 5 | 0 | 38 | 332 |
| Final | 10,000 | 9,624 | 6 | 0 | 38 | 332 |

Coverage was **96.30%** and accuracy among answers was **99.938%**. The second machine answered 91 difficult cases and got 86 right. Its Yes scores are uncalibrated. The validation run recorded 9,608 correct, 9 wrong, 59 Ambiguous and 324 Unknown.

Open image 214 to see a 9 with a stroke score of 98.42%. The digit detector returned 99.30% and 99.22%, so the second machine accepted it. Image 8408 shows the one mistake that passed stage 1. The **Sent to stage 2** and **Stage 2 answered** filters show all referrals and their accepted subset.

### Previous Strict mode

[Earlier recognition results](verify/results.json) · [Strict Yes and No results](verify/checks.json) · [Validation comparison](verify/validation.json)

**Strict mode answered 9,129 of 10,000 test images with zero observed errors.** Combining three existing stroke classifiers with the [ten existing one-vs-rest networks](../../mnist/specialists.py) resolved 291 additional images. All weights stayed frozen. Each detector reads the 28 × 28 image and a bilinear enlargement to 56 × 56. Both views come from one image.

Open image 6. The original rule abstained because the leading stroke score was 99.878%. The detector for 4 gave 99.34% and 99.49% at the two sizes. Its three competitors all scored below 6%. The verifier accepts 4. Click 4 to get Yes, or 9 to get No.

On image 6576, the correct digit 7 ranked fourth. The detectors also supported 1 and 4. The verifier returns Unknown for 7 and can still rule out 0.

### How the four earlier rules compare

| Rule | Validation wrong | Test correct | Test wrong | Test Unknown | Test coverage |
|---|---:|---:|---:|---:|---:|
| Original | 0 | 8,838 | 0 | 1,162 | 88.38% |
| Strict | 0 | 9,129 | 0 | 871 | 91.29% |
| Confirmation | 0 | 9,413 | 2 | 585 | 94.15% |
| Override | 18 | 9,477 | 28 | 495 | 95.05% |

Every rule preserves all readings accepted by the original 99.9% cutoff. For the remaining images, the verifier checks the four digits with the highest mean stroke scores. The detectors produce independent sigmoid scores that need not sum to one.

- **Strict** requires a leading stroke score of at least 99.5%. At both sizes its own detector must reach 75% and the other three must each be at or below 25%.
- **Confirmation** requires at least 95% from the stroke readers. At both sizes the leader must be the only candidate with a detector score at or above 50%.
- **Override** permits a different candidate to win if it is the only one at or above 50% at both sizes. Constant frames remain Unknown.

Confirmation was the rule chosen on validation. It made two test mistakes, reading image 1901 as 4 instead of 9 and image 8408 as 5 instead of 8. Strict was preferred in the earlier experiment after comparing test results. Both cases stay Unknown under Strict. The same test images have appeared in earlier project experiments. Zero errors under Strict cannot guarantee zero future errors.

### Yes, No or Unknown in Strict mode

An accepted reading means Yes for that digit and No for the other nine. When recognition abstains, a proposed digit can still get No if it is outside the top four, its stroke score is below 0.1% and both of its detector scores are at most 25%. All other queries stay Unknown. This extra exclusion rule was added after examining recognition results.

Asking all ten questions on each of the same 10,000 images produced 9,129 Yes, 87,198 No and 3,673 Unknown. No Yes or No contradicted the saved labels. The 871 unresolved images contributed 5,037 No answers. The ten questions about each image share the same underlying evidence. This test covers handwritten digits only.

Run from `output/chunk-accuracy` with a batch of 28 × 28 unsigned byte images, light ink on black.

```python
import candidate_check as cc

model = cc.load()
digits = cc.predict(model, images)      # 0–9, -2 Ambiguous
reply = cc.is_digit(model, images, 7)  # 1 Yes, 0 No, -2 Ambiguous

# Diagnostic comparison runs all detectors for all images.
evidence = cc.inspect(model, images)
all_questions = cc.checks(evidence)   # one column per digit from 0 to 9
reading = cc.decisions(evidence)["two_view"]
strict = cc.decisions(evidence)["strict"]
```

In 99% → 99% mode every question about an unresolved image returns its specific reason, Ambiguous or Unknown. Both `predict` and `is_digit` skip the second machine for direct answers. Pass `rule="strict"` to use the previous rule.

To repeat the comparison in a fresh directory, use the saved stroke and specialist checkpoints. The first script replays the earlier comparison. The [viewer builder](candidate_report.py) scores the new two-stage rule on validation and test images and checks it against the saved evidence. The [source snapshot](verify/candidate_check_at_selection.py.txt) preserves the earlier rules at selection time. The Python tests check the saved `verify` folder. Browser tests need Playwright and Chromium or `$env:BROWSER_CHANNEL = "chrome"` with installed Chrome.

```powershell
$python = "..\..\.venv\Scripts\python.exe"
& $python -B candidate_score.py verify-replay --archive ../../data/mnist.npz
& $python -B candidate_report.py verify-replay --archive ../../data/mnist.npz
& $python -B test_candidate_check.py -v
node test_candidate_report.cjs verify-replay --all
```

## A digit or Unknown

[Draw or inspect a digit](unknown/Report.html) · [Validation cutoffs](unknown/validation.json) · [Test counts](unknown/results.json) · [Predictions](unknown/predictions.npz)

With the **99.9% cutoff**, the three stroke models answered **8,838 of 10,000** official test images. All 8,838 answers were correct. The other **1,162** received the label **Unknown**, including all 53 mistakes and 1,109 correct predictions from the previous single model. Coverage was 88.38%.

| Minimum score | Correct | Wrong | Unknown | Coverage | Accuracy among answers |
|---|---:|---:|---:|---:|---:|
| Off | 9,945 | 55 | 0 | 100% | 99.45% |
| 99% | 9,538 | 1 | 461 | 95.39% | 99.990% |
| **99.9%** | **8,838** | **0** | **1,162** | **88.38%** | **100%** |
| 99.99% | 7,451 | 0 | 2,549 | 74.51% | 100% |
| 99.999% | 5,125 | 0 | 4,875 | 51.25% | 100% |

The [decision code](chunk_unknown.py) computes the stroke measurements once and averages the ten softmax scores across the three frozen networks. It returns the leading digit if its mean reaches the cutoff. Otherwise it returns −1, displayed as Unknown. A constant frame has equal scores for all ten digits. The underlying models and the earlier single-model prediction function remain unchanged.

The highest score for a wrong validation prediction was 98.843%. The 99% cutoff caught all validation mistakes. We chose the stricter 99.9% default for an extra margin and saved all five settings before scoring the test images. The same validation set previously guided checkpoint selection. On test image 8408 the three models favored 5 with a mean score of 99.344% while MNIST labeled it 8. Switch from 99.9% to 99% in the viewer to see this error.

The score is an uncalibrated measure of confidence. Zero observed mistakes among the accepted digits gives no guarantee for future images. These are recurring project test images, all labeled digits. The evaluation does not establish how the models handle arbitrary symbols or other inputs.

From `output/chunk-accuracy`, pass a batch of 28 × 28 byte images with bright ink on black.

```python
import chunk_unknown as u

model = u.load()
decisions, scores = u.predict(model, images)
print(u.labels(decisions))
```

To reproduce the decision rules and standalone viewer with the existing stroke weights, use a fresh directory. The Python replay test checks the saved `unknown` folder. The optional browser test needs Playwright and its Chromium build or `$env:BROWSER_CHANNEL = "chrome"` with Chrome installed.

```powershell
$python = "..\..\.venv\Scripts\python.exe"
& $python -B chunk_unknown.py unknown-replay --archive ../../data/mnist.npz
& $python -B unknown_report.py unknown-replay --archive ../../data/mnist.npz
& $python -B test_chunk_unknown.py -v
node test_unknown_report.cjs unknown-replay --all
```

## What held the two-choice model back?

The [previous chooser](../../mnist/run/chunk-chooser/results.json) got 9,611 right. The correct digit was absent from the first two guesses on 328 of its 389 mistakes. Perfect choices within those pairs could only bring it to **96.72%**.

The new classifiers can choose any digit. Using just the original 16 surfaces, the validation-selected model recovered 293 of those 328 images. The selected stroke model recovered 309. Across the whole test set the stroke model fixed 356 chooser errors and lost 20 correct predictions. Training, classifier size and inputs also changed, so the improvement cannot be attributed entirely to removing the shortlist.

## Official test accuracy

Each column gives a single model's accuracy on every test digit. The mean gives each training seed equal weight. No ensemble, abstentions or extra test views were used.

| Model | Trainable parameters | Seed 183 | Seed 184 | Seed 185 | Mean |
|---|---:|---:|---:|---:|---:|
| Small CNN trained again | 1,886 | 98.96% | 98.62% | 98.80% | 98.79% |
| [16 original surfaces](run/tiles-184.pt) | 59,402 | 98.94% | 99.03% | 99.08% | 99.02% |
| [64 overlapping surfaces](run/overlap-184.pt) | 133,130 | 99.08% | 98.97% | 99.13% | 99.06% |
| [Stroke direction and curvature](run/strokes-185.pt) | 235,530 | 99.36% | 99.47% | 99.47% | **99.43%** |

Compared with the retrained CNN, the stroke model averaged 64 fewer errors per 10,000 digits. The paired 95% bootstrap interval for the accuracy difference is +0.48 to +0.81 percentage points. The 20,000 resamples keep all three seeds together for each image. This interval describes the fitted models on this reused test set and excludes retraining variability.

The stroke model has about 125 times the CNN's trainable parameters. This experiment compares these specific systems at different sizes. The [earlier small CNN](../../mnist/run/comparison.csv) averaged 98.52% after 20 epochs without augmentation.

## How it works

- **16 surfaces.** Fit a quadratic to each nonoverlapping 7 × 7 patch. Express the six coefficients in the project's [integral coordinates](../../mnist/chunk_functions.py). There are 96 inputs to the classifier.
- **64 surfaces.** Move the same 7 × 7 fitting window three pixels at a time. This gives 384 inputs.
- **Stroke measurements.** Move one pixel at a time. Measure the slope at the center of each quadratic in eight directions and the curvature along four axes with separate channels for each sign. Average the responses over 4 × 4 neighborhoods spaced three pixels apart, then take square roots. The resulting 7 × 7 grid of 16 channels gives 784 inputs. These fixed sliding measurements are equivalent to fixed convolution filters followed by nonlinearities and pooling.
- **Classifier.** Each surface model learns a fully connected network with 256 and 128 hidden units, batch normalization, SiLU activations, dropout and ten output scores. No filters are learned. The CNN uses the project's original two trainable convolution layers and a linear readout on resized 25 × 25 images.

Every model uses the same 50,000 training and 10,000 validation images, with identical minibatch order and image variations within each seed. Each epoch keeps about one fifth of examples unchanged and varies position, rotation, shear, scale and local shape on the others. All four models use AdamW for 48 epochs with batches of 500 and cosine learning rate decay. Validation accuracy selects epochs and representative seeds, breaking ties by lower loss and earlier epoch. The scorer verified the weights and replayed all validation choices before loading test images. CPU replay matched all 120,000 saved test predictions.

[Training and inference](chunk_accuracy.py) · [Validation history](run/selection.json) · [Scoring](score.py) · [Test counts and paired results](run/results.json) · [Predictions](run/predictions.npz)

## Use the saved model

From `output/chunk-accuracy`, pass a batch of 28 × 28 unsigned byte images with bright ink on black.

```python
import chunk_accuracy as ca

model = ca.restore("run/strokes-185.pt")
digits = ca.predict(model, images)
```

## Repeat the comparison

Use the project environment and a fresh output directory from the same folder. Training and scoring default to CUDA. Both accept `--device cpu` or `--archive` with the original archive's path. The replay test uses the saved `run` directory and the project's default MNIST location.

```powershell
$python = "..\..\.venv\Scripts\python.exe"
& $python -B chunk_accuracy.py replay --archive ../../data/mnist.npz
& $python -B score.py replay --archive ../../data/mnist.npz
& $python -B test_experiment.py -v
```
