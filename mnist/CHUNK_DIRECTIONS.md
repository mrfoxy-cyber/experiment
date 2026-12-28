# Recognizing digits from four directions

[Draw a digit and inspect the scores](run/chunk-directions/Report.html) · [Four corner models](run/chunk-directions/corners.pt) · [Four straight directions](run/chunk-directions/axes.pt) · [Results and paired comparisons](run/chunk-directions/results.json)

**The four corner passes recognized 9,282 of 10,000 test digits.** The previous above-and-left model recognized 8,805. The difference was 477 more correct readings, or 4.77 percentage points. Errors fell from 1,195 to 718, a 39.9% reduction. The right answer ranked in the first two for 96.72% of images.

Open the explorer at image 6. The original model guessed 9 for a handwritten 4. Two directions prefer 9 and two prefer 4. The directions on the right favor 4 strongly enough for it to win overall. Select a digit in the table to inspect what its four networks predicted. Use **Fixed mistakes** and **New mistakes** to see where the combined prediction changed the outcome.

## Which directions helped?

The [original experiment](CHUNK_DIGITS.md) predicts all 16 fitted functions from their neighbors above and to the left. We tried two ways to get four predictions for every target.

- **Straight lines.** Use the two chunks to the left, the two to the right, the two above or the two below. Feed the more distant chunk first.
- **Corner pairs.** Pair the nearest vertical and horizontal neighbors. The four pairs are above with left, above with right, below with left and below with right. The original checkpoint supplies the first pair unchanged.

Each pass has ten independent digit predictors. The 7 × 7 chunks retain their original orientation and position. A missing input is a constant zero function, including at the frame boundary where a direction can have two missing inputs. Each forecast uses two observed neighbors and excludes its own target. Inference uses the complete image for context. A chunk can be a target in one prediction and a source in another.

| Single pass | Accuracy | Single pass | Accuracy |
|---|---:|---|---:|
| From the left | 74.34% | Above + left | 88.05% |
| From the right | 74.46% | Above + right | 86.64% |
| From above | 85.47% | Below + left | 86.84% |
| From below | 85.73% | Below + right | 86.92% |

Each network has five neurons with 91 learned values each. A four-pass system has 18,200 values and evaluates four times as many predictors as the original. To check how much of the gain comes from using four networks per digit, the control combines four independently seeded versions of the original layout.

| Four networks per digit | Geometric mean | Arithmetic mean | Top two, geometric |
|---|---:|---:|---:|
| Above + left, four seeds | 91.33% | **89.56%** | 95.89% |
| Four straight lines | 91.02% | 86.37% | 95.81% |
| Four corner pairs | **92.82%** | 88.91% | **96.72%** |

The arithmetic control scored higher than the arithmetic corner model. The geometric corner model beat the same-size geometric control by 1.49 points. The straight-line model trailed that control by 0.31 points.

| Geometric comparison | Corrected | Newly wrong | Change in points | Paired 95% interval |
|---|---:|---:|---:|---:|
| Straight lines vs. original | 641 | 344 | +2.97 | +2.35 to +3.58 |
| Corner pairs vs. original | 640 | 163 | +4.77 | +4.23 to +5.32 |
| Straight lines vs. four-copy control | 345 | 376 | −0.31 | −0.83 to +0.21 |
| Corner pairs vs. four-copy control | 356 | 207 | +1.49 | +1.03 to +1.96 |

Corner pairs improved recall for every digit compared with the original. They recognized 74 more fives and 69 more eights. The intervals use 20,000 paired bootstrap resamples of the 10,000 image outcomes. They describe the fitted models on this test population and exclude variability from retraining. The test images have appeared in earlier project experiments.

## Combining the predictions

For each digit and target chunk, each direction gives a predictive density for the observed six-coefficient function. It uses the [same five-component mixture](CHUNK_FUNCTIONS.md) and integrated error as before. Let ℓ₁ through ℓ₄ be the log densities for a single target.

```text
geometric log score  = (ℓ₁ + ℓ₂ + ℓ₃ + ℓ₄) / 4
arithmetic log score = logsumexp(ℓ₁, ℓ₂, ℓ₃, ℓ₄) − log(4)
digit score          = sum of the 16 combined log scores
prediction           = digit with the largest score
```

The geometric rule gives the same ranking as multiplying the four densities per chunk. Taking logs keeps the arithmetic stable. It penalizes a direction that finds the true target unlikely. The arithmetic rule allows one direction with high density to offset a poor prediction by another. Ties go to the lower digit. Overlapping inputs make the four directions dependent. The combined score ranks digits and should not be read as a calibrated probability of correctness.

## Selection and stability

The experiment keeps seed 183 from the validation-selected original model. It uses the same split of 50,000 training digits and 10,000 validation digits. Each specialist learns from its own digit only. The new directions use the same initialization and batches within a seed, with separate input scaling, weights, gradients and optimizer state. Training uses 30 epochs, batches of 4,096, Adam with cosine decay from 0.006 to 0.0003 and a common Gaussian scale of 0.055.

Each direction and digit keeps its epoch with lowest validation negative log likelihood. Validation recognition selected the geometric rule for both layouts. The corner model scored 92.04% on validation, the straight-line model 90.01%. The scorer checked model files and validation results before reading test labels. It also checked that every original test prediction matched the earlier run.

| Seed | Original | Straight lines, geometric | Corners, geometric |
|---|---:|---:|---:|
| 183 | 88.05% | 91.02% | 92.82% |
| 184 | 86.82% | 91.07% | 92.77% |
| 185 | 86.77% | 91.58% | 92.51% |

The four-copy control uses seeds 183 through 186. [Selection history](run/chunk-directions/selection.json) contains the validation scores. [Test arrays](run/chunk-directions/scores.npz) store the ten log scores for every image, direction, combination and seed. The control has separate entries for its two combinations.

## Predict new images

From the `mnist` directory, supply a batch of 28 × 28 byte images with bright ink on a dark background. Each checkpoint contains four passes, ten digits per pass, five neurons per digit and a 7 × 13 weight table per neuron.

```python
import torch
import chunk_directions as directions

model = torch.load("run/chunk-directions/corners.pt", map_location="cpu", weights_only=True)
predicted = directions.predict(images, model)
log_scores = directions.scores(images, model)
arithmetic = directions.predict(images, model, pool="arithmetic")
```

## Repeat the experiment

Use the original MNIST archive, the existing `run/chunk-digits` checkpoints and a fresh output directory. Training and scoring default to CUDA. Add `--device cpu` for CPU runs. Pass `--archive` to specify another location of the same archive. The browser test requires Playwright and its Chromium build or `$env:BROWSER_CHANNEL = "chrome"` with installed Chrome.

```powershell
$python = "..\.venv\Scripts\python.exe"
$out = "run\chunk-directions-replay"
& $python -B chunk_direction_train.py $out --archive ../data/mnist.npz
& $python -B chunk_direction_score.py $out --archive ../data/mnist.npz
& $python -B chunk_direction_report.py $out --archive ../data/mnist.npz
& $python -B -m unittest -v test_chunk_directions test_chunk_digits test_chunk_functions
node test_chunk_direction_report.cjs $out --all
```

The Python replay tests use the original saved outputs when available. The browser checks the supplied directory. The optional `--all` compares all four live combinations on every test digit with PyTorch.

MNIST by Yann LeCun and Corinna Cortes. Images and derived surfaces under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
