# Choosing between the two leading digits

[Try the two-stage recognizer](run/chunk-chooser/Report.html) · [Both stages in one checkpoint](run/chunk-chooser/chooser.pt) · [Test counts](run/chunk-chooser/results.json) · [Validation history](run/chunk-chooser/selection.json)

**The second network raised accuracy from 92.82% to 96.11% on the same 10,000 test digits.** That is 329 additional correct answers and 45.8% fewer mistakes. The paired 95% interval for the improvement is 2.93 to 3.67 percentage points.

Image 8 in the explorer is a handwritten 5. The [four-corner predictor](CHUNK_DIRECTIONS.md) ranked 2 first and 5 second. The learned comparison of the fitted shapes favored 5 strongly enough to overrule the chunk scores. Select **New mistakes** to see where switching hurt. The **Draw** tab runs both networks locally.

## What changed on each image?

The first stage and both of its candidates stayed fixed. The second stage chose between the two on every image, even when both were wrong.

| Where the true digit ranked | Images | Chose first | Chose second | Correct after |
|---|---:|---:|---:|---:|
| First | 9,282 | 9,265 | 17 | 9,265 |
| Second | 390 | 44 | 346 | 346 |
| Outside the pair | 328 | 201 | 127 | 0 |
| **Total** | **10,000** | **9,510** | **490** | **9,611** |

Of the 490 switches, 346 corrected a mistake, 17 introduced a mistake and 127 exchanged one wrong answer for another. The chooser recovered 88.7% of the 390 available second choices. Among the 9,672 images where either candidate could be right, it chose correctly 99.37% of the time. The overall accuracy includes the other 328 images.

The 96.72% ceiling applies to this frozen pair selection. A perfect chooser could correct the remaining 61 mistakes within those pairs. The other 328 account for 84.3% of the remaining errors. To reach those digits the first stage would need to select a different pair or pass along more candidates.

## The second network

1. **Keep the two highest scores.** Reuse the saved four-corner predictors, averaging their log densities at each of the 16 positions and summing across positions. A stable sort gives a tied position to the lower digit. The scorer checked the identities and order of all 10,000 candidate pairs against the previous experiment.
2. **Read the fitted handwriting.** Use the same sixteen quadratic functions, with six coefficients each. Change to the coordinates used for the integrated error and standardize from eligible, unmodified training images. The 96 inputs feed two fully connected ReLU layers of widths 128 and 96. Each digit has a vector of 96 weights and a bias. Only the two candidates' vectors are evaluated.
3. **Compare the predictions.** For each of four directions and sixteen positions, subtract the runner-up's log density from the leader's. Include four direction totals divided by eight. Apply the inverse hyperbolic sine to each of the 68 differences to compress extreme values. A learned linear combination of these differences contributes to the decision.
4. **Choose.** Add the difference between the two shape scores to the contribution from the chunk scores. Keep the leader for a nonnegative result, otherwise pick the runner-up. Reversing the two candidates and the corresponding differences negates the score. The bars in the explorer show how each term contributes to the decision score.

The chooser adds 25,838 learned values to the original 18,200. Both stages consume fitted functions or their predictions. The chooser has no raw pixel inputs.

## Training and evaluation

The original 50,000 training digits produced 46,384 correct first choices and 2,034 correct second choices. The remaining 1,582 had no correct binary label and were omitted from the training loss. The first stage was already fitted on this training split. The second stage uses its fixed predictions on that split. Separate validation and test images are scored in full.

We trained two versions with seeds 183, 184 and 185. Each ran for 36 epochs with AdamW, batches of 512, weight decay 0.01 and cosine decay from 0.003 to 0.00015. The hidden layers used dropout rates of 18% and 10%. The objective was binary cross-entropy between the supplied candidates.

- **Original** used unchanged training images.
- **Varied** included the originals and one of six precomputed sets of transformed training images each epoch, cycling through the six sets. Each view used small random translations of up to 1.25 pixels per axis, rotation up to 10 degrees and horizontal shear up to 0.16. We refit the functions and recomputed both candidates after each transformation. This version also had more optimizer updates.

The original 10,000 validation images determined the run and epoch by most correct overall, then lower binary loss on eligible pairs, then earlier epoch. The winner was the varied model with seed 183 at epoch 32. It recognized 9,568 validation digits, compared with 9,204 originally. We verified all six choices before scoring the official test images.

| Training | Seed | Validation | Test | Fixed | Lost |
|---|---:|---:|---:|---:|---:|
| Original | 183 | 95.29% | 95.80% | 335 | 37 |
| Original | 184 | 95.37% | 95.72% | 331 | 41 |
| Original | 185 | 95.44% | 95.78% | 330 | 34 |
| **Varied** | **183** | **95.68%** | **96.11%** | **346** | **17** |
| Varied | 184 | 95.60% | 96.02% | 341 | 21 |
| Varied | 185 | 95.65% | 96.13% | 348 | 17 |

The paired interval resamples 10,000 test-image outcomes 20,000 times and excludes retraining variability. Earlier experiments in this project used the same test set. The test numbers describe MNIST handwriting. They do not measure accuracy on the drawing pad.

## Predict new images

From the `mnist` directory, pass a batch of 28 × 28 byte images with bright ink on a dark background. The saved checkpoint includes both stages.

```python
import torch
import chunk_chooser as chooser

model = torch.load("run/chunk-chooser/chooser.pt", weights_only=True, map_location="cpu")
digits = chooser.predict(images, model)
details = chooser.predict(images, model, details=True)
pairs = details["pair"]
margin = details["shape"] + details["evidence"]
```

[Per-image outputs](run/chunk-chooser/predictions.npz) include both candidates, the two score contributions, final predictions and ground truth.

## Repeat the experiment

Run from `mnist` with the original archive and `run/chunk-directions` results available. Use a fresh output directory. Training and scoring default to CUDA. Both accept `--device cpu` and an optional `--archive` path. The browser check needs Playwright and its Chromium build or `$env:BROWSER_CHANNEL = "chrome"` with installed Chrome.

```powershell
$python = "..\.venv\Scripts\python.exe"
$out = "run\chunk-chooser-replay"
& $python -B chunk_chooser_train.py $out --archive ../data/mnist.npz
& $python -B chunk_chooser_score.py $out --archive ../data/mnist.npz
& $python -B chunk_chooser_report.py $out --archive ../data/mnist.npz
& $python -B -m unittest -v test_chunk_chooser test_chunk_directions test_chunk_digits test_chunk_functions
node test_chunk_chooser_report.cjs $out --all
```

The Python replay tests use the original saved outputs when available. The optional browser pass compares all 10,000 candidate pairs and decisions from the specified report with PyTorch.

MNIST by Yann LeCun and Corinna Cortes. Images and derived surfaces under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
