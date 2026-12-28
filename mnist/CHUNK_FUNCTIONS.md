# Predicting the next chunk from two functions

[Try the predictions](run/chunk-functions/Report.html) · [Inspect all 455 weights](run/chunk-functions/weights.json) · [Test scores](run/chunk-functions/results.json) · [Validation history](run/chunk-functions/selection.json)

Five neurons predicted the next part of a handwritten digit. Each neuron produced a complete quadratic surface and a score. The probability-weighted mean had **3.75% lower error than a single affine predictor** on 80,000 test chunks. Picking the highest-probability neuron alone increased error.

Open the explorer at image 6, row 2, column 3. Neuron 4 gets about 39% of the probability before the reveal. Press **Reveal target** to see how close neuron 5 came. Select a neuron and change **Show** to **Weights × inputs** to see every contribution to its function and score. Image IDs start at zero.

## What goes into a prediction

Split each 28 × 28 digit into sixteen 7 × 7 chunks. Within each row, use columns 1 and 2 to predict column 3, then columns 2 and 3 to predict column 4. Each prediction uses two observed chunks. The second prediction uses the true third chunk. This is a one-step evaluation. The same five neurons handle every position without the digit label, row or column number.

Fit each chunk independently by least squares to its 49 grayscale values divided by 255. The local pixel centers are at (i + 0.5)/7 on each axis. Coordinates increase rightward and downward. Each surface has six coefficients.

```text
f(x,y) = a + b x + c y + d x² + e xy + f₂ y²
```

Each neuron stores a **7 × 13 table**. Its input is the previous six coefficients, the current six coefficients, and a final 1 for the bias. Multiply the table by this input to get six new coefficients and one score. Softmax over the five scores gives five probabilities. The network receives no raw pixels.

## What the probabilities mean

Each probability gives a neuron's share of the predictive distribution. The neuron describes a family of similar surfaces centered on its predicted function. An exact continuous surface has zero point probability. Two neurons can describe overlapping families. The displayed percentages do not estimate the chance that each neuron will be the closest one.

For neuron i, integrate the squared difference between the prediction and fitted target over the unit square. If the coefficient difference is a row vector Δ, the exact error is Eᵢ = Δ G Δᵀ. The entry of G for powers (a, b) and (c, d) is 1 / ((a+c+1)(b+d+1)). Cholesky factorization gives G = L Lᵀ, so ordinary squared distance between coefficient vectors transformed by L equals the integral.

In those transformed coordinates each neuron defines a six-dimensional Gaussian with a shared standard deviation σ. Training minimizes the negative log likelihood of the mixture, including its normalization term. After revealing the target, each neuron's share of responsibility is proportional to its initial probability times exp(−Eᵢ / (2σ²)). This rewards a close prediction even when the network initially favored another neuron. The probabilities shown before reveal use only the two inputs.

The weighted mean averages the five coefficient vectors using their initial probabilities. That gives the mean predicted surface and minimizes expected squared error under the fitted model. The resulting shape may blur distinct alternatives. The explorer shows each alternative separately.

## Test results

The table uses the model selected by validation likelihood, seed 183 at epoch 30. The metric is the square root of the mean integrated squared error against the fitted target surface. Lower is better. The subset with ink includes every target containing at least one nonzero pixel.

| Prediction | All 80,000 targets | 49,434 with ink |
|---|---:|---:|
| Copy the current surface | 0.4308 | 0.4628 |
| One affine predictor fitted by least squares | 0.2378 | 0.2887 |
| Five surfaces with equal weights | 0.2754 | 0.2926 |
| Highest-probability neuron | 0.2671 | 0.3380 |
| Probability-weighted mean | **0.2289** | **0.2814** |

The single predictor has 78 coefficients. The five-neuron model has 455. The equal-weight control keeps all five predicted surfaces fixed and changes only the mixing rule. The learned probabilities reduced error by 16.87% compared with equal weights. They also improved the average negative log likelihood, which evaluates the whole distribution. Continuous densities can exceed 1, giving negative values for this metric.

| Seed | Weighted mean error | Learned probabilities, nats | Equal probabilities, nats |
|---|---:|---:|---:|
| 183 | 0.2289 | −7.567 | −6.999 |
| 184 | 0.2292 | −7.536 | −6.932 |
| 185 | 0.2280 | −7.522 | −6.944 |

The 80,000 targets come from 10,000 test digits. Eight predictions from the same digit can be correlated. The experiment measures continuation of the fitted functions. A quadratic smooths fine strokes and can overshoot the original intensity range. Only the display clips intensities to [0,1]. Digit classification and multi-step generation were outside this test.

## Use the trained predictor

From the `mnist` directory, pass two floating-point 7 × 7 tensors with ink intensities in [0,1]. The exported tables already include the transformations used during training.

```python
import torch
import chunk_functions as cf

model = torch.load("run/chunk-functions/183.pt", weights_only=True, map_location="cpu")
a, b = cf.fit(previous_chunk), cf.fit(current_chunk)
functions, probabilities = cf.predict(a, b, model["tables"])
mean = probabilities @ functions
preview = cf.render(mean, side=70).clamp(0, 1)
```

For a batch of 28 × 28 byte images, use `a, b, target = cf.triples(cf.chunks(images))`, then `cf.predict(a, b, model["tables"])`. For each target the two returned arrays contain five sets of six coefficients and five probabilities. Use `cf.integral_error(functions, target[:, None])` for the individual squared errors.

## Reproduce

The existing MNIST split assigns complete digits to training (50,000) and validation (10,000) before constructing triples. The official 10,000 test digits are read after model selection. No digit labels are loaded. The project has used this test set in earlier experiments.

For each seed and σ in {0.055, 0.070, 0.085}, train on 400,000 sequences for 30 epochs with Adam, batches of 4,096 and cosine decay from 0.006 to 0.0003. Training scales the inputs using training-only standard deviations in the transformed coordinates. Select the epoch and σ with lowest validation negative log likelihood, then choose the seed the same way. All three seeds selected the smallest tested σ. The exported ordinary polynomial tables replay the validation score before saving.

Use a fresh output directory from `mnist`. The scripts default to CUDA. Add `--device cpu` to training and scoring for CPU runs. Use `--archive` to supply the original MNIST archive if needed. The optional browser check uses Playwright and its Chromium build, or set `$env:BROWSER_CHANNEL = "chrome"` for installed Chrome.

```powershell
$python = "..\.venv\Scripts\python.exe"
$out = "run\chunk-replay"
& $python -B chunk_train.py $out --archive ../data/mnist.npz
& $python -B chunk_score.py $out --archive ../data/mnist.npz
& $python -B chunk_report.py $out --archive ../data/mnist.npz
& $python -B -m unittest -v test_chunk_functions
node test_chunk_report.cjs $out
```

The Python replay test checks the default saved run when present. The browser check compares the chosen report with its PyTorch reference cases.

MNIST by Yann LeCun and Corinna Cortes. Images and derived surfaces under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
