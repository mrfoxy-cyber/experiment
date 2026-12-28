# Recognizing digits by predicting their chunks

[Try the recognizer](run/chunk-digits/Report.html) · [Selected model](run/chunk-digits/neighbors-183.pt) · [Test scores](run/chunk-digits/results.json) · [Validation history](run/chunk-digits/selection.json)

**Ten independently trained predictors recognized 8,805 of 10,000 test digits.** The true digit ranked first or second on 9,436 images. Each network saw only examples of its own digit during training. At recognition time the network that gave the observed functions the highest total log likelihood won. The rule uses equal class priors and needs no learned classifier.

Choose **Draw** to try your own digit. In **Test set**, move the slider to see how the winner changes as more targets contribute. In the confusion matrix select the 57 examples of a handwritten 4 predicted as 9. Each column in the ranking compares one target across ten networks. Darker cells indicate a better score for that target. The numeric total determines the final ranking.

## Results

The table shows seed 183, chosen by validation accuracy for both layouts. The two scoring rules within a layout use the same ten fitted networks. The networks have 455 weights each, or 4,550 in total.

| Inputs | Scored chunks | Lowest integrated error | Highest likelihood | In top two by likelihood |
|---|---:|---:|---:|---:|
| Two to the left | 8 | 68.03% | 77.80% | 88.90% |
| Above and left | 16 | 81.38% | **88.05%** | **94.36%** |

For the 16-chunk layout, using likelihood gained 667 correct digits compared with scoring the weighted mean by error. With likelihood scoring, the two layouts agreed on 7,336 correct answers. Above and left got 1,469 additional images right and lost 444 that the horizontal model recognized. The remaining 751 fooled both. The layouts change the input directions, which targets get scored, the number of training examples and the number of optimizer updates together.

| Actual digit | Recognized | Recall | Most common wrong answer | Count |
|---|---:|---:|---:|---:|
| 0 | 890 / 980 | 90.82% | 2 | 43 |
| 1 | 1,097 / 1,135 | 96.65% | 0 | 9 |
| 2 | 911 / 1,032 | 88.28% | 3 | 30 |
| 3 | 878 / 1,010 | 86.93% | 2 | 48 |
| 4 | 873 / 982 | 88.90% | 9 | 57 |
| 5 | 712 / 892 | 79.82% | 2 | 57 |
| 6 | 861 / 958 | 89.87% | 2 | 35 |
| 7 | 883 / 1,028 | 85.89% | 9 | 46 |
| 8 | 804 / 974 | 82.55% | 5 | 38 |
| 9 | 896 / 1,009 | 88.80% | 4 | 35 |

The likelihood winner for the above-and-left layout was correct on 69.37% of test digits after eight chunks in reading order, 85.33% after twelve and 88.05% after sixteen. The test set contains centered MNIST handwriting. Drawings in the explorer use the raw 28 × 28 canvas and can have different sizes and positions.

## From functions to a digit

Use the [previous experiment's quadratic fits](CHUNK_FUNCTIONS.md). Split each image into a 4 × 4 grid and fit each 7 × 7 patch independently. Its six coefficients describe ink density over a unit square. Each specialist contains five neurons with independent 7 × 13 weight tables. A neuron takes two six-coefficient functions and a bias, then outputs six coefficients and a score. A softmax over the five scores gives the mixture weights.

- **Two to the left** predicts columns 3 and 4 from the preceding two chunks in each row. This scores the conditional likelihood of the right half given the first two columns of each row.
- **Above and left** predicts each of the 16 chunks using its immediate upper and left neighbors. Supply a constant zero function at missing boundaries. For the upper-left corner both inputs are zero.

The models get neither absolute position nor the digit label as input. A network uses the observed earlier functions for each prediction. The explorer's previews assemble those individual predictions. They are one-step forecasts, so an error in one chunk does not feed into the next input.

For digit d, site t and neuron i, let pᵢ be the predicted mixture weight and Eᵢ the integrated squared difference between its predicted surface and the observed target. All networks use the same Gaussian scale σ = 0.055 in the six coordinates where squared Euclidean distance equals integrated squared error. The scale came from the earlier prediction experiment.

```text
log score(d,t) = log sum over i of pᵢ × exp(−Eᵢ / (2σ²)) − 6 log(σ √(2π))
likelihood winner = digit maximizing the sum of log scores over sites
```

The implementation uses log-sum-exp for stability. These are log densities of continuous functions, so the scores can be positive. The comparison by error first averages each network's five functions using the predicted probabilities, then sums the integrated squared errors of those means. Lowest total error wins. An exact tie goes to the lower digit.

## Training and selection

We used the existing split of 50,000 training digits and 10,000 validation digits. For each layout and seed, each digit's network has independent input scaling, weights, training batches, optimizer and validation history. Each starts from the same random initialization as the other digits for that seed. No gradients pass between networks. Each trains for 30 epochs with Adam, batches of 4,096 and cosine decay from 0.006 to 0.0003. The checkpoint with the lowest average negative log likelihood on validation images of its own digit is retained.

Before reading the official test images the scorer verifies checkpoint hashes, validation scores and class counts. The selection rule maximizes total correct validation digits across layouts, seeds and scoring rules. The selected model got 8,672 of 10,000 validation digits right. Earlier experiments in this project have used the same official test set.

| Seed | Two left, likelihood | Two left, error | Above and left, likelihood | Above and left, error |
|---|---:|---:|---:|---:|
| 183 | 77.80% | 68.03% | 88.05% | 81.38% |
| 184 | 76.76% | 68.76% | 86.82% | 80.90% |
| 185 | 77.21% | 68.45% | 86.77% | 80.05% |

## Use a saved model

From the `mnist` directory, pass a batch of 28 × 28 byte images. The first dimension of the saved tables indexes digits 0 through 9. The next indexes the five neurons.

```python
import torch
import chunk_digits as digits

model = torch.load("run/chunk-digits/neighbors-183.pt", weights_only=True, map_location="cpu")
predicted = digits.predict(images, model)
by_error = digits.predict(images, model, rule="error")
costs = digits.scores(images, model)
```

The costs have shape [batch, 10, 2]. The last axis is negative log likelihood followed by integrated squared error. Both costs are minimized. [scores.npz](run/chunk-digits/scores.npz) contains those arrays for each layout and seed, plus the test labels.

## Repeat the comparison

Use a fresh output directory and the original MNIST archive. The default device is CUDA. For CPU runs add `--device cpu` to training and scoring. Pass `--archive` to specify another location of the same archive. The browser check needs Playwright and its Chromium build or `$env:BROWSER_CHANNEL = "chrome"` with installed Chrome.

```powershell
$python = "..\.venv\Scripts\python.exe"
$out = "run\chunk-digits-replay"
& $python -B chunk_digits.py $out --archive ../data/mnist.npz
& $python -B chunk_digit_score.py $out --archive ../data/mnist.npz
& $python -B chunk_digit_report.py $out --archive ../data/mnist.npz
& $python -B -m unittest -v test_chunk_digits test_chunk_functions
node test_chunk_digit_report.cjs $out
```

The Python replay tests check the original saved runs when available. The browser test checks the report in the supplied directory.

MNIST by Yann LeCun and Corinna Cortes. Images and derived surfaces under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
