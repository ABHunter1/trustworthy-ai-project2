# CIFAR-10: can we trust the model's confidence?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/iai-logo-dark.svg">
  <img align="right" src="assets/iai-logo.svg" alt="Institute of Artificial Intelligence logo" width="210">
</picture>

Project 2 for the Trustworthy AI seminar, winter 2026/27  
Institute of Artificial Intelligence, TU Braunschweig  
Group 2 · Anas Brahim, Bassem Khayati, and Elyes Chouikha

When a model says it's 90% sure, we'd like it to be right about 90% of the time on predictions like that. We're comparing a small MLP, logistic regression, and an ensemble that averages their probabilities. All three use the same CIFAR-10 images and the same 512 features per image from a frozen ResNet-18.

## Where we are

We ran the first baseline on 5,000 validation images with seed `0`.

| Model | Accuracy | ECE ↓ | NLL ↓ | Brier ↓ |
| --- | ---: | ---: | ---: | ---: |
| MLP | 88.92% | 0.066 | 0.478 | 0.180 |
| Logistic regression | 86.66% | 0.043 | 0.439 | 0.201 |
| Ensemble | 89.02% | 0.030 | 0.382 | 0.171 |

The ensemble got five more images right than the MLP. The bigger difference was the drop in ECE from 6.6% to 3.0%. We also found a case where both models called an automobile a truck and the ensemble was still 99.97% confident (CIFAR-10 training image `26288`). That's one example we're keeping for the error analysis.

Next we'll try a small grid of settings for both classifiers on validation. Once we've picked the models, we'll fit the MLP's temperature on the calibration split and compare all predictors on the official test set, including uncertainty estimates for the main differences. We're considering selective prediction for the extension, where we'd check how accuracy changes as we pass on more low-confidence images.

## Run it

From the repository root, create a Python environment:

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS/Linux or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run:

```bash
python -m pip install jupyterlab torch torchvision numpy scipy scikit-learn matplotlib
python -m jupyterlab
```

Open [`first_baseline_run.ipynb`](first_baseline_run.ipynb) and run it from the top. You can skip the `%pip install` cell if you've already installed the packages above. The first run downloads CIFAR-10 (about 170 MB) and the ImageNet weights for ResNet-18 (about 45 MB) through torchvision. It saves the dataset in `data/` and the feature arrays in `features/`. If you share the feature cache, copy both `train.npy` and `test.npy`. Keep the dataset, features, and virtual environment out of Git.

Use the saved [split file](outputs/splits_seed0.npz) to keep the same image IDs and row order. We use 40,000 CIFAR-10 training images to fit the scaler and classifiers, 5,000 for validation, and 5,000 for temperature scaling. The official 10,000-image test set is for the final comparison.

- **Section 7** checks the metric calculations on a two-example toy case. ECE uses 15 equal-width confidence bins. Brier sums over classes before averaging over images, and baseline NLL uses a probability floor of `1e-12`.
- **Section 8** puts together the ensemble and prints the table above.
- **Section 9** makes the [validation reliability diagrams](outputs/reliability_val.png). The numbers on the bars show how many predictions fell in each bin.
- **Section 10** saves the [validation predictions](outputs/val_probs_seed0.npz) with the MLP logits, both models' probabilities, and the labels.

## Baseline settings and runtime

We used torchvision's `ResNet18_Weights.IMAGENET1K_V1`, resized images to 224 × 224, and applied ImageNet normalization. We fit the feature scaler on the fit split. Logistic regression used `C=1.0` and `max_iter=2000`. The MLP has one hidden layer with 256 ReLU units and trained for 20 epochs with Adam (learning rate `1e-3`, weight decay `1e-4`, batch size 256).

The saved notebook shows one run on Apple Silicon. Feature extraction took 2.1 minutes on MPS. Both classifiers trained on CPU and each took about 2 seconds. It used Python 3.14, PyTorch 2.11.0, torchvision 0.26.0, NumPy 2.5.4, scikit-learn 1.8.0, SciPy 1.17.1, and Matplotlib 3.11.2. The exact chip model and any failed runs still need to be recorded for the final compute report.
