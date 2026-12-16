# Machine Learning
Softmax and logistic regression implemented from scratch with NumPy, compared with scikit-learn# Softmax & Logistic Regression from Scratch (NumPy)

Implementation of **multiclass softmax regression** and **binary logistic regression** from scratch using NumPy, compared against scikit-learn's `LogisticRegression`.

## Overview

| Part | Dataset | Task | Model |
|------|---------|------|-------|
| 1 | Glass Identification (214 samples, 6 classes) | Multiclass classification using only `Mg` and `Al` | Softmax + categorical cross-entropy, trained with gradient descent |
| 2 | Banknote Authentication (1372 samples) | Binary classification (genuine / forged) | Sigmoid + binary cross-entropy, trained with gradient descent |

## What is implemented

- Numerically stable **softmax** (max-subtraction) and **cross-entropy** (clipping to avoid `log(0)`)
- Gradient descent with vectorized gradients: `∇W = Xᵀ(P − Y) / n`
- Min-Max normalization fitted on the training set only (no data leakage)
- Comparison with `sklearn.linear_model.LogisticRegression`
- Effect of learning rate (0.01, 0.1, 0.7) on convergence speed
- Train/test cost and accuracy curves for the binary model

## Results

| Model | Test accuracy | Test cross-entropy |
|-------|:------------:|:------------------:|
| Softmax from scratch (lr=0.1, 300 iters) | 44.2% | 1.376 |
| scikit-learn LogisticRegression | 65.1% | 0.969 |

**Banknote (binary, from scratch, lr=3.0, 3000 iters):** test accuracy **97.8%**, test BCE **0.066**.

### Learning rate comparison (Glass dataset, 300 iterations)

| Learning rate | Iterations to reach cost < 1.5 | Final train cost |
|:---:|:---:|:---:|
| 0.01 | 291 | 1.496 |
| 0.1 | 29 | 1.294 |
| 0.7 | 4 | 1.136 |

## Key takeaways

- The from-scratch model has not fully converged after 300 iterations, while scikit-learn's L-BFGS solver gets much closer to the optimum. This explains the gap in cost.
- Softmax weights are not unique (adding a constant vector to all class weights gives the same probabilities), so weights should not be compared directly.
- With only two features and strong class imbalance, classes 3, 5 and 6 are never predicted by either model.
- Small learning rates are stable but slow; larger ones converge faster (this problem is convex, so 0.7 did not diverge).
- On Banknote, train and test curves almost overlap, so there is no overfitting.

## Project structure

```
├── glass_exercise.ipynb   # full solution with outputs and analysis (Persian markdown)
├── data/                  # CSV datasets
├── report/report.html     # exported report with plots
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/MiladM0/glass-softmax-from-scratch.git
cd glass-softmax-from-scratch
pip install -r requirements.txt
jupyter notebook glass_exercise.ipynb
```

## Tech stack

Python · NumPy · Pandas · Matplotlib · scikit-learn

## Notes

Datasets are from the UCI Machine Learning Repository (Glass Identification, Banknote Authentication). This project was done as a university machine learning exercise.
