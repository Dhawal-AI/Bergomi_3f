# Two-Factor Bergomi Deep Pricer (MAP548 Project)

Deep learning–based pricing and calibration framework for the **two-factor Bergomi stochastic volatility model**. This project builds a full pipeline from Monte Carlo simulation to neural network approximation of implied volatility surfaces.

📄 Based on the MAP548 “Deep Learning in Finance” coursework. fileciteturn0file0

---

## Project Overview

The goal is to approximate option prices (via implied volatility surfaces) under the **two-factor Bergomi model** using a neural network trained on synthetic data.

The workflow:

1. Simulate stochastic volatility dynamics
2. Generate option prices via Monte Carlo
3. Convert prices to implied volatilities
4. Train a neural network to learn the mapping:

```
(model parameters) → (implied volatility surface)
```

5. Use the trained model for fast pricing and calibration

---

## Model Description

The two-factor Bergomi model is defined by:

* Asset dynamics:

  * dS_t = S_t √V_t dB_t

* Variance process:

  * V_t = ξ exp(X_t − Var[X_t])
  * X_t = X1_t + X2_t

* Each factor follows an OU process driven by Brownian motion

### Parameters (5D input space)

* ξ (initial variance)
* κ₁ (mean reversion factor 1)
* η₁ (vol of vol factor 1)
* η₂ (vol of vol factor 2)
* ρ (correlation)

Fixed:

* κ₂ = 2.6

Parameter ranges used for training:

```
ξ ∈ [0.03, 0.25]
κ₁ ∈ [10, 60]
η₁ ∈ [5, 35]
η₂ ∈ [1, 5]
ρ ∈ [-0.9, -0.1]
```

---

## Data Generation Pipeline

### 1) Brownian Motion Simulation

* Generate paths for two correlated Brownian motions
* Two approaches tested:

  * Cholesky decomposition
  * Recursive scheme (faster, similar results)

### 2) Volatility Process

* Construct X₁ and X₂
* Combine into X_t
* Compute variance:

```
V_t = ξ exp(X_t − drift)
```

### 3) Asset Price Simulation

* Simulate log-price using Euler scheme
* Incorporate stochastic volatility and correlation

### 4) Option Pricing

* European call payoff:

```
max(S_T − K, 0)
```

* Monte Carlo average over paths

### 5) Implied Volatility

* Invert Black–Scholes using Brent’s method
* Some NaNs appear due to inversion issues

### 6) Dataset Creation

* ~80,000 samples generated
* Each sample contains:

  * 5 input parameters
  * 88 implied vol points (strike × maturity grid)

Saved as:

```
volatility_surfaces.csv
```

---

## Data Preprocessing

### Handling Missing Values

* Initial NaNs (~30%) reduced to ~1.3% with better MC + solver
* Final approach: **hybrid interpolation**

  * linear interpolation
  * polynomial smoothing
  * averaged together

### Normalization

* Inputs scaled to [-1, 1]
* Outputs standardized (mean 0, variance 1)

---

## Neural Network Model

Architecture:

* Input: 5 features
* Hidden layers: 3 × Dense(30, ELU)
* Output: 88-dimensional volatility surface

```
5 → 30 → 30 → 30 → 88
```

Training setup:

* Loss: RMSE
* Optimizer: Adam
* Epochs: 100
* Batch size: 200

Key observation:

* Larger networks led to overfitting

---

## Custom Neural Network Implementation

After training, weights are extracted and used to build:

* Manual forward pass
* Analytical gradient (Jacobian)

Includes:

* ELU activation + derivative
* Chain-rule-based gradient propagation

This enables:

* Faster inference
* Use in calibration routines

---

## Results

### Performance

* Good fit overall between:

  * Monte Carlo implied vols
  * Neural network predictions

### Observations

* Strong performance for **medium/long maturities**
* Weaker performance for:

  * short maturities
  * extreme strikes (deep ITM/OTM)

### Error Analysis

* Average, std, and max relative errors plotted across surface

---

## Calibration

* Calibration performed against a reference volatility surface
* Optimization via least squares
* Uses NN forward pass + gradients

---

## Repository Structure

```text
.
├── notebook.ipynb
├── volatility_surfaces.csv
├── 2FBergomiNN.weights.h5
├── 2FBergomiNN.keras
└── README.md
```

---

## Requirements

* numpy
* pandas
* matplotlib
* scipy
* scikit-learn
* tensorflow / keras
* tqdm

---

## How to Run

1. Generate dataset (or load CSV)
2. Run preprocessing
3. Train neural network
4. Save weights
5. Run evaluation + plots
6. Perform calibration

---

## Key Takeaways

* Neural networks can approximate expensive Monte Carlo pricing very well
* Data quality (not model complexity) is the main bottleneck
* Two-factor Bergomi is significantly harder than one-factor
* Extreme regions of the volatility surface remain challenging

---

## Disclaimer

This project is for academic and research purposes only. Not intended for trading or investment decisions.
