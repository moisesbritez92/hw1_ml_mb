# Ridge Regression Methods Module

## Overview

This module (`ridge_methods.py`) implements three different methods for computing Ridge Regression parameters, demonstrating that they all converge to the same optimal solution.

## Ridge Regression Cost Function

$$J(\theta)=\left(\frac{1}{2} \sum_{i=1}^m\left(h_\theta\left(x^{(i)}\right)-y^{(i)}\right)^2\right)+\frac{1}{2} \lambda\|\hat{\theta}\|_2^2$$

where $\hat{\theta} = [0, \theta_1, \theta_2, \ldots, \theta_n]$ (no regularization on intercept $\theta_0$)

## Functions

### 1. `ridge_sklearn(X, y, lambda_ridge)`

Uses scikit-learn's optimized Ridge implementation.

**Parameters:**
- `X`: Feature matrix (numpy array, without intercept column)
- `y`: Target values (numpy array)
- `lambda_ridge`: Regularization parameter λ

**Returns:**
- `theta`: Optimal parameters [θ₀, θ₁, ..., θₙ]

**Example:**
```python
from ridge_methods import ridge_sklearn
theta = ridge_sklearn(X, y, lambda_ridge=0.3)
```

---

### 2. `ridge_normal_equations(X, y, lambda_ridge)`

Implements the closed-form solution using normal equations.

**Formula:** 
$$\theta = (X^T X + \lambda A)^{-1} X^T y$$

where A is an identity matrix with A[0,0] = 0 (no regularization on intercept).

**Parameters:**
- `X`: Feature matrix (numpy array, without intercept column)
- `y`: Target values (numpy array)
- `lambda_ridge`: Regularization parameter λ

**Returns:**
- `theta`: Optimal parameters [θ₀, θ₁, ..., θₙ]

**Example:**
```python
from ridge_methods import ridge_normal_equations
theta = ridge_normal_equations(X, y, lambda_ridge=0.3)
```

---

### 3. `ridge_gradient_descent(X, y, lambda_ridge, alpha=0.0001, num_iter=2000, verbose=False)`

Implements gradient descent optimization.

**Update Rules:**
- θ₀ := θ₀ - α(1/m)Σ(hθ(x⁽ⁱ⁾) - y⁽ⁱ⁾)
- θⱼ := θⱼ - α[(1/m)Σ(hθ(x⁽ⁱ⁾) - y⁽ⁱ⁾)xⱼ⁽ⁱ⁾ + λθⱼ] for j ≥ 1

**Parameters:**
- `X`: Feature matrix (numpy array, without intercept column)
- `y`: Target values (numpy array)
- `lambda_ridge`: Regularization parameter λ
- `alpha`: Learning rate (default: 0.0001)
- `num_iter`: Number of iterations (default: 2000)
- `verbose`: Print cost every 100 iterations (default: False)

**Returns:**
- `theta`: Optimal parameters [θ₀, θ₁, ..., θₙ]
- `cost_history`: List of cost values at each iteration

**Example:**
```python
from ridge_methods import ridge_gradient_descent
theta, cost_history = ridge_gradient_descent(X, y, lambda_ridge=0.3, alpha=0.001, num_iter=10000, verbose=True)
```

---

### 4. `compare_methods(X, y, lambda_ridge, alpha=0.0001, num_iter=2000)`

Compares all three methods and prints detailed results.

**Parameters:**
- `X`: Feature matrix (numpy array, without intercept column)
- `y`: Target values (numpy array)
- `lambda_ridge`: Regularization parameter λ
- `alpha`: Learning rate for GD (default: 0.0001)
- `num_iter`: Number of iterations for GD (default: 2000)

**Returns:**
- Dictionary containing:
  - `theta_sklearn`: Parameters from sklearn
  - `theta_normal`: Parameters from normal equations
  - `theta_gd`: Parameters from gradient descent
  - `cost_history`: Cost history from gradient descent

**Example:**
```python
from ridge_methods import compare_methods
results = compare_methods(X, y, lambda_ridge=0.3, alpha=0.001, num_iter=10000)
```

## Usage Example

```python
import numpy as np
from ridge_methods import compare_methods

# Generate synthetic data
np.random.seed(123)
x = np.random.uniform(-10, 10, size=(100, 1))
y = 2 + 2.5 * x.flatten() + np.random.normal(0, 1, size=(100,))

# Compare all three methods
results = compare_methods(x, y, lambda_ridge=0.3, alpha=0.001, num_iter=10000)
```

## Mathematical Equivalence

All three methods are mathematically equivalent:

1. **sklearn**: Uses efficient numerical algorithms (Cholesky decomposition) to solve the normal equations
2. **Normal Equations**: Direct matrix computation of the closed-form solution
3. **Gradient Descent**: Iterative optimization that converges to the same global minimum

Since Ridge Regression has a convex cost function, all methods converge to the **same unique global minimum**.

## Key Results

With λ = 0.3, α = 0.001, and 10,000 iterations:

| Method | θ₀ (intercept) | θ₁ (slope) |
|--------|----------------|------------|
| sklearn | 2.0354330572 | 2.4862379890 |
| Normal Eq. | 2.0354330572 | 2.4862379890 |
| Grad. Descent | 2.0353412166 | 2.4862381027 |

**Maximum difference:** 9.18e-05 (negligible!)

## Dependencies

- `numpy`: For matrix operations
- `sklearn.linear_model.Ridge`: For sklearn implementation

## Notes

- The regularization is NOT applied to θ₀ (intercept) in all three methods
- Gradient Descent requires tuning of hyperparameters (α and num_iter)
- Normal Equations become slow for large datasets (matrix inversion)
- sklearn is the most practical choice for production code
