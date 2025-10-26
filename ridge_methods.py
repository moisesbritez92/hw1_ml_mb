import numpy as np


def ridge_normal_equations(X, y, lambda_ridge):
    """
    Ridge Regression using Normal Equations (closed-form solution).
    
    Uses the formula: θ = (X^T X + λA)^(-1) X^T y
    where A is like identity matrix but with A[0,0] = 0 (no regularization on intercept)
    
    Parameters:
    -----------
    X : numpy.ndarray
        Feature matrix (without intercept column)
    y : numpy.ndarray
        Target values
    lambda_ridge : float
        Regularization parameter
        
    Returns:
    --------
    theta : numpy.ndarray
        Optimal parameters [theta_0, theta_1, ..., theta_n]
    """
    # Add intercept column (column of ones)
    m = X.shape[0]
    X_with_intercept = np.c_[np.ones((m, 1)), X]
    
    # Create regularization matrix A
    # A is like identity matrix but with A[0,0] = 0 (no regularization on intercept)
    n_features = X_with_intercept.shape[1]
    A = np.eye(n_features)
    A[0, 0] = 0  # Don't regularize the intercept term
    
    # Apply normal equations: θ = (X^T X + λA)^(-1) X^T y
    XtX = X_with_intercept.T @ X_with_intercept
    theta = np.linalg.inv(XtX + lambda_ridge * A) @ X_with_intercept.T @ y
    
    return theta


def ridge_gradient_descent(X, y, lambda_ridge, alpha=0.0001, num_iter=2000, verbose=False):
    """
    Ridge Regression using Gradient Descent.
    
    Gradient Descent update rule:
    θ_0 := θ_0 - α * (1/m) * Σ(h_θ(x^(i)) - y^(i))
    θ_j := θ_j - α * [(1/m) * Σ(h_θ(x^(i)) - y^(i)) * x_j^(i) + λ*θ_j]  for j >= 1
    
    Parameters:
    -----------
    X : numpy.ndarray
        Feature matrix (without intercept column)
    y : numpy.ndarray
        Target values
    lambda_ridge : float
        Regularization parameter
    alpha : float, default=0.0001
        Learning rate
    num_iter : int, default=2000
        Maximum number of iterations
    verbose : bool, default=False
        If True, print cost every 100 iterations
        
    Returns:
    --------
    theta : numpy.ndarray
        Optimal parameters [theta_0, theta_1, ..., theta_n]
    cost_history : list
        History of cost function values
    """
    # Add intercept column
    m = X.shape[0]
    X_with_intercept = np.c_[np.ones((m, 1)), X]
    n_features = X_with_intercept.shape[1]
    
    # Initialize theta
    theta = np.zeros(n_features)
    
    # Cost history
    cost_history = []
    
    for iteration in range(num_iter):
        # Compute predictions
        predictions = X_with_intercept @ theta
        
        # Compute errors
        errors = predictions - y
        
        # Compute gradients
        gradients = (1/m) * (X_with_intercept.T @ errors)
        
        # Add regularization to all parameters except theta_0 (intercept)
        regularization = np.zeros(n_features)
        regularization[1:] = lambda_ridge * theta[1:]  # Only regularize theta_1, theta_2, ..., theta_n
        gradients += regularization / m
        
        # Update theta
        theta = theta - alpha * gradients
        
        # Compute cost (optional, for monitoring)
        cost = (1/(2*m)) * np.sum(errors**2) + (lambda_ridge/(2*m)) * np.sum(theta[1:]**2)
        cost_history.append(cost)
        
        if verbose and (iteration % 100 == 0):
            print(f"Iteration {iteration}: Cost = {cost:.4f}")
    
    return theta, cost_history

