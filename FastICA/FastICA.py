import numpy as np

def centre(X):
    # remove mean so ICA model assumption holds
    mean = np.mean(X, axis=1)
    X_centred = X - mean[:, None]
    return X_centred, mean

def kalman_filter(X):
    n, T = X.shape
    F = np.identity(n)
    H = np.identity(n)
    Q = np.identity(n) * 0.01
    R = np.identity(n) * 0.01
    s_est = np.zeros(n)
    P = np.identity(n)
    residuals = np.zeros((n, T))
    
    for time in range(T):
        s_est = F @ s_est
        P = F @ P @ F.T + Q
        innovation = X[:, time] - H @ s_est
        innovation_cov = H @ P @ H.T + R
        # kalman_gain = P @ H.T @ np.linalg.inv(innovation_cov)
        kalman_gain = P @ H.T @ np.linalg.solve(innovation_cov, np.identity(n))
        s_est = s_est + kalman_gain @ innovation
        P = (np.identity(n) - kalman_gain @ H) @ P

        residuals[:, time] = X[:, time] - H @ s_est

    sigma_hat = (1/T) * residuals @ residuals.T

    return sigma_hat, residuals


def quasi_whitening(X_centred, sigma_hat):
    n, T = X_centred.shape
    sigma_x = (1/T) * X_centred @ X_centred.T
    d, E = np.linalg.eigh(sigma_x)
    d = d + 1e-10 # avoid blow up for small eigenvalues
    D_neg_half = np.diag(1.0 / np.sqrt(d))
    W_white = E @ D_neg_half @ E.T
    X_tilde = W_white @ X_centred
    sigma_tilde = W_white @ sigma_hat @ W_white.T

    return X_tilde, sigma_tilde, W_white


def nonlinearities(u):
    g_u = np.tanh(u)
    g_prime_u = 1 - g_u ** 2

    # g_u = u * exp(-u ** 2 / 2) # more robust to outliers
    # g_prime_u = (1 - u ** 2) * exp(-u ** 2 / 2)

    return g_u, g_prime_u


def single_component_extraction(X_tilde, sigma_tilde):
    n, T = X_tilde.shape
    # find demixing vector to maximise non-Gaussianity
    w = np.random.randn(X_tilde.shape[0])
    w = w / np.linalg.norm(w)
    for _ in range(500):
        y = X_tilde.T @ w
        g_y, g_prime_y = nonlinearities(y)
        term1 = (1/T) * X_tilde @ g_y
        e_g_prime_y = (1/T) * np.sum(g_prime_y)
        B = (np.identity(n) + sigma_tilde) * e_g_prime_y
        w_new = term1 - B @ w
        w_new = w_new / np.linalg.norm(w_new)
        if abs(np.dot(w_new, w)) > 1 - 1e-6:
            return w_new
        w = w_new


def multiple_component_extraction():
    pass

def source_recovery():
    pass

def em_loop():
    pass