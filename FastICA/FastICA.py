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
    E, d = np.linalg.eigh(sigma_x)
    E = E + 1e-10 # avoid blow up for small eigenvalues
    D_neg_half = np.diag(1.0 / np.sqrt(d))
    W_white = E @ D_neg_half @ E.T
    X_tilde = W_white @ X_centred
    sigma_tilde = W_white @ sigma_hat @ W_white.T

    return X_tilde, sigma_tilde, W_white

def nonlinearities():
    pass

def single_component_extraction():
    pass

def multiple_component_extraction():
    pass

def source_recovery():
    pass

def em_loop():
    pass