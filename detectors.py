"""Detector pool with a uniform rank-score interface, plus the IF+AE hybrid."""
import numpy as np
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.neural_network import MLPRegressor

def detector_pool(X, contamination=0.03, seed=42):
    """Return dict of raw anomaly scores (higher = more anomalous)."""
    S = {}
    if_ = IsolationForest(n_estimators=200, contamination=contamination,
                          random_state=seed).fit(X)
    S["IF"] = -if_.decision_function(X)
    lof = LocalOutlierFactor(n_neighbors=35, contamination=contamination)
    lof.fit_predict(X)
    S["LOF"] = -lof.negative_outlier_factor_
    S["OC-SVM"] = -OneClassSVM(kernel="rbf", nu=contamination,
                               gamma="scale").fit(X).decision_function(X)
    n, d = X.shape
    U = np.zeros_like(X)
    for j in range(d):
        r = stats.rankdata(X[:, j]) / n
        U[:, j] = -np.log(np.minimum(r, 1 - r).clip(1e-6))
    S["ECOD"] = U.sum(1)
    ae = MLPRegressor(hidden_layer_sizes=(8, 3, 8), max_iter=400,
                      random_state=seed).fit(X, X)
    S["AE"] = ((X - ae.predict(X)) ** 2).mean(1)
    return S

def rank_normalize(scores):
    return {k: stats.rankdata(v) / len(v) for k, v in scores.items()}

def hybrid_if_ae(rank_scores):
    """Mechanism-paired hybrid: rank mean of Isolation Forest + autoencoder."""
    return (rank_scores["IF"] + rank_scores["AE"]) / 2
