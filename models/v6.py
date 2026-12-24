"""第六版：根据训练集和公开测试集的症状分布差异，校正第五版的药物先验。"""
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit

from . import v4


def normalize(w):
    if w.ndim != 1 or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("样本权重必须有限且为正数")
    return w / w.mean()


def domain_weights(x, public):
    """两组样本各占一半总权重，用逻辑回归估计测试与训练的症状密度比。"""
    n, m = x.shape[0], public.shape[0]
    if x.shape[1] != public.shape[1] or min(n, m) == 0:
        raise ValueError("需提供非空且特征维度匹配的两组症状")

    def design(a):
        length = np.log1p(a.getnnz(axis=1))[:, None]
        return sparse.hstack([a, length, np.ones((a.shape[0], 1))], format="csr")

    train = design(x)
    combined = sparse.vstack([train, design(public)], format="csr")
    labels = np.r_[np.zeros(n), np.ones(m)]
    weights = np.r_[np.full(n, .5 / n), np.full(m, .5 / m)]

    def objective(beta):
        z = combined @ beta
        loss = np.dot(weights, np.logaddexp(0, z) - labels * z) + .0005 * np.dot(beta[:-1], beta[:-1])
        grad = np.asarray(combined.T @ (weights * (expit(z) - labels))).ravel()
        grad[:-1] += .001 * beta[:-1]
        return loss, grad

    fit = minimize(objective, np.zeros(combined.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 300, "ftol": 1e-12})
    if not fit.success:
        raise RuntimeError(f"分布分类器未收敛，{fit.message}")
    ratio = np.exp(np.clip(train @ fit.x, -10, 10))
    return normalize(np.clip(ratio, .25, 4))


def predict(x, y, public, anchor):
    """对所有去重查询的 50 个候选加上 0.1 倍的对数先验变化。"""
    original = v4.row_weights(x, y, kind="xy", power=.65, size=1.)
    adapted = normalize(original * domain_weights(x, public))

    def frequency(weights):
        return (np.asarray(y.T @ weights).ravel() + .1) / (weights.sum() + 1.)

    change = np.log(frequency(adapted) / frequency(original))
    return anchor.logits + .1 * change[anchor.ids]
