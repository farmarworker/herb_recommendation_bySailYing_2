"""V8 对偏移和训练未见的症状，结合名称向量与症状共现做近邻平滑。"""

import numpy as np
from scipy import sparse
from scipy.special import softmax

from . import v4, v7


def target_mask(x, query, public):
    """标记测试频率达到训练频率三倍，或只在公开测试集出现的症状所在记录。"""
    train_counts = x.getnnz(0)
    public_counts = public.getnnz(0)
    ratio = (public_counts + 1.) / (train_counts * (public.shape[0] / x.shape[0]) + 1.)
    flagged = (ratio >= 3.) | ((train_counts == 0) & (public_counts > 0))
    return query[:, flagged].getnnz(1) > 0


def affinity(x, sv, public):
    """结合 BGE 名称相似度、直接共现强度和伴随症状分布相似度。"""
    centered = v7.unit(sv - sv.mean(axis=0))
    sim_bge = np.clip(centered @ centered.T, 0., 1.)
    np.fill_diagonal(sim_bge, 0.)
    co, freq, _ = v7.cooccurrence(x, public)
    direct = co / np.sqrt((freq[:, None] + 2.) * (freq[None, :] + 2.))
    direct /= np.maximum(direct.max(axis=1, keepdims=True), 1e-8)
    context = v7.unit(np.sqrt(co) / (freq[None, :] + 3.) ** .3)
    sim_ctx = np.clip(context @ context.T, 0., 1.)
    np.fill_diagonal(sim_ctx, 0.)
    names = np.where(sim_bge >= .15, sim_bge, 0.)
    joint = (names ** 1.35) * (.60 + .40 * sim_ctx) + .40 * (sim_ctx ** 1.5) + .22 * direct
    np.fill_diagonal(joint, 0.)
    return joint


def operator(x, support, sv, public):
    """每种症状保留一部分自身权重，将剩余权重分配给支持度较高的近邻。"""
    support = np.asarray(support, dtype=float).ravel()
    raw = affinity(x, sv, public)
    richer = support[None, :] > np.maximum(support[:, None] * 1.15, support[:, None] + 5.)
    # 没有满足阈值的近邻时，从支持度最高的前 10% 中选，排除自身。
    richer[~richer.any(axis=1)] = support[None, :] >= np.percentile(support, 90)
    np.fill_diagonal(richer, False)
    masked = np.where(richer & (raw > 0.), raw, -np.inf)
    gain = np.maximum(support[None, :] - support[:, None], 1.)
    reliability = gain / (gain + 25.)
    logits = masked / .06 + .35 * np.log1p(support)[None, :] + np.log(np.maximum(reliability, 1e-8))

    # 截取前 16 个邻居，边界同分时全部保留。无可用邻居的症状不变。
    valid = np.isfinite(logits).any(axis=1)
    weights = np.zeros_like(logits)
    if np.any(valid):
        sub = logits[valid]
        if sub.shape[1] > 17:
            cutoff = np.partition(sub, -16, axis=1)[:, -16][:, None]
            sub = np.where(sub >= cutoff, sub, -np.inf)
        weights[valid] = softmax(sub, axis=1)
    best = np.max(np.where(np.isfinite(masked), masked, 0.), axis=1)
    confidence = np.clip((best - .16) / .35, 0., 1.) * valid.astype(float)
    gamma = (35. / (support + 35.)) * confidence
    return sparse.diags(1. - gamma) + sparse.csr_matrix(gamma[:, None] * weights)


def predict(x, y, q, sv, hv, public, anchor, scores7):
    """在与 V7 相同的候选上，只加入平滑前后三次混合核的得分差。"""
    flagged = target_mask(x, q, public)
    scores = scores7.copy()
    if not flagged.any():
        return scores
    w = v4.row_weights(x, y, kind="xy", power=.65, size=1.)
    support = np.asarray(x.T @ w).ravel()
    edges, avg, mass = v4.grouped(x, y, w)
    prior = np.average(avg, axis=0, weights=mass)
    scale = .175 / np.sqrt(.1 * (prior[anchor.ids] + .025))
    node = v7.node_kernel(x, sv, public)
    sim = v7.similarities(edges, q, node)
    original = v7.kernel_scores(sim, mass, avg, prior, anchor.ids)
    trans = operator(x, support, sv, public)
    sim = v7.similarities((edges @ trans).tocsr(), (q @ trans).tocsr(), node)
    smoothed = v7.kernel_scores(sim, mass, avg, prior, anchor.ids)
    scores += scale * (smoothed - original) * flagged[:, None]
    if not np.isfinite(scores).all():
        raise ValueError("V8 候选得分存在非有限值")
    return scores
