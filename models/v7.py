"""V7 在 V5 候选上叠加症状集合核和同方三药传播，保持候选顺序不变。"""

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from . import v4


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)


def cooccurrence(x, public):
    """按每条记录的症状数折算共现次数，只用训练与公开测试的症状。"""
    incidence = sparse.vstack([x, public], format="csr").astype(float)
    degree = np.maximum(1., incidence.getnnz(1))
    co = (incidence.T @ sparse.diags(1. / degree) @ incidence).toarray()
    freq = np.diag(co).copy()
    np.fill_diagonal(co, 0.)
    return co, freq, incidence.getnnz(0)


def node_kernel(x, sv, public):
    co, _, counts = cooccurrence(x, public)
    context = unit(np.sqrt(co) / (counts + 5.) ** .25)
    names = unit(sv - sv.mean(0))
    return np.eye(x.shape[1]) + .25 * (names @ names.T) + .25 * (context @ context.T)


def similarities(edges, query, node):
    """计算症状集合之间的余弦相似度，列只对应训练记录。"""
    edge = sparse.vstack([edges, query], format="csr").astype(float)
    features = edge @ node
    norm2 = np.asarray(edge.multiply(features).sum(1)).ravel()
    scaled = sparse.diags(1 / np.sqrt(np.maximum(norm2, 1e-12))) @ edge
    return (scaled @ node) @ scaled[:edges.shape[0]].T


def kernel_scores(sim, mass, means, prior, ids, *, linear=False):
    """用集合的加权样本量调整岭回归惩罚，输出 V5 候选对应的分数。"""
    m = len(mass)
    kernel = sim.copy() if linear else .65 * sim + .35 * sim ** 3
    kernel[:m].flat[::m + 1] += 8. / mass
    factor = cho_factor(kernel[:m], check_finite=False)
    alpha = cho_solve(factor, means - prior, check_finite=False)
    return np.take_along_axis(prior + kernel[m:] @ alpha, ids, axis=1)


def messages(y, weights, seeds, block=64):
    """分批计算同方单味药和两味药共同提供的支持，排除目标药自己。"""
    inc = y.astype(np.float64).tocsr()
    if seeds.ndim != 2 or seeds.shape[1] != inc.shape[1] or block < 1:
        raise ValueError("种子矩阵、超图药物维度或分块大小不正确")
    degree = np.maximum(1., inc.T @ weights)
    size = inc.getnnz(1) - 1 + 3.  # 除去自身，另加 3 个零值以减弱短处方的影响
    single = inc.T.multiply(weights / size).tocsr()
    pair = inc.T.multiply(2. * weights / (size * (size - 1.))).tocsr()
    single_mass = np.asarray(single.sum(1)).ravel()
    pair_mass = np.asarray(pair.sum(1)).ravel()
    first = np.empty_like(seeds, dtype=float)
    second = np.empty_like(seeds, dtype=float)
    for start in range(0, len(seeds), block):
        rows = slice(start, start + block)
        f = seeds[rows]
        total = inc @ f.T
        # 每张处方中不同两味药的乘积之和，再剔除包含目标药的组合。
        pairs = .5 * (total ** 2 - inc @ (f.T ** 2))
        one = (single @ total).T - single_mass * f
        two = (pair @ pairs).T - f * ((pair @ total).T - pair_mass * f)
        first[rows] = np.maximum(0., one) * 1.5 / degree
        second[rows] = np.maximum(0., two) * 1.5 ** 2 / degree
    return first, second


def propagation(y, weights, anchor):
    """以精排分数为起点，比较同方两味药与单味药给出的支持。"""
    ids = anchor.ids
    freq = (y.T @ weights) / weights.sum()
    p = freq[ids]
    raw = np.exp(anchor.logits - anchor.logits.max(axis=1, keepdims=True)) / np.sqrt(p + .005)
    values = raw / np.maximum(1e-7, (raw * p).sum(1, keepdims=True))
    seeds = np.zeros((len(ids), y.shape[1]), dtype=float)
    np.put_along_axis(seeds, ids, values, axis=1)
    one, two = messages(y, weights, seeds)
    one = np.take_along_axis(one, ids, axis=1)
    two = np.take_along_axis(two, ids, axis=1)
    return np.log(.5 + two) - np.log(.5 + one)


def predict(x, y, q, sv, hv, public, anchor):
    """q 为去重后的症状集合，anchor 为同一顺序的 V5 候选及其得分。"""
    ids = anchor.ids
    if ids.shape != anchor.logits.shape or ids.shape[0] != q.shape[0]:
        raise ValueError("候选得分与查询记录不匹配")
    w = v4.row_weights(x, y, kind="xy", power=.65, size=1.)
    edges, avg, mass = v4.grouped(x, y, w)
    prior = np.average(avg, axis=0, weights=mass)
    sim = similarities(edges, q, node_kernel(x, sv, public))
    delta = kernel_scores(sim, mass, avg, prior, ids) - kernel_scores(sim, mass, avg, prior, ids, linear=True)
    pop = prior[ids] + .025
    stable = .175 * (delta / pop) * np.sqrt(pop / .1)

    # 频率偏移时关闭集合核修正；同方传播只调整多症状记录。
    ratio = (public.getnnz(0) + 1.) / (x.getnnz(0) * public.shape[0] / x.shape[0] + 1.)
    ordinary = q[:, ratio >= 3.].getnnz(1) == 0
    scores = anchor.logits.copy()
    scores += stable * ordinary[:, None]
    scores += .15 * (propagation(y, w, anchor) * (q.getnnz(1) > 1)[:, None])
    if not np.isfinite(scores).all():
        raise ValueError("V7 候选得分存在非有限值")
    return scores
