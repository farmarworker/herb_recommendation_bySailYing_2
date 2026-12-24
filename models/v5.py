"""第五版：对第四版的 50 个候选药提取特征，通过折外预测训练精排网络。"""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.special import softmax

from common.data import partitions, signatures
from common.metrics import top_k
from . import v4

K = 50
SEEDS = (26110581, 2026)
EPOCHS = (5, 12, 24)
STRENGTH = .7


@dataclass
class Anchor:
    """去重后的候选列、恢复原行顺序的索引、召回对数分数和精排分数。"""
    ids: np.ndarray
    inverse: np.ndarray
    base: np.ndarray
    logits: np.ndarray

    def top(self, logits=None):
        values = self.logits if logits is None else logits
        if values.shape != self.ids.shape:
            raise ValueError("精排分数与候选无法对应")
        return take(self.ids, top_k(values))[self.inverse]


def normalized(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-10)


def log(a):
    return np.log(np.maximum(a, 1.e-7))


def take(a, ids):
    return np.take_along_axis(a, ids, axis=1)


@dataclass
class Table:
    ids: np.ndarray
    inverse: np.ndarray
    base: np.ndarray
    features: dict
    support: np.ndarray

    def labels(self, gold):
        """按真实处方长度计算每次命中对 F1 的贡献，合并相同症状记录。"""
        if gold.shape[0] != len(self.inverse):
            raise ValueError("精排标签未与样本对齐")
        hits = gold[np.arange(len(self.inverse))[:, None], self.ids[self.inverse]].toarray()
        utility = 2. / (5 + gold.getnnz(1))
        result = np.zeros_like(self.base)
        np.add.at(result, self.inverse, hits * utility[:, None])
        return result


def exact_stats(x, q, y, w):
    lookup = {s: i for i, s in enumerate(signatures(q))}
    row = np.array([lookup.get(s, -1) for s in signatures(x)])
    matched = np.flatnonzero(row >= 0)
    design = sparse.csr_matrix((w[matched], (row[matched], matched)),
                               shape=(q.shape[0], x.shape[0]))
    return (design @ y).toarray(), np.asarray(design.sum(1))


def partner_features(ids, scores, matrix):
    # 取前 12 味药作为潜在搭配，排除候选药自身。
    m = min(12, ids.shape[1])
    other = ids[:, :m]
    keep = ids[:, :, None] != other[:, None, :]
    w = scores[:, None, :m] * keep
    links = matrix[ids[:, :, None], other[:, None, :]]
    avg = (links * w).sum(2) / np.maximum(w.sum(2), 1.e-12)
    high = np.where(keep, links, -np.inf).max(2)
    return avg, high


def extract(x, y, sv, hv, public, query):
    """先去重并召回，再按候选顺序生成特征。统计处方时只使用当前训练折。"""
    _, idx, inverse = np.unique(query.toarray(), axis=0, return_index=True, return_inverse=True)
    q = query[idx]
    scores = v4.predict(x, y, q, sv, public)
    ids = top_k(scores, K).copy()
    score = np.maximum(1.e-7, take(scores, ids).astype(float))
    base = log(score)
    f = {}
    n = np.maximum(1, q.getnnz(1))[:, None]
    freq = x.getnnz(0)
    support = np.exp(np.asarray(q @ np.log1p(freq))[:, None] / n)
    w = v4.row_weights(x, y, kind="xy", power=.65, size=1.)
    yw = y.multiply(w[:, None]).tocsr()
    counts = np.asarray(yw.sum(0)).ravel()
    prior = (counts + .15) / (w.sum() + 1.)
    pop = prior[ids]
    f["log_v4"] = base
    f["raw_v4"] = score
    f["popularity"] = log(pop)
    f["support_pop"] = log(pop) / (1 + support / 70.)
    f["multi_pop"] = log(pop) * np.log(n)
    f["size_preference"] = log((y.getnnz(0)[ids] + 1.) / (counts[ids] + 1.))

    # 症状与药物的条件频率，低频时向总体频率收缩。
    sx = (x.T @ yw).toarray()
    den = np.asarray(x.T @ w).ravel()[:, None]
    rate = (sx + 40 * prior) / (den + 40)
    cond = take(q @ rate, ids) / n
    f["condition"] = log(cond)
    f["condition_lift"] = np.tanh(.6 * log(cond / pop))
    f["geometric"] = take(q @ log(rate), ids) / n
    f["sample_strength"] = log(1 + take(q @ sx, ids))
    raw = (x.T @ y).toarray()
    f["unweighted"] = log(take(q @ ((raw + 30 * prior) / (freq[:, None] + 30)), ids) / n)

    # 相同症状组合较少时，用单个症状的条件频率作补充。
    exact, mass = exact_stats(x, q, y, w)
    p_exact = (take(exact, ids) + 22 * cond) / (mass + 22)
    f["exact"] = log(p_exact / cond)
    f["seen_exact"] = (take(exact, ids) > 0).astype(float)
    f["exact_count"] = np.log1p(take(exact, ids))

    # 处方内药物共现。置零对角线，避免候选药给自己加分。
    pair = (y.T @ yw).toarray()
    expected = counts[:, None] * prior
    lift = log((pair + 4.) / (expected + 4.))
    np.fill_diagonal(lift, 0.)
    f["pair_mean"], f["pair_max"] = partner_features(ids, score, lift)
    related = (pair - expected) / np.sqrt((counts[:, None] + 20) * (counts + 20))
    np.fill_diagonal(related, 0.)
    f["corr_mean"], f["corr_max"] = partner_features(ids, score, related)
    assoc = rate - prior
    f["pair_transfer"] = take(q @ (assoc @ related), ids) / n / np.sqrt(pop + .01)

    # 根据 BGE 名称向量计算症状和药物之间的相似度。
    s = normalized(sv - sv.mean(0))
    h = normalized(hv - hv.mean(0))
    f["sem_direct"] = take(q @ (s @ h.T), ids) / np.sqrt(n)
    f["sem_raw"] = take(q @ (normalized(sv) @ normalized(hv).T), ids) / n
    sim = h @ h.T
    f["sem_pair"], f["sem_near"] = partner_features(ids, score, sim)
    np.fill_diagonal(sim, -np.inf)
    near = softmax(sim / .085, axis=1)
    f["sem_transfer"] = take(q @ (np.tanh(.6 * log(rate / prior)) @ near.T), ids) / n
    affinity = s @ s.T
    np.fill_diagonal(affinity, -np.inf)
    kernel = softmax(affinity / .1 + .35 * np.log1p(freq), axis=1)
    f["related_symptoms"] = log(take(q @ (kernel @ rate), ids) / n)

    # 汇总组合中各症状对候选药的最大与最小支持度。
    prior_smooth = (sx + 8 * prior) / (den + 8.)
    active = q.tocoo()
    local = prior_smooth[active.col[:, None], ids[active.row]]
    peak = np.zeros_like(base)
    floor = np.ones_like(base)
    np.maximum.at(peak, active.row, local)
    np.minimum.at(floor, active.row, local)
    f["plus_max"] = log(peak + .1 * pop)
    f["plus_min"] = log(floor + .1 * pop)
    f["plus_trust"] = np.sqrt(mass / (mass + 35.)) * log(cond / pop)
    f["plus_smoothed"] = log((take(exact, ids) + 60 * score) / (mass + 60) / score)

    # 只用症状构建共现图，包含公开测试集的无标签症状。
    xx = sparse.vstack([x, public], format="csr")
    co = (xx.T @ xx).toarray()
    count = np.diag(co).copy() + 2.
    np.fill_diagonal(co, 0)
    g = np.sqrt(co) / np.sqrt(count)
    graph = g / np.maximum(g.sum(1, keepdims=True), 1.e-9)
    context = graph @ (prior_smooth - prior) + prior
    f["plus_context"] = log(take(q @ context, ids) / n)

    # 低秩平滑抑制症状与药物关联中的噪声。
    std = np.sqrt(prior + .003)
    scaled = (sx - den * prior) / np.sqrt(den + 20) / std
    values, u = np.linalg.eigh(scaled @ scaled.T)
    shrunk = (u * (values / (values + 1100.))) @ (u.T @ scaled)
    prediction = shrunk * std / np.sqrt(den + 20)
    f["plus_latent"] = np.arcsinh(take(q @ prediction, ids) / np.sqrt(n) / pop)
    f["plus_support"] = np.broadcast_to(np.log1p(mass), ids.shape)
    return Table(ids, inverse, base, f, support), q


def network_input(t):
    """按固定的特征顺序拼接各候选药的特征和症状支持度。"""
    mat = np.stack(list(t.features.values()), axis=2)
    context = np.broadcast_to(np.log1p(t.support), t.ids.shape)
    return np.concatenate([mat, context[:, :, None]], axis=2).astype(np.float32)


def stages(tables, targets, query, seed):
    """训练交叉网络，用列表交叉熵学习对召回分数的修正量。"""
    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    x = np.concatenate([network_input(t) for t in tables])
    mu = x.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    sd = x.std(axis=(0, 1), dtype=np.float64).astype(np.float32).clip(min=1e-5)
    x = torch.from_numpy(np.clip((x - mu) / sd, -4, 4))
    z = torch.from_numpy(np.clip((network_input(query) - mu) / sd, -4, 4))
    base = torch.tensor(np.concatenate([t.base for t in tables]), dtype=torch.float32)
    y = torch.tensor(np.concatenate(targets), dtype=torch.float32)
    y = y / (1 + y.sum(1, keepdim=True)) ** .3
    y = y / y.sum(1).mean()
    width = x.shape[2]

    class Scorer(nn.Module):
        def __init__(self):
            super().__init__()
            self.cross = nn.Linear(width, width)
            self.deep = nn.Sequential(nn.Linear(width, 32), nn.SiLU(), nn.Dropout(.15))
            self.head = nn.Linear(width + 32, 1, bias=False)

        def forward(self, a):
            crossed = a * self.cross(a) + a
            return self.head(torch.cat([crossed, self.deep(a)], dim=-1)).squeeze(-1)

    net = Scorer()
    nn.init.zeros_(net.head.weight)
    optim = torch.optim.AdamW(net.parameters(), lr=.006, weight_decay=.06)
    for epoch in range(1, max(EPOCHS) + 1):
        net.train()
        for ids in torch.randperm(len(x)).split(384):
            logits = base[ids] + net(x[ids])
            loss = -(y[ids] * logits.log_softmax(1)).sum(1).mean()
            optim.zero_grad()
            loss.backward()
            optim.step()
        if epoch in EPOCHS:
            net.eval()
            with torch.no_grad():
                yield net(z).numpy().astype(float)


def training_folds(y, train):
    """在训练行内部交叉拟合，保持相同处方不跨折。"""
    fold = np.full(y.shape[0], -1, dtype=int)
    for name, _, val in partitions(y):
        fold[val] = 0 if name == "audit" else int(name[-1])
    if (fold < 0).any():
        raise ValueError("折划分不完整")
    for number in np.unique(fold[train]):
        mask = fold[train] == number
        left, held = train[~mask], train[mask]
        if not len(left) or set(signatures(y[left])).intersection(signatures(y[held])):
            raise ValueError("训练处方为空或跨折重复")
        yield left, held


def compute(d, sv, hv, train, query):
    """返回候选、精排分数及去重后的症状矩阵，供后续版本继续调整。"""
    tables, labels = [], []
    folds = list(training_folds(d.Y, train))
    for i, (left, held) in enumerate(folds, 1):
        print(f"第四版召回，第 {i}/{len(folds)} 折", flush=True)
        table, _ = extract(d.X[left], d.Y[left], sv, hv, d.X_test, d.X[held])
        tables.append(table)
        labels.append(table.labels(d.Y[held]))

    print(f"第四版召回，完整训练部分 {len(train)} 条", flush=True)
    final, unique_query = extract(d.X[train], d.Y[train], sv, hv, d.X_test, query)
    print("第五版精排，平均两组随机种子和三个训练轮次的结果", flush=True)
    outputs = []
    for seed in SEEDS:
        outputs.extend(stages(tables, labels, final, seed))
    logits = final.base + STRENGTH * np.mean(outputs, axis=0)
    return Anchor(final.ids, final.inverse, final.base, logits), unique_query
