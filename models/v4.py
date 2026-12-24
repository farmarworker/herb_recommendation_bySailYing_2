"""第四版：融合八个多标签网络，用岭回归估计的药物先验校准召回分数。"""
from collections import Counter

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from common.data import signatures


# 先在每个网络内平均各轮预测，再对八个网络等权平均。顺序影响浮点累加。
SHORT = (15, 25)
LONG = (10, 15, 20, 25, 30)
CONFIG = {
    "models": {
        "light": SHORT, "utility": SHORT, "smooth": SHORT, "local": SHORT,
        "resid": LONG, "labels": LONG, "latent": LONG, "stable": LONG,
    },
    "calibration": {"ridge_reg": 60, "rare": 0.1, "threshold": 100, "common": -0.05},
}
PARAMETERS = {
    "light": dict(semantic=.35, graph=.25, size=1., power=.35, seed=1214, width=192),
    "utility": dict(semantic=.5, graph=.4, size=1., power=.7, seed=1213),
    "smooth": dict(semantic=.7, graph=.4, size=.5, power=.7, seed=1216, dropout=.45, width=192),
    "local": dict(semantic=.5, graph=.4, size=.7, power=.7, locality=1.8, seed=1215),
    "resid": dict(semantic=.25, graph=.5, size=1., power=.55, seed=1218, leak=.25, width=192),
    "labels": dict(semantic=.4, graph=.6, size=.9, power=.6, seed=1217, latent=True),
    "latent": dict(semantic=.6, graph=.25, size=.4, power=.8, seed=1219, latent=True, leak=.1),
    "stable": dict(semantic=.4, graph=.25, size=.8, power=.8, seed=1220, length=.7, dropout=.35),
}


def row_weights(x, y, kind="xy", power=1., size=0., locality=0.):
    """降低重复样本的影响，并根据处方长度调整权重。"""
    keys = signatures(y)
    if kind == "xy":
        keys = list(zip(signatures(x), keys))
    counts = Counter(keys)
    w = np.array([counts[key] ** (-power) for key in keys])
    w *= (10. / (5 + y.getnnz(1))) ** size
    if locality:
        # 降低在相邻处方中过度重复出现的样本权重。
        from scipy.ndimage import uniform_filter1d
        z = y.toarray().astype(np.float32)
        p = z.mean(0)
        excess = np.zeros(len(w))
        for width in (41, 161):
            local = uniform_filter1d(z, width, axis=0, mode="reflect")
            delta = (local - p - 2 * np.sqrt((p + .01) / width)).clip(min=0)
            excess = np.maximum(excess, (z * delta).max(1))
        w *= np.exp(-locality * excess)
    return w / w.mean()


def symptom_map(x, vectors, extra=None, semantic=1., graph=0.):
    """拼接症状编号、中心化的名称向量和共现信息。"""
    arrays = [np.eye(x.shape[1])]
    if semantic:
        centered = vectors - vectors.mean(axis=0)
        arrays.append(semantic * centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-8))
    if graph:
        a = x if extra is None else sparse.vstack([x, extra], format="csr")
        together = (a.T @ a).toarray()
        freq = np.diag(together).copy()
        np.fill_diagonal(together, 0)
        context = np.sqrt(together) / (freq[None, :] + 5.) ** .25
        context /= np.sqrt(1 + (context ** 2).sum(axis=1, keepdims=True))
        arrays.append(graph * context)
    return np.concatenate(arrays, axis=1)


def design(x, length=.5):
    n = np.maximum(1, x.getnnz(1))
    return sparse.hstack([sparse.diags(n ** (-length)) @ x, np.log(n)[:, None],
                          np.ones((x.shape[0], 1))], format="csr")


def grouped(x, y, w):
    """合并相同症状的记录。保留加权标签均值和总权重，使二元交叉熵不变。"""
    lookup = {}
    first, group = [], []
    for i, key in enumerate(signatures(x)):
        if key not in lookup:
            lookup[key] = len(first)
            first.append(i)
        group.append(lookup[key])
    m = sparse.csr_matrix((w, (group, np.arange(len(group)))), shape=(len(first), len(group)))
    mass = np.asarray(m.sum(axis=1)).ravel()
    return x[first], (m @ y).toarray() / mass[:, None], mass


def fit_network(x, y, q, vectors, extra, *, epochs, seed=1213, kind="xy", power=1.,
                size=0., semantic=1., graph=0., length=.5, dropout=.25, width=128,
                locality=0., latent=False, leak=0.):
    """训练单个网络，只在指定轮次输出各候选药的分数。"""
    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    w = row_weights(x, y, kind, power, size, locality)
    table = torch.tensor(symptom_map(x, vectors, extra, semantic, graph), dtype=torch.float32)
    grouped_x, avg, mass = grouped(x, y, w)
    a = torch.tensor(design(grouped_x, length).toarray(), dtype=torch.float32)
    query = torch.tensor(design(q, length).toarray(), dtype=torch.float32)
    target = torch.tensor(avg, dtype=torch.float32)
    weights = torch.tensor(mass / mass.mean(), dtype=torch.float32)
    prior = torch.tensor(np.asarray(y.T @ w).ravel() / w.sum(), dtype=torch.float32)
    bias = torch.logit(prior.clamp(.0001, .9999))

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(table.shape[1], width, bias=False)
            self.offset = nn.Parameter(torch.zeros(2, width))
            activation = nn.LeakyReLU(leak) if leak else nn.ReLU()
            self.out = nn.Sequential(activation, nn.Dropout(dropout), nn.Linear(width, y.shape[1]))
            if latent:
                # 仅使用训练折内的药物共现关系初始化输出层。
                prior_np = np.asarray(y.T @ w).ravel() / w.sum()
                cov = (y.T @ sparse.diags(w) @ y).toarray() / w.sum() - np.outer(prior_np, prior_np)
                stdev = np.sqrt(prior_np + .003)
                vals, u = np.linalg.eigh(cov / np.outer(stdev, stdev))
                initial = u[:, -width:] * np.sqrt(vals[-width:].clip(min=0))
                with torch.no_grad():
                    self.out[-1].weight.copy_(torch.tensor(initial * .8, dtype=torch.float32))

        def forward(self, s):
            codes = torch.cat([self.encoder(table), self.offset], dim=0)
            return self.out(s @ codes) + bias

    net = Network()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.015, weight_decay=.02)
    for epoch in range(1, max(epochs) + 1):
        net.train()
        for indices in torch.randperm(len(a)).split(1024):
            loss = nn.functional.binary_cross_entropy_with_logits(
                net(a[indices]), target[indices], reduction="none")
            optimizer.zero_grad()
            (loss.mean(1) * weights[indices]).mean().backward()
            optimizer.step()
        if epoch in epochs:
            net.eval()
            with torch.no_grad():
                scores = torch.sigmoid(net(query)).numpy()
            yield scores


def fit_ridge(x, y, q, vectors, extra, reg):
    """用固定参数的岭回归估计药物先验，以便校准召回分数。"""
    w = row_weights(x, y, power=.6, size=1.)
    a = design(x)
    phi = symptom_map(x, vectors, extra, semantic=.5, graph=.4)
    penalty = np.eye(a.shape[1])
    penalty[:-2, :-2] = np.linalg.inv(phi @ phi.T)
    penalty[-1, -1] = 1.e-10
    wa = a.T @ sparse.diags(w)
    gram = (wa @ a).toarray() + reg * penalty
    rhs = (wa @ y).toarray()
    coef = cho_solve(cho_factor(gram), rhs)
    return design(q) @ coef


def prior_power(x, q, scale, threshold, common=-.05):
    """按各症状出现次数的几何平均值调整校准力度，并折算至完整训练集大小。"""
    counts = x.getnnz(0) * (27012 / x.shape[0])
    support = np.exp(np.asarray(q @ np.log(counts + 1)).ravel() / np.maximum(q.getnnz(1), 1))
    return common + (scale - common) / (1 + (support / threshold) ** 2)


def predict(x, y, query, vectors, extra, config=None):
    """返回每条查询对所有药物的分数，extra 仅含公开测试症状。"""
    if config is None:
        config = CONFIG
    _, idx, rev = np.unique(query.toarray(), axis=0, return_index=True, return_inverse=True)
    q = query[idx]
    members = []
    for name, epochs in config["models"].items():
        checkpoints = list(fit_network(x, y, q, vectors, extra, epochs=epochs, **PARAMETERS[name]))
        members.append(np.mean(checkpoints, axis=0))
    scores = (sum(members[:4]) + sum(members[4:])) / len(members)
    params = config["calibration"]
    smooth = fit_ridge(x, y, q, vectors, extra, reg=params["ridge_reg"]).astype(np.float32)
    popularity = np.maximum(.001, smooth.mean(0))
    b = prior_power(x, q, params["rare"], params["threshold"], params["common"])
    return (scores * popularity ** b[:, None])[rev]
