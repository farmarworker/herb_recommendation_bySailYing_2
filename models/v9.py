"""第九版 HBA-Net：从训练处方构建超图，分别用联合损失和 F1 加权损失训练。

predict(x, y, query) 的输入依次为训练症状、训练处方和待预测症状的二值 CSR
矩阵。返回两组原始得分，行随 query 排列，列与 y 一致，供第十版比较候选药。
"""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import chain, combinations, combinations_with_replacement, product

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Graph:
    nodes: np.ndarray  # 每个关联对应的节点与超边编号
    edges: np.ndarray
    weights: np.ndarray
    links: np.ndarray  # 每一列是一条有向的超边间连接


def _rows(matrix):
    matrix = sparse.csr_matrix(matrix, copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    matrix.sort_indices()
    return matrix.tolil().rows


def _parents(pattern):
    """删去一项得到直接子集。相同药物类别可重复出现。"""
    for i, item in enumerate(pattern):
        if not i or item != pattern[i - 1]:
            yield pattern[:i] + pattern[i + 1:]


def _symptoms(rows):
    """按阶数挖掘极大频繁症状集，每阶阈值取该阶全部已观察组合的平均频数。"""
    frequent = set()
    maximal = {}
    for n in range(2, max(map(len, rows), default=0) + 2):
        counts = Counter(p for row in rows for p in combinations(row, n))
        level = set()
        if counts:
            threshold = sum(counts.values()) / len(counts)
            level = {
                p for p, count in counts.items()
                if count >= threshold and (n == 2 or all(q in frequent for q in _parents(p)))
            }
        extended = {q for p in level for q in _parents(p)}
        for p in sorted(frequent - extended):
            maximal[p] = []
        if not level:
            break
        frequent = level

    orders = sorted({len(p) for p in maximal})
    for i, row in enumerate(rows):
        for n in orders:
            if n > len(row):
                break
            for pattern in combinations(row, n):
                if pattern in maximal:
                    maximal[pattern].append(i)
    return maximal


def _grow(level, classes):
    """按公共前缀合并候选，所有直接子集均频繁才进入下一阶。"""
    groups = defaultdict(list)
    for p in sorted(level):
        groups[p[:-1]].append(p[-1])
    for prefix, suffixes in groups.items():
        for i, j in combinations_with_replacement(suffixes, 2):
            pattern = prefix + (i, j)
            if pattern.count(j) > len(classes[j]):
                continue
            support = level[prefix + (i,)] & level[prefix + (j,)]
            if support and all(q in level for q in _parents(pattern)):
                yield pattern, support


def _herbs(rows, record_ids):
    """在症状集对应的处方中挖掘药物组合，用位掩码记录药物出现在哪些处方。"""
    masks = defaultdict(int)
    for bit, row_id in enumerate(record_ids):
        for h in rows[row_id]:
            masks[h] |= 1 << bit

    # 出现记录完全相同的药物归为一类，计算均值时按真实组合数计权。
    buckets = defaultdict(list)
    for h in sorted(masks):
        buckets[masks[h]].append(h)
    classes = list(buckets.values())
    candidates = {(i,): mask for i, mask in enumerate(buckets)}
    level = {}
    while candidates or level:
        total = size = 0
        for pattern, mask in candidates.items():
            multiple = math.prod(math.comb(len(classes[i]), k) for i, k in Counter(pattern).items())
            size += multiple
            total += multiple * mask.bit_count()
        threshold = max(2, total / size) if size else 2
        accepted = {p: mask for p, mask in candidates.items() if mask.bit_count() >= threshold}
        extended = {q for p in accepted for q in _parents(p)}
        for p in sorted(level.keys() - extended):
            groups = [combinations(classes[i], k) for i, k in Counter(p).items()]
            for herbs in product(*groups):
                yield tuple(sorted(chain.from_iterable(herbs))), level[p].bit_count()
        level = accepted
        candidates = dict(_grow(level, classes))


def _cap(records, eta):
    """每个节点按超边大小和支持度保留至多 eta 条，任意节点拒绝即删除整条超边。"""
    incident = defaultdict(list)
    for eid, (nodes, _, support) in enumerate(records):
        for node in nodes:
            incident[node].append((len(nodes), support, eid))
    drop = set()
    for neighbors in incident.values():
        if len(neighbors) > eta:
            drop.update(t[2] for t in sorted(neighbors, reverse=True)[eta:])
    return [r for eid, r in enumerate(records) if eid not in drop]


def build_graph(x, y, eta=600):
    """仅用训练样本构图。症状节点在前，药物节点编号加上症状词表大小。"""
    if x.shape[0] != y.shape[0] or not x.shape[0]:
        raise ValueError("训练症状和处方的记录数必须相等且非零")
    s = x.shape[1]
    base = _symptoms(_rows(x))
    herb_rows = _rows(y)
    records = [(p, len(p), len(ids)) for p, ids in base.items()]
    for symptoms, ids in base.items():
        for herbs, support in _herbs(herb_rows, ids):
            records.append((symptoms + tuple(s + h for h in herbs), len(herbs), support))
    records = _cap(records, eta)
    if not records:
        raise ValueError("训练样本中没有满足阈值的频繁症状组合")

    sizes = [len(r[0]) for r in records]
    nodes = np.fromiter(chain.from_iterable(r[0] for r in records), dtype=np.int64)
    edges = np.repeat(np.arange(len(records), dtype=np.int64), sizes)
    weights = np.array([r[1] for r in records], dtype=np.float32)
    incidence = sparse.csr_matrix(
        (np.ones(nodes.size, dtype=np.int32), (nodes, edges)), shape=(s + y.shape[1], len(records))
    )
    # 去掉自环，每个共享节点产生一条连接，重复连接各自学习独立系数。
    overlaps = (incidence.T @ incidence).tocsr()
    overlaps.setdiag(0)
    overlaps.eliminate_zeros()
    overlaps.sort_indices()
    coo = overlaps.tocoo(copy=False)
    pairs = np.stack((coo.row, coo.col)).astype(np.int64)
    return Graph(nodes, edges, weights, np.repeat(pairs, coo.data, axis=1))


class Attention(nn.Module):
    """每个注意力头只在与目标相连的来源中做归一化。"""

    def __init__(self, dim, heads):
        super().__init__()
        if dim % heads:
            raise ValueError("表示维度必须能被注意力头数整除")
        self.heads, self.width = heads, dim // heads
        self.q, self.k, self.v = (nn.Linear(dim, dim, bias=False) for _ in range(3))

    def forward(self, target, source, dst, src):
        n = target.size(0)
        q = self.q(target).view(n, self.heads, self.width)
        k = self.k(source).view(-1, self.heads, self.width)
        v = self.v(source).view(-1, self.heads, self.width)
        scores = (q[dst] * k[src]).sum(-1) / math.sqrt(self.width)
        peak = scores.new_full((n, self.heads), -torch.inf)
        peak.scatter_reduce_(0, dst[:, None].expand_as(scores), scores.detach(), "amax")
        weights = (scores - peak[dst]).exp()
        norm = scores.new_zeros(peak.shape).index_add_(0, dst, weights)
        messages = v[src] * (weights / norm[dst]).unsqueeze(-1)
        return q.new_zeros(q.shape).index_add_(0, dst, messages).flatten(1)


class EdgeConv(nn.Module):
    """超边间传递信息，每条连接独立学习权重。"""

    def __init__(self, dim, links):
        super().__init__()
        self.coefficients = nn.Parameter(torch.randn(links) * 0.01)
        self.linear = nn.Linear(dim, dim)

    def forward(self, edges, weights, links):
        count = edges.size(0)
        z = weights[:, None] * edges
        # 小图用稠密矩阵加速计算，大图用稀疏矩阵控制内存。
        if count <= 5500:
            a = z.new_zeros(count * count).index_add_(0, links, self.coefficients)
            mixed = a.view(count, count) @ self.linear(z)
        else:
            a = torch.sparse_coo_tensor(links, self.coefficients, (count, count))
            mixed = torch.sparse.mm(a, self.linear(z))
        return F.relu(z + mixed)


def mlp(dim, hidden, output):
    return nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, output))


class HBANet(nn.Module):
    """节点到超边的注意力、两层超边卷积、超边到节点的注意力和点积预测。"""

    def __init__(self, ns, nh, graph, dim=128, heads=8, hidden=64, dropout=0.2, temperature=0.2):
        super().__init__()
        self.ns = ns
        self.temperature = temperature
        self.register_buffer("node_idx", torch.as_tensor(graph.nodes, dtype=torch.long))
        self.register_buffer("edge_idx", torch.as_tensor(graph.edges, dtype=torch.long))
        self.register_buffer("weights", torch.as_tensor(graph.weights, dtype=torch.float32))
        count = len(graph.weights)
        links = graph.links
        if count <= 5500:
            links = links[0] * count + links[1]
        self.register_buffer("links", torch.from_numpy(links))
        self.initial = nn.Parameter(torch.empty(ns + nh, dim))
        nn.init.xavier_uniform_(self.initial)
        self.edge_query = nn.Parameter(torch.randn(count, dim) * 0.01)
        self.drop = nn.Dropout(dropout)
        self.to_edge = Attention(dim, heads)
        self.mix_heads = nn.Linear(dim, dim, bias=False)
        self.conv = nn.ModuleList([EdgeConv(dim, links.shape[-1]) for _ in range(2)])
        self.to_node = Attention(dim, heads)
        self.edge_norm = nn.LayerNorm(dim)
        self.node_norm = nn.LayerNorm(dim)
        self.pool = mlp(dim, dim, dim)
        self.project_s = mlp(dim, hidden, hidden)
        self.project_h = mlp(dim, hidden, hidden)
        for head in (self.project_s, self.project_h):
            for layer in head:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)

    def encode(self):
        nodes = self.drop(self.initial)
        z = self.to_edge(self.edge_query, nodes, self.edge_idx, self.node_idx)
        z = self.edge_norm(self.mix_heads(z))
        for layer in self.conv:
            z = layer(z, self.weights, self.links)
        updated = self.to_node(nodes, self.edge_norm(z), self.node_idx, self.edge_idx)
        enriched = self.node_norm(nodes + self.drop(updated))
        return enriched[:self.ns], enriched[self.ns:]

    def forward(self, x):
        symptoms, herbs = self.encode()
        pooled = (x @ symptoms) / x.sum(1, keepdim=True).clamp_min(1)
        case = self.pool(pooled)
        return case @ herbs.T, case, herbs

    def losses(self, x, y, pos, mask, neg):
        """在正例药物编号序列右侧补零，mask 区分真实位置，负例无放回抽样。"""
        logits, case, herbs = self(x)
        p, n = logits.gather(1, pos), logits.gather(1, neg)
        sizes = mask.sum(1)
        # softplus(n - p) 等价于 -log(sigmoid(p - n))，可避免直接取对数。
        pairs = F.softplus(n[:, None, :] - p[:, :, None]).mean(2)
        bpr = ((pairs * mask).sum(1) / sizes).mean()
        bce = F.binary_cross_entropy_with_logits(logits, y)
        cs = F.normalize(self.project_s(case), dim=1)
        ch = F.normalize(self.project_h(herbs), dim=1)
        sim = (cs @ ch.T) / self.temperature
        sp = sim.gather(1, pos)
        selected = torch.cat((sp.masked_fill(~mask, -torch.inf), sim.gather(1, neg)), 1)
        cl = (selected.logsumexp(1) - (sp * mask).sum(1) / sizes).mean()
        reg = sum(param.square().sum() for param in self.parameters())
        return torch.stack((bpr, bce, cl, reg))


def _tensor(matrix, device):
    return torch.from_numpy(matrix.astype(np.float32).toarray()).to(device)


def _padded(y, device):
    counts = np.diff(y.indptr)
    if counts.min() < 1 or counts.max() > y.shape[1] - 10:
        raise ValueError("每条训练处方至少包含一味药，并至少留出 10 味可选负例")
    mask = np.arange(counts.max())[None, :] < counts[:, None]
    pos = np.zeros(mask.shape, dtype=np.int64)
    pos[mask] = y.indices
    return torch.from_numpy(pos).to(device), torch.from_numpy(mask).to(device)


def _utility_targets(y):
    """按每次命中对 F1@5 的贡献加权，再对重复处方降权。"""
    labels = [tuple(row) for row in _rows(y)]
    frequency = Counter(labels)
    weights = np.array([frequency[label] ** (-0.5) for label in labels])
    sizes = y.getnnz(1)
    scale = 2 * weights / (5 + sizes)
    return y.multiply(scale[:, None] / np.mean(scale * sizes)).tocsr()


def _fit_predict(x, y, query, graph, device, *, utility):
    """两路共用训练流程和超图结构，分别初始化模型并独立更新参数。"""
    torch.manual_seed(42)
    model = HBANet(x.shape[1], y.shape[1], graph).to(device)
    if utility:
        name, epochs, batch = "V9u 加权交叉熵", 65, 1280
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01, fused=device == "cuda")
        target = _tensor(_utility_targets(y), device)
    else:
        # 原训练每 15 个 128 条的小批次共享一次图编码，按样本数累加损失。
        name, epochs, batch = "V9 联合损失", 94, 128 * 15
        optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-4, fused=device == "cuda")
        scale = torch.tensor([1.0, 0.5, 0.05, 1e-4], device=device)
        pos, mask = _padded(y, device)
        target = _tensor(y, device)

    for epoch in range(1, epochs + 1):
        model.train()
        total = torch.zeros((), device=device)
        for ids in torch.randperm(len(x), device=device).split(batch):
            optimizer.zero_grad(set_to_none=True)
            if utility:
                logits = model(x[ids])[0]
                loss = -(target[ids] * F.log_softmax(logits, dim=1)).sum(1).mean()
                total += loss.detach() * len(ids)
            else:
                labels = target[ids]
                keys = torch.rand_like(labels).masked_fill_(labels.bool(), 2.0)
                neg = keys.topk(10, largest=False, sorted=False).indices
                parts = model.losses(x[ids], labels, pos[ids], mask[ids], neg)
                loss = parts.dot(scale) * len(ids)
                total += loss.detach()
            loss.backward()
            optimizer.step()
        mean = total.item() / len(x)
        if not math.isfinite(mean):
            raise ArithmeticError(f"{name} 第 {epoch} 轮损失无效")
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"{name} 第 {epoch}/{epochs} 轮，平均损失 {mean:.5f}", flush=True)

    model.eval()
    with torch.no_grad():
        return model(query)[0].cpu().numpy()


def predict(x, y, query, device="auto"):
    """从训练数据重新拟合两路网络，返回 (v9, v9u) 两个全药物得分矩阵。"""
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device 仅支持 auto、cpu 或 cuda")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA，请用 --device cpu 或检查显卡版 PyTorch。")
    torch.set_num_threads(4)
    graph = build_graph(x, y)
    print(f"V9 使用 {device} 训练，{x.shape[0]} 条记录，{len(graph.weights)} 条超边。", flush=True)
    inputs, questions = _tensor(x, device), _tensor(query, device)
    v9 = _fit_predict(inputs, y, questions, graph, device, utility=False)
    v9u = _fit_predict(inputs, y, questions, graph, device, utility=True)
    return v9, v9u


def frozen(query, params):
    """使用原实验全量训练得到的节点向量和两层预测头，在 CPU 上重新计算 805 维分数。"""
    x = _tensor(query, "cpu")
    weights = {key: torch.from_numpy(value) for key, value in params.items()}
    pool = x @ weights["symptoms"] / x.sum(1, keepdim=True).clamp_min(1)
    hidden = F.relu(F.linear(pool, weights["w1"], weights["b1"]))
    latent = F.linear(hidden, weights["w2"], weights["b2"])
    return (latent @ weights["herbs"].T).numpy()
