"""V11 在 V10 的候选上，用证候、功效、归经、药性和药味弱标签做小幅重排。"""

import csv
import json

import numpy as np
from scipy import sparse
from scipy.linalg import solve

from common.metrics import top_k
from common.paths import ROOT
from .v4 import row_weights
from .v10 import overlap


TYPE_WEIGHTS = {"patterns": 1., "effects": 1., "channels": .5, "nature": .30, "flavor": .30}
FLOORS = {"symptom": .035, "bridge": .055, "profile": .20, "neighbor": .025}
STRENGTH = .02


def knowledge(n_symptoms, n_herbs, omit, seed):
    """每个标签是一条超边。行按课程编号排列，症状在前，药物在后。"""
    folder = ROOT / "knowledge"
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8-sig"))
    labels = [(field, tag) for field in TYPE_WEIGHTS for tag in vocab[field]]
    columns = {label: i for i, label in enumerate(labels)}
    incidence = np.zeros((n_symptoms + n_herbs, len(labels)))
    confidence = np.full(len(incidence), -1)
    for name in ("symptoms.tsv", "herbs_a.tsv", "herbs_b.tsv"):
        offset, size = (0, n_symptoms) if name == "symptoms.tsv" else (n_symptoms, n_herbs)
        with (folder / name).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                index = int(row["id"])
                i = offset + index
                if not 0 <= index < size or confidence[i] != -1:
                    raise ValueError(f"{name} 编号越界或重复 {index}")
                confidence[i] = int(row["confidence"])
                for field in TYPE_WEIGHTS:
                    for tag in row.get(field, "").split():
                        incidence[i, columns[field, tag]] = 1.
    if not np.isin(confidence, [0, 1, 2]).all() or set(omit) - TYPE_WEIGHTS.keys():
        raise ValueError("标签置信度缺失、越界或消融组名有误")

    # 随机对照仅在各自类型内打乱整条记录，保留同一节点的标签和置信度。
    if seed is not None:
        rng = np.random.default_rng(seed)
        order = np.r_[rng.permutation(n_symptoms), n_symptoms + rng.permutation(n_herbs)]
        incidence, confidence = incidence[order], confidence[order]

    # 覆盖越广的超边权重越低。按类型独立归一化，缺失标签保持零值。
    blocks = []
    for field, weight in TYPE_WEIGHTS.items():
        block = incidence[:, [columns[field, tag] for tag in vocab[field]]]
        block = block / np.sqrt(3. + block.sum(0))
        block = block / np.maximum(np.linalg.norm(block, axis=1, keepdims=True), 1e-12)
        blocks.append(block * np.sqrt(0. if field in omit else weight))
    quality = np.array([0., .6, 1.])[confidence]
    features = np.hstack(blocks) * quality[:, None]
    return features[:n_symptoms] / np.sqrt(2.5), features[n_symptoms:] / np.sqrt(2.1)


def normalized(x):
    return x.multiply(1. / np.sqrt(np.maximum(1, x.getnnz(1)))[:, None]).tocsr()


def spd(a, b):
    return solve(a, b, assume_a="pos", check_finite=True)


def propagate(x, y, query, s, h):
    """只用训练折的真实处方学习关系，为每种药物计算四路增量。"""
    weights = row_weights(x, y, kind="xy", power=.65, size=1.)
    freq = (y.T @ weights) / weights.sum()
    features = normalized(x)
    weighted = features.T @ sparse.diags(weights)
    cross = (weighted @ y).toarray() - np.outer(np.asarray(weighted.sum(1)).ravel(), freq)
    covariance = (weighted @ features).toarray()
    q = normalized(query)

    # 症状相似性。对比加入超图先验前后的岭回归预测。
    eye = np.eye(len(s))
    kernel = eye + 2. * (s @ s.T)
    simple = spd(covariance + 12. * eye, cross)
    structured = spd(covariance + 12. * spd(kernel, eye), cross)
    scale = np.sqrt(.1 * (.025 + freq))
    symptom = (q @ (structured - simple)) / scale

    # 跨类型连接。多个症状共同激活一个标签时，增加该标签的贡献。
    total = query @ s
    pairs = .5 * np.maximum(total ** 2 - query @ (s ** 2), 0.)
    count = np.maximum(1., query.getnnz(1).astype(float))[:, None]
    activated = (total + pairs / count) / np.sqrt(count)
    bridge = activated @ h.T

    # 属性映射。学习症状标签和药物标签之间的对应关系。
    herb_code = h * np.sqrt((freq + .005)[:, None])
    decode = spd(herb_code.T @ herb_code + .025 * np.eye(h.shape[1]), h.T)
    mapping = spd(s.T @ covariance @ s + 32. * np.eye(s.shape[1]), s.T @ cross @ h)
    profile = (activated @ mapping) @ decode

    # 药物近邻。通过共享标签传播分数，排除自身并降低低频药物的影响。
    proximity = (h @ h.T) ** 2
    np.fill_diagonal(proximity, 0.)
    proximity *= (freq / (.005 + freq))[None, :]
    walk = proximity / (1. + proximity.sum(axis=1, keepdims=True))
    neighbor = (q @ (structured / scale)) @ walk.T
    return dict(symptom=symptom, bridge=bridge, profile=profile, neighbor=neighbor)


def predict(x, y, query, cols, base, mask, omit=(), seed=None):
    """返回原候选顺序的 V11 分数。omit 用于标签消融，seed 用于随机对照。"""
    s, h = knowledge(x.shape[1], y.shape[1], omit, seed)
    _, rows, inverse = np.unique(query.toarray(), axis=0, return_index=True, return_inverse=True)
    channels = propagate(x, y, query[rows], s, h)

    # 还原重复记录，以 V10 前 12 名为参照缩放各路分数，再等权融合。
    best = top_k(base, 12)
    bonus = np.zeros_like(base)
    for field, values in channels.items():
        if not np.isfinite(values).all():
            raise ValueError(f"{field} 包含非有限分数")
        candidates = values[inverse.reshape(-1, 1), cols]
        local = np.take_along_axis(candidates, best, axis=1)
        center = local.mean(axis=1, keepdims=True)
        scale = np.maximum(local.std(axis=1, keepdims=True), FLOORS[field])
        bonus += .25 * np.tanh((candidates - center) / (1.6 * scale))

    scores = base + STRENGTH * bonus * mask[:, None]
    rollback = overlap(top_k(scores), top_k(base)) < 4
    scores[rollback] = base[rollback]
    return scores


def controls(*inputs):
    """单独移除一组标签，观察排序变化。"""
    for name, omit in (("no_patterns", ("patterns",)), ("no_effects", ("effects",)),
                       ("no_channels", ("channels",)), ("no_nature_flavor", ("nature", "flavor"))):
        yield name, predict(*inputs, omit=omit)
    yield "shuffled", predict(*inputs, seed=26110581)


def permutations(inputs, truth, reference):
    """只在可能受标签影响的记录上重排，再按整个留出集的样本数计算分差。"""
    from common.metrics import evaluate

    x, y, query, cols, base, mask = inputs
    active = np.flatnonzero(mask)
    gold = truth[active]
    full = evaluate(reference, truth)[0]["f1@5"]
    original = evaluate(reference[active], gold)[1]
    trials = []
    for seed in range(26110581, 26110621):
        scores = predict(x, y, query[active], cols[active], base[active], mask[active], seed=seed)
        pred = np.take_along_axis(cols[active], top_k(scores), axis=1)
        delta = evaluate(pred, gold)[1] - original
        trials.append(float(full + delta.sum() / truth.shape[0]))
    return {"first_seed": 26110581, "f1@5": trials,
            "at_least_as_good": sum(score >= full - 1e-12 for score in trials)}
