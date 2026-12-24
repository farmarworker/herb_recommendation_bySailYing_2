"""The official metric is the mean of per-prescription F1@5."""
import numpy as np


def top_k(scores, k=5):
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape[1] < k or k < 1:
        raise ValueError("得分必须为二维矩阵，候选药物数不能少于 k")
    if not np.isfinite(scores).all():
        raise ValueError("推荐得分包含 NaN 或无穷大")
    # Columns are sorted by numeric item_id. Stable ties prefer the smaller ID.
    return np.argsort(-scores, axis=1, kind="stable")[:, :k]


def evaluate(predictions, truth):
    pred = np.asarray(predictions, dtype=int)
    if pred.ndim != 2 or len(pred) != truth.shape[0] or not len(pred):
        raise ValueError("预测与真实处方的行数不匹配，或为空")
    if pred.min() < 0 or pred.max() >= truth.shape[1]:
        raise ValueError("预测药物索引越界")
    if any(len(set(row)) != len(row) for row in pred):
        raise ValueError("同一处方中的推荐药物不能重复")
    k = pred.shape[1]
    gathered = truth[np.arange(len(pred))[:, None], pred]
    relevant = np.asarray(gathered.toarray() if hasattr(gathered, "toarray") else gathered, dtype=float)
    hits = relevant.sum(axis=1)
    sizes = np.asarray(truth.sum(axis=1)).ravel()
    precision = hits / k
    recall = np.divide(hits, sizes, out=np.zeros_like(hits), where=sizes > 0)
    f1 = 2 * hits / (k + sizes)
    discounts = 1 / np.log2(np.arange(2, k + 2))
    ideal = np.asarray([discounts[:min(int(n), k)].sum() for n in sizes])
    dcg = relevant @ discounts
    ndcg = np.divide(dcg, ideal, out=np.zeros_like(dcg), where=ideal > 0)
    return {f"precision@{k}": float(precision.mean()),
            f"recall@{k}": float(recall.mean()), f"f1@{k}": float(f1.mean()),
            f"ndcg@{k}": float(ndcg.mean()), "users": len(pred)}, f1


def cluster_bootstrap(values, groups, seed=2026, repeats=1000):
    grouped = {}
    for value, group in zip(values, groups):
        grouped.setdefault(group, []).append(float(value))
    sums = np.asarray([sum(v) for v in grouped.values()])
    counts = np.asarray([len(v) for v in grouped.values()])
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(repeats):
        idx = rng.integers(0, len(sums), len(sums))
        means.append(sums[idx].sum() / counts[idx].sum())
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def summarize(predictions, truth, query, key):
    """所有方法在同一批留出记录上评分，按完整处方和症状组合做配对抽样。"""
    from .data import signatures

    measured = {name: evaluate(pred, truth) for name, pred in predictions.items()}
    metrics = {name: pair[0] for name, pair in measured.items()}
    report = {"rows": truth.shape[0], "metrics": metrics, "paired": {}}
    for ref in ("v7", "v10"):
        if ref == key or ref not in predictions:
            continue
        delta = measured[key][1] - measured[ref][1]
        changed = np.sort(predictions[key]) != np.sort(predictions[ref])
        report["paired"][ref] = {
            "delta": float(delta.mean()), "changed": int(changed.any(1).sum()),
            "better": int((delta > 0).sum()), "worse": int((delta < 0).sum()),
            "label_ci95": cluster_bootstrap(delta, signatures(truth), seed=26110581, repeats=3000),
            "symptom_ci95": cluster_bootstrap(delta, signatures(query), seed=26110581, repeats=3000),
        }
    return report
