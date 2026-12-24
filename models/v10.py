"""V10 以 V7 为基础，按症状组合是否见过、频率是否偏移来融合 V8 和 V9。"""

import numpy as np

from common.metrics import top_k
from common.data import signatures


MARGIN = .02


def overlap(a, b):
    """每行两个推荐集合中相同药物的数量。"""
    return (a[:, :, None] == b[:, None, :]).any(2).sum(1)


def predict(x, query, table):
    """返回 50 个候选的分数，以及留给 V11 修正的未见、无偏移组合。"""
    known = set(signatures(x))
    seen = np.array([key in known for key in signatures(query)], dtype=bool)
    target = np.asarray(table["target_mask"], dtype=bool)
    scores = table["v7"].astype(np.float64)
    if seen.shape != target.shape or seen.shape != (len(scores),):
        raise ValueError("查询记录、偏移标记与候选行数不匹配")
    order = top_k(scores, 6)

    # 见过且有偏移的组合直接用 V8，但前五名最多替换一味药。
    active = np.flatnonzero(seen & target)
    semantic = table["v8"][active].astype(np.float64)
    keep = overlap(top_k(semantic), order[active, :5]) >= 4
    scores[active[keep]] = semantic[keep]

    # 见过且无偏移的组合，只有两套 V9 分数都支持且差距很小时才提升第六名。
    rows = np.arange(len(scores))
    fifth, sixth = order[:, 4], order[:, 5]
    gap = scores[rows, fifth] - scores[rows, sixth]
    switch = seen & ~target & (gap < MARGIN)
    for key in ("v9", "v9u"):
        vote = table[key]
        switch &= vote[rows, sixth] > vote[rows, fifth]
    selected = rows[switch]
    right = sixth[switch]
    floor = np.nextafter(scores[selected, fifth[switch]], np.inf)
    scores[selected, right] = np.maximum(scores[selected, right] + MARGIN, floor)
    return scores, ~seen & ~target
