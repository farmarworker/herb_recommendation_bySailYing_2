"""JSON output and strict course-submission validation shared by all versions."""
import csv
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from .data import HASHES, Dataset, parse_ids, read_csv
from .paths import ROOT


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def validate_submission(path, data: Dataset):
    rows = read_csv(Path(path), ("user_id", "item_ids"))
    if rows and set(rows[0]) != {"user_id", "item_ids"}:
        raise ValueError("提交只能包含 user_id,item_ids 两列")
    if [row["user_id"].strip() for row in rows] != data.test_users:
        raise ValueError("提交用户必须与 test.csv 完全一致且顺序相同")
    known = set(data.items)
    for row in rows:
        # parse_ids deduplicates: length catches duplicates and wrong list sizes.
        raw = json.loads(row["item_ids"])
        if not isinstance(raw, list) or len(raw) != 5 or any(type(x) is not int for x in raw):
            raise ValueError("item_ids 必须为恰好 5 个整数的 JSON 列表")
        values = parse_ids(row["item_ids"])
        if len(values) != 5 or not set(values) <= known:
            raise ValueError(f"用户 {row['user_id']} 的中药 ID 重复或不在候选集合中")
    return {"rows": len(rows), "valid": True, "items_per_user": 5}



def write_submission(path, data, pred, version):
    encoding = "utf-8" if version == 9 else "utf-8-sig"
    with path.open("x", encoding=encoding, newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["user_id", "item_ids"])
        for uid, cols in zip(data.test_users, pred, strict=True):
            ids = [int(data.items[j]) for j in cols]
            writer.writerow([uid, json.dumps(ids, separators=(",", ":"))])
    return {"validation": validate_submission(path, data),
            "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def cache_file(part):
    """只在内存中打开指定缓存，文件内容必须与原件一致。"""
    with zipfile.ZipFile(ROOT / "cache.zip") as archive:
        raw = archive.read(f"{part}.npz")
    if hashlib.sha256(raw).hexdigest() != HASHES["cache"][part]:
        raise ValueError(f"{part} 缓存校验失败")
    return np.load(io.BytesIO(raw), allow_pickle=False)


def read_cache(part, data, train, users, mask):
    """核对当前划分的训练记录、查询记录、候选药及偏移标记。"""
    with cache_file(part) as table:
        for key, expected in (("user_ids", users), ("target_mask", mask),
                              ("train_ids", np.asarray(data.users, dtype=int)[train])):
            if not np.array_equal(table[key], expected):
                raise ValueError(f"{part} 缓存的 {key} 与当前数据不符")
        ids = table["candidate_item_ids"]
        items = np.asarray(data.items, dtype=int)
        cols = np.searchsorted(items, ids)
        if (ids.shape != (len(users), 50) or np.any(cols >= len(items))
                or not np.array_equal(items[cols], ids) or np.any(np.diff(np.sort(cols)) == 0)):
            raise ValueError("候选药物编号缺失、越界或重复")
        result = {"cols": cols, "target_mask": mask}
        for key in ("v7", "v8", "v9", "v9u"):
            values = table[key]
            if values.shape != cols.shape or not np.isfinite(values).all():
                raise ValueError(f"{key} 候选得分异常")
            result[key] = values
    return result
