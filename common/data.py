"""Read the course CSV schema without assuming consecutive IDs."""
from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse

from .paths import DATA_DIR, ROOT

HASHES = json.loads(Path(__file__).with_name("hashes.json").read_text(encoding="utf-8"))
COURSE_HASHES = HASHES["course"]
VECTORS = ROOT / "data/pretrained"
FILES = ("user_features.csv", "items.csv", "symptoms.csv",
         "train_interactions.csv", "test.csv")


def read_csv(path: Path, required: tuple[str, ...]) -> list[dict]:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"无法解码 CSV: {path}")
    reader = csv.DictReader(io.StringIO(text))
    headers = [h.strip() for h in (reader.fieldnames or [])]
    if len(headers) != len(set(headers)) or not set(required) <= set(headers):
        raise ValueError(f"{path.name} 必须包含不重复的列 {required}，实际为 {headers}")
    reader.fieldnames = headers
    rows = list(reader)
    if any(None in row or any(row.get(k) is None for k in required) for row in rows):
        raise ValueError(f"{path.name} 有列数不一致的行；列表字段应按 CSV 规则加引号")
    return rows


def identifier(value) -> str:
    if isinstance(value, bool):
        raise ValueError("布尔值不能作为 ID")
    text = str(value).strip()
    if not text.isascii() or not text.isdigit():
        raise ValueError(f"ID 必须为非负整数，实际为 {value!r}")
    return str(int(text))


def parse_ids(value: str) -> tuple[str, ...]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f"无效的 ID 列表: {value!r}") from exc
    if not isinstance(parsed, (list, tuple)):
        raise ValueError(f"symptom_ids 必须是列表: {value!r}")
    return tuple(sorted({identifier(x) for x in parsed}, key=int))


def feature_rows(path: Path) -> tuple[list[str], dict[str, tuple[str, ...]]]:
    order, result = [], {}
    for row in read_csv(path, ("user_id", "symptom_ids")):
        uid = identifier(row["user_id"])
        if uid in result:
            raise ValueError(f"{path.name} 重复 user_id: {uid}")
        order.append(uid)
        result[uid] = parse_ids(row["symptom_ids"])
    return order, result


def binary_matrix(rows: list[tuple[str, ...]], columns: list[str]):
    lookup = {x: j for j, x in enumerate(columns)}
    rr, cc = [], []
    for i, values in enumerate(rows):
        for value in set(values):
            if value not in lookup:
                raise ValueError(f"元数据中不存在 ID: {value}")
            rr.append(i)
            cc.append(lookup[value])
    return sparse.csr_matrix((np.ones(len(rr)), (rr, cc)),
                             shape=(len(rows), len(columns)), dtype=np.float64)


@dataclass
class Dataset:
    users: list[str]
    test_users: list[str]
    items: list[str]
    symptoms: list[str]
    X: sparse.csr_matrix
    Y: sparse.csr_matrix
    X_test: sparse.csr_matrix


def load_data(directory: str | Path) -> Dataset:
    directory = Path(directory)
    missing = [name for name in FILES if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"数据目录 {directory.resolve()} 缺少: {', '.join(missing)}")
    _, features = feature_rows(directory / "user_features.csv")
    test_users, test_features = feature_rows(directory / "test.csv")
    items_rows = read_csv(directory / "items.csv", ("item_id", "herb_name"))
    symptoms_rows = read_csv(directory / "symptoms.csv", ("symptom_id", "symptom_name"))
    items = sorted([identifier(r["item_id"]) for r in items_rows], key=int)
    symptoms = sorted([identifier(r["symptom_id"]) for r in symptoms_rows], key=int)
    if len(items) != len(set(items)) or len(symptoms) != len(set(symptoms)):
        raise ValueError("items.csv 或 symptoms.csv 的 ID 重复")
    if len(items) < 5 or not symptoms or not test_users:
        raise ValueError("必须有至少 5 味中药、非空症状词表和非空测试集")
    labels = {}
    for row in read_csv(directory / "train_interactions.csv", ("user_id", "item_id")):
        uid, iid = identifier(row["user_id"]), identifier(row["item_id"])
        labels.setdefault(uid, set()).add(iid)
    if not labels:
        raise ValueError("训练交互为空")
    if set(labels) & set(test_users):
        raise ValueError("测试用户出现在训练交互中，请核对课程数据划分；禁止静默混用")
    if set(labels) - features.keys():
        raise ValueError("部分训练用户缺少 user_features.csv 症状信息")
    for uid in set(test_users) & features.keys():
        if features[uid] != test_features[uid]:
            raise ValueError(f"用户 {uid} 在两个特征文件中的症状不一致")
    users = sorted(labels, key=int)
    X = binary_matrix([features[u] for u in users], symptoms)
    Y = binary_matrix([tuple(labels[u]) for u in users], items)
    X_test = binary_matrix([test_features[u] for u in test_users], symptoms)
    return Dataset(users, test_users, items, symptoms, X, Y, X_test)


def signatures(X):
    X = X.tocsr(copy=True)
    X.sort_indices()
    return [tuple(X.indices[X.indptr[i]:X.indptr[i + 1]]) for i in range(X.shape[0])]


def partitions(y):
    # Assign every identical herb set to one fold, regardless of symptoms.
    labels = signatures(y)
    ids = {key: i for i, key in enumerate(sorted(set(labels)))}
    perm = np.random.default_rng(26110581).permutation(len(ids))
    folds = perm[[ids[key] for key in labels]] % 5
    development = folds >= 1
    for fold in (1, 2, 3, 4):
        yield f"dev{fold}", np.flatnonzero(development & (folds != fold)), np.flatnonzero(folds == fold)
    yield "audit", np.flatnonzero(development), np.flatnonzero(~development)


def verify(path, digest):
    if not path.is_file():
        raise FileNotFoundError(f"缺少 {path}，首次运行请用 check --course 指定解压后的课程目录。")
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{path} 与原实验文件不一致，请核对文件版本。")


def prepare(course=None):
    """只导入课程的 7 个数据文件。已有文件若内容不同，拒绝覆盖。"""
    copies = []
    for name, digest in COURSE_HASHES.items():
        target = (DATA_DIR if name in FILES else VECTORS) / name
        if course is not None:
            source = Path(course) / ("data" if name in FILES else "features") / name
            verify(source, digest)
            if not target.exists():
                copies.append((source, target))
                continue
        verify(target, digest)
    for source, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return load_data(DATA_DIR)


def vectors(d):
    arrays = []
    for name, key, ids in (("symptom", "symptom_ids", d.symptoms), ("herb", "item_ids", d.items)):
        with np.load(VECTORS / f"{name}_bge.npz", allow_pickle=False) as data:
            matrix = data["vectors"].astype(float)
            if matrix.shape != (len(ids), 512) or not np.array_equal(data[key], np.asarray(ids, dtype=int)):
                raise ValueError(f"{name} 向量与课程编号未对齐")
            arrays.append(matrix)
    return tuple(arrays)
