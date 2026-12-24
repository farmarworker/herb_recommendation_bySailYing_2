"""在 V11 第 0 折留出集上重训课程双塔。传入 --audit-npz 可逐条对比 V11。"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import random

import numpy as np
import torch

from common.data import COURSE_HASHES, FILES, load_data, partitions, verify, signatures
from common.metrics import cluster_bootstrap, evaluate, top_k

SEED, THREADS, EPOCHS, BATCH, DIM, LR = 2026, 4, 50, 256, 32, 0.001
BOOT_SEED, REPEATS = 26110581, 3000


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-dir", type=Path, required=True, help="解压后的课程源码目录")
    parser.add_argument("--data-dir", type=Path, help="五个 CSV 的目录，默认使用课程包 data/")
    parser.add_argument("--features-dir", type=Path, help="BGE 向量目录，默认使用课程包 features/")
    parser.add_argument("--audit-npz", type=Path, help="V11 留出评估生成的 audit/ranking.npz")
    parser.add_argument("--output", type=Path, default=Path("official.json"), help="对比结果，默认 official.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("输出已存在，请用 --output 指定新文件名")
    data = args.data_dir or args.official_dir / "data"
    args.data_dir = data / "raw" if (data / "raw/items.csv").is_file() else data
    if not args.features_dir:
        args.features_dir = args.official_dir / "features"
        if not (args.features_dir / "symptom_bge.npz").is_file():
            args.features_dir = args.data_dir.parent / "pretrained"
    return args


def import_file(path):
    spec = importlib.util.spec_from_file_location(f"course_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_v11(path, data, train, valid):
    """确认同一批记录、同一行序，且推荐结果能从候选得分还原。"""
    with np.load(path, allow_pickle=False) as audit:
        np.testing.assert_array_equal(audit["train"], train)
        np.testing.assert_array_equal(audit["validation"], valid)
        np.testing.assert_array_equal(audit["user_ids"], np.asarray(data.users, dtype=np.int64)[valid])
        pred = audit["v11"]
        if pred.shape != (len(valid), 5) or pred.dtype.kind not in "iu":
            raise ValueError("V11 推荐矩阵的形状或类型错误")
        if pred.min() < 0 or pred.max() >= len(data.items):
            raise ValueError("V11 推荐药物索引越界")
        ranked = np.take_along_axis(audit["candidate_item_ids"], top_k(audit["scores"]), axis=1)
        np.testing.assert_array_equal(np.asarray(data.items, dtype=np.int64)[pred], ranked)
    return pred


def train_predict(course, model_class, features, labels, symptoms, herbs, train_ids, valid_ids):
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = model_class(symptoms, herbs, DIM)
    inputs = course.pad_symptoms(features, train_ids, "cpu")
    targets = course.make_labels(train_ids, labels, len(herbs), "cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = rng.permutation(len(train_ids))
        total = 0.0
        for start in range(0, len(order), BATCH):
            batch = torch.as_tensor(order[start:start + BATCH])
            loss = loss_fn(model(inputs[batch]), targets[batch])
            if not torch.isfinite(loss):
                raise FloatingPointError("官方双塔训练损失非有限")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        mean = total / len(train_ids)
        history.append({"epoch": epoch, "loss": mean})
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch:2d}/{EPOCHS}  BCE={mean:.8f}", flush=True)
    model.eval()
    with torch.inference_mode():
        scores = np.concatenate([
            model(course.pad_symptoms(features, valid_ids[i:i + BATCH], "cpu")).numpy()
            for i in range(0, len(valid_ids), BATCH)
        ])
    return top_k(scores), history


def run(args):
    for name, expected in COURSE_HASHES.items():
        verify((args.data_dir if name in FILES else args.features_dir) / name, expected)
    data = load_data(args.data_dir)
    tag, train, valid = next(split for split in partitions(data.Y) if split[0] == "audit")
    common = set(signatures(data.Y[train])).intersection(signatures(data.Y[valid]))
    if common or np.intersect1d(train, valid).size:
        raise ValueError("训练与评估的记录或完整处方存在重叠")
    if args.audit_npz:
        pred11 = read_v11(args.audit_npz, data, train, valid)

    files = [args.official_dir / name for name in ("data.py", "model.py", "metrics.py")]
    course, model, scoring = map(import_file, files)
    features, labels, _, herbs, symptoms = course.load_data(args.data_dir)
    train_ids = sorted(int(data.users[i]) for i in train)
    valid_ids = [int(data.users[i]) for i in valid]
    s = course.load_name_vectors(args.features_dir / "symptom_bge.npz", symptoms, "symptom_ids", "symptom_names")
    h = course.load_name_vectors(args.features_dir / "herb_bge.npz", herbs, "item_ids", "herb_names")
    pred, history = train_predict(course, model.HerbRecommender, features, labels, s, h, train_ids, valid_ids)

    def score(recommendations):
        metrics, vector = evaluate(recommendations, data.Y[valid])
        official = scoring.f1_at_5(dict(zip(valid_ids, recommendations.tolist())), {u: labels[u] for u in valid_ids})
        if abs(metrics["f1@5"] - official) > 1e-12:
            raise ValueError("本地 F1 与课程评分不一致")
        return metrics, vector

    metrics, per_user = score(pred)
    code = {p.name: digest(p) for p in [*files, Path(__file__)]}
    code["common/data.py"] = digest(Path(__file__).parent / "common/data.py")
    result = {
        "split": tag, "train": len(train), "validation": len(valid), "overlap_of_herb_sets": len(common),
        "official": metrics, "history": history, "course_sha256": COURSE_HASHES, "code_sha256": code,
        "config": {"model": "HerbRecommender", "dim": DIM, "seed": SEED, "threads": THREADS,
                   "epochs": EPOCHS, "batch_size": BATCH, "optimizer": "Adam", "lr": LR,
                   "device": "cpu", "loss": "BCEWithLogitsLoss", "split_seed": 26110581},
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__},
    }
    if args.audit_npz:
        result["v11"], v11 = score(pred11)
        result["audit_npz_sha256"] = digest(args.audit_npz)
        delta = v11 - per_user
        result["paired"] = {
            "delta": result["v11"]["f1@5"] - metrics["f1@5"],
            "relative_change": result["v11"]["f1@5"] / metrics["f1@5"] - 1,
            "bootstrap_seed": BOOT_SEED, "bootstrap_repeats": REPEATS,
            "symptom_ci95": cluster_bootstrap(delta, signatures(data.X[valid]), seed=BOOT_SEED, repeats=REPEATS),
            "herb_ci95": cluster_bootstrap(delta, signatures(data.Y[valid]), seed=BOOT_SEED, repeats=REPEATS),
        }
    return result


if __name__ == "__main__":
    config = arguments()
    report = run(config)
    config.output.parent.mkdir(parents=True, exist_ok=True)
    with config.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(report["official"])
    if "paired" in report:
        print(report["v11"], report["paired"])
    print(config.output.resolve())
