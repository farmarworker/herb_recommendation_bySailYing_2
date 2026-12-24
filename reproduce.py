"""运行指定版本。无参数时用原实验缓存重算 V11 的测试集预测。"""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", nargs="?", choices=["check", *map(str, range(3, 12))])
    parser.add_argument("--course", type=Path, help="解压后直接含 data 和 features 的课程目录")
    parser.add_argument("--audit", action="store_true", help="在第 0 折评分，省略时生成提交 CSV")
    parser.add_argument("--cached", action="store_true", help="使用原实验的候选及分数")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="第九版训练设备")
    parser.add_argument("--shuffle", action="store_true", help="V11 留出评估时额外做 40 次置换对照")
    args = parser.parse_args()
    if args.version is None:
        args.version, args.cached = "11", True
    if args.cached and args.version not in ("7", "8", "9", "10", "11"):
        parser.error("缓存仅支持 7 至 11 版，其他版本请去掉 --cached")
    if args.version == "9" and args.cached and args.audit:
        parser.error("V9 的推理参数只用于测试集。留出评估请运行 9 --audit 重新训练。")
    if args.shuffle and not (args.version == "11" and args.audit):
        parser.error("--shuffle 仅用于第十一版留出评估")
    if args.version == "check" and args.audit:
        parser.error("check 只检查输入，评估时请指定版本号")
    return args


if __name__ == "__main__":
    # 绕开其他项目加入 PYTHONPATH 的同名模块。调试时保留 PyCharm 的断点。
    if not sys.flags.isolated and sys.gettrace() is None:
        raise SystemExit(subprocess.call([sys.executable, "-I", "-B", __file__, *sys.argv[1:]]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    args = arguments()
    # V3 的 BGE 汇总使用单精度矩阵乘法，线程数会影响累加顺序。
    os.environ["OPENBLAS_NUM_THREADS"] = "2" if args.version == "3" else "1"
    os.environ["MKL_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "2"
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
from common.data import HASHES, partitions, prepare, vectors, verify, signatures
from common.io import cache_file, read_cache, write_json, write_submission
from common.metrics import evaluate, summarize, top_k
from common.paths import ROOT, new_output
from models import v3, v4, v5, v6, v7, v8, v10, v11


def split(d, audit):
    if audit:
        _, train, val = list(partitions(d.Y))[-1]
        if set(signatures(d.Y[train])) & set(signatures(d.Y[val])):
            raise ValueError("训练集与留出集存在相同处方")
        return train, val, d.X[val], np.asarray(d.users, dtype=int)[val]
    users = np.asarray(d.test_users, dtype=int)
    return np.arange(len(d.users)), np.arange(len(users)), d.X_test, users


def cached_table(d, train, query, users, audit):
    mask = v8.target_mask(d.X[train], query, d.X_test)
    return read_cache("audit" if audit else "test", d, train, users, mask)


def train_table(version, d, train, query, device):
    """从头训练到指定版本为止。表中所有分数均按 cols 的药物顺序排列。"""
    x, y = d.X[train], d.Y[train]
    if version == 9:
        from models import v9
        scores, utility = v9.predict(x, y, query, device)
        return {"v9": scores, "v9u": utility}
    sv, hv = vectors(d)
    if version == 3:
        return {"v3": v3.predict(x, y, query, sv)}
    if version == 4:
        return {"v4": v4.predict(x, y, query, sv, d.X_test)}

    anchor, q = v5.compute(d, sv, hv, train, query)
    rev = anchor.inverse
    cols = anchor.ids[rev]
    table = {"cols": cols, "v5": anchor.logits[rev]}
    if version == 5:
        return table
    if version == 6:
        table["v6"] = v6.predict(x, y, d.X_test, anchor)[rev]
        return table
    scores7 = v7.predict(x, y, q, sv, hv, d.X_test, anchor)
    table["v7"] = scores7[rev]
    if version >= 8:
        table["v8"] = v8.predict(x, y, q, sv, hv, d.X_test, anchor, scores7)[rev]
    if version >= 10:
        import torch
        from models import v9
        # V4/V5 在 CPU 上强制确定性算法，原 V9 单独启动，恢复其默认设置。
        torch.use_deterministic_algorithms(False)
        primary, utility = v9.predict(x, y, query, device)
        table["v9"] = np.take_along_axis(primary, cols, axis=1)
        table["v9u"] = np.take_along_axis(utility, cols, axis=1)
        table["target_mask"] = v8.target_mask(x, query, d.X_test)
    return table


def recommend(scores, cols=None):
    order = top_k(scores)
    return order if cols is None else np.take_along_axis(cols, order, axis=1)


def run(args):
    course = args.course
    if course is None and not (ROOT / "data/raw/items.csv").is_file():
        sibling = ROOT.parent / "Herb_Recommendation_2026"
        if (sibling / "data/items.csv").is_file():
            course = sibling
    d = prepare(course)
    if args.version in ("check", "11"):
        for name, digest in HASHES["knowledge"].items():
            verify(ROOT / "knowledge" / name, digest)
    if args.version == "check":
        vectors(d)
        for audit in (True, False):
            train, _, query, users = split(d, audit)
            cached_table(d, train, query, users, audit)
        for name in ("v9", "v9u"):
            with cache_file(name):
                pass
        print("课程数据、向量、知识标签、候选分数和 V9 推理参数均已核对。")
        return

    version = int(args.version)
    key = f"v{version}"
    train, val, query, users = split(d, args.audit)
    mode = "使用原实验缓存" if args.cached else "从头训练"
    print(f"V{version}，{mode}，训练集 {len(train)} 条，待预测 {len(users)} 条。")
    if args.cached and version == 9:
        from models import v9
        table = {}
        for name in ("v9", "v9u"):
            with cache_file(name) as params:
                table[name] = v9.frozen(query, params)
    elif args.cached:
        table = cached_table(d, train, query, users, args.audit)
    else:
        table = train_table(version, d, train, query, args.device)

    cols = table.get("cols")
    predictions = {}
    if version >= 10:
        x, y = d.X[train], d.Y[train]
        base, mask = v10.predict(x, query, table)
        table["v10"] = base
        predictions["v7"] = recommend(table["v7"], cols)
        predictions["v10"] = recommend(base, cols)
        if version == 11:
            inputs = (x, y, query, cols, base, mask)
            table[key] = v11.predict(*inputs)
            if args.audit:
                for name, scores in v11.controls(*inputs):
                    predictions[name] = recommend(scores, cols)
    predictions[key] = recommend(table[key], cols)

    mode = "audit" if args.audit else "predict"
    out = new_output(f"{key}_{mode}")
    details = {"version": version, "cached": args.cached, "mode": mode}
    if args.audit:
        truth = d.Y[val]
        report = summarize(predictions, truth, query, key)
        if args.shuffle:
            report["permutations"] = v11.permutations(inputs, truth, predictions[key])
        if version == 11:
            out = out / "audit"
            out.mkdir()
        if version >= 10:
            np.savez_compressed(out / "ranking.npz", train=train, validation=val, user_ids=users,
                                candidate_item_ids=np.asarray(d.items, dtype=int)[cols],
                                scores=table[key], **predictions)
        if version == 4:
            report["recall@50"] = evaluate(top_k(table[key], 50), truth)[0]["recall@50"]
        write_json(out / "metrics.json", report)
        print("本地留出集 F1@5", f"{report['metrics'][key]['f1@5']:.9f}", out / "metrics.json")
    else:
        path = out / f"submission_{key}.csv"
        details.update(write_submission(path, d, predictions[key], version))
        same = details["csv_sha256"] == HASHES["submissions"][key]
        details["matches_original"] = same
        print("提交文件", path)
        print("SHA-256", details["csv_sha256"])
        print("与原提交文件逐字节一致。" if same else "与原提交文件有差异，请核对训练环境和缓存选项。")
    if version == 9:
        np.savez_compressed(out / "scores.npz", user_ids=users, item_ids=np.asarray(d.items, dtype=int),
                            v9=table["v9"], v9u=table["v9u"])
    write_json(out / "manifest.json", details)


if __name__ == "__main__":
    run(args)
