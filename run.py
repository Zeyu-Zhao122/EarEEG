"""双耳脑电左右手运动想象分类。默认使用随包附带的特征表。"""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from dataset import ROOT, load_data
from analysis import explore
from compute import compute
from models import ablation, K_GRID, C_GRID
from plots import draw_all


def run(path, out, jobs=2, seed=20261216, subjects=None):
    path, out = Path(path).resolve(), Path(out).resolve()
    if out == ROOT / "data" or out == ROOT / "results":
        raise ValueError("请选择新的输出目录，例如 --out rerun，以保留随包数据和结果。")
    data, audit = load_data(path)
    if subjects:
        missing = set(subjects) - set(data.subject)
        if missing:
            raise ValueError(f"没有这些受试者的数据 {sorted(missing)}")
        data = data[data.subject.isin(subjects)].copy()
    reference = path == ROOT / "data/features32.csv" and not subjects
    tables = explore(data, seed, use_reference=reference)
    tables["cleaning"] = audit
    print(f"分析 {data.subject.nunique()} 人、{len(data)} 次试验。", flush=True)
    tables.update(compute(data, seed, jobs))
    tables["ablation_person"], tables["ablation"] = ablation(data, tables["predictions"], seed)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")
    config = dict(input_file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  seed=seed, subjects=sorted(map(int, data.subject.unique())), C=C_GRID, k=K_GRID,
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  pandas=pd.__version__, sklearn=sklearn.__version__, original_summary=reference)
    (out / "run.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    draw_all(data, tables, out)
    print(tables["summary"].round(4).to_string(index=False))
    print("结果已写入", out)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/features32.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "rerun")
    parser.add_argument("--jobs", type=int, default=2, choices=range(1, 9))
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--subjects", nargs="+", type=int)
    args = parser.parse_args()
    try:
        run(args.data, args.out, args.jobs, args.seed, args.subjects)
    except (OSError, ValueError, RuntimeError, pd.errors.ParserError) as exc:
        print(f"运行失败，{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
