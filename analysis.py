"""基础统计与探索性分析。区分本次计算的特征和前期汇总的波形信息。"""
import numpy as np
import pandas as pd
from dataset import FEATURES, ASYM, ROOT
from models import interval


def explore(data, seed, use_reference=True):
    counts = pd.crosstab(data.subject, data.code).rename(columns={1: "left", 2: "right"})
    counts["total"] = counts.left + counts.right
    stats = data[FEATURES].describe(percentiles=[.25, .5, .75, .99]).T
    stats["skewness"] = data[FEATURES].skew()
    # 先在同一个人内相减，再给每个人相同的权重。
    means = data.groupby(["subject", "code"])[ASYM].mean()
    diff = means.xs(1, level="code") - means.xs(2, level="code")
    idx = np.random.default_rng(seed).integers(len(diff), size=(10000, len(diff)))
    effects = []
    for col in ASYM:
        lo, hi = interval(diff[col], idx)
        effects.append(dict(feature=col, mean_diff=diff[col].mean(), lo=lo, hi=hi,
                            positive=(diff[col] > 0).sum(), negative=(diff[col] < 0).sum()))
    tables = dict(counts=counts.reset_index(), statistics=stats.rename_axis("feature").reset_index(),
                  differences=diff.reset_index(), effects=pd.DataFrame(effects))
    if use_reference:
        ref = pd.read_csv(ROOT / "data/reference_counts.csv").set_index("subject")
        signal = pd.read_csv(ROOT / "data/signal_audit.csv").set_index("subject")
        for table in (ref, signal):
            if not counts[["left", "right"]].equals(table[["left", "right"]]):
                raise ValueError("当前数据与原项目试验数不一致，请检查数据或用 --data 指定自备文件。")
        tables.update(psd=pd.read_csv(ROOT / "data/psd.csv"), signal_audit=signal.reset_index())
    return tables
