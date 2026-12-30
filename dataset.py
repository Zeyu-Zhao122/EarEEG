"""读取分试验特征。只按预先确定的结构和取值范围清洗，不看分类成绩。"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
BANDS = ["theta", "alpha", "beta", "gamma"]
KEY = ["subject", "trial"]
POWER = [f"{t}_{e}_{b}" for t in ["P", "B"] for e in "RL" for b in BANDS]
RATIOS = [f"ratio_{e}_{a}_{b}" for e in "RL" for a, b in combinations(BANDS, 2)]
ASYM = [f"asym_{b}" for b in BANDS]
FEATURES = POWER + RATIOS + ASYM
COLUMNS = KEY + ["code"] + FEATURES


def load_data(path):
    """返回清洗后的数据和逐步审计表。相同试验若有两份不同记录则要求复核。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"找不到特征表 {path}，请检查 --data。")
    raw = pd.read_csv(path)
    missing = sorted(set(COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError("缺少必要字段 " + ", ".join(missing))
    data = raw[COLUMNS].apply(pd.to_numeric, errors="coerce")
    log = [("读取", 0, len(data))]

    def remove(mask, reason):
        # 只对当前仍保留的行计数，避免重复统计。
        data.drop(index=data.index[mask], inplace=True)
        log.append((reason, int(mask.sum()), len(data)))

    remove(~np.isfinite(data.to_numpy()).all(axis=1), "缺失、非数值或无穷")
    remove(((data[KEY] < 1) | (data[KEY] % 1 != 0)).any(axis=1), "非法编号")
    remove(~data.code.isin([1, 2]), "手别编码错误")
    remove(data.duplicated(), "完全重复记录")
    if data.duplicated(KEY).any():
        raise ValueError("同一 subject 和 trial 含冲突记录，请核实输入文件。")
    remove((data[POWER + RATIOS] <= 0).any(axis=1), "功率或比值非正")
    remove((data[ASYM].abs() > 1).any(axis=1), "不对称性超出范围")
    if data.empty:
        raise ValueError("没有可分析的记录。")
    for col in KEY + ["code"]:
        data[col] = data[col].astype(int)
    counts = pd.crosstab(data.subject, data.code).reindex(columns=[1, 2], fill_value=0)
    bad = counts.index[counts.min(axis=1) < 5].tolist()
    if bad:
        raise ValueError(f"受试者 {bad} 每种手别均需至少 5 次试验才能做分层五折。")
    audit = pd.DataFrame(log, columns=["step", "removed", "remaining"])
    return data.sort_values(KEY).reset_index(drop=True), audit
