"""核验默认全量实验的完整性，运行 python verify.py 或 python verify.py rerun。"""
import argparse
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from dataset import ROOT, FEATURES, load_data
from models import MODELS


def check(condition, hint):
    if not condition:
        raise ValueError(hint)


def verify(out):
    def read(name):
        return pd.read_csv(out / (name + ".csv"))
    data, _ = load_data(ROOT / "data/features32.csv")
    config = json.loads((out / "run.json").read_text(encoding="utf-8"))
    check(hashlib.sha256((ROOT/"data/features32.csv").read_bytes()).hexdigest() == config["sha256"],
          "输入文件与随包数据不一致")
    p, g, b = read("predictions"), read("tuning"), read("best_params")
    k = ["subject", "trial"]
    check(len(data) == 7673 and len(p) == 4*len(data), "试验数有误")
    check(set(p.model) == set(MODELS) and p.prediction.isin([1, 2]).all(), "模型或标签错误")
    check(not p.duplicated(k + ["model"]).any(), "重复的测试预测")
    check(p.groupby(k).fold.nunique().eq(1).all(), "各模型测试折不一致")
    aligned = p.merge(data[k+["code"]], on=k, validate="many_to_one")
    check(len(aligned) == len(p) and aligned.code_x.eq(aligned.code_y).all(), "标签不一致")
    keys = ["subject", "model", "fold"]
    check(len(g) == 3510 and len(b) == 390 and g.groupby(keys).size().eq(9).all(), "参数组合不完整")
    check(g.groupby(keys).selected.sum().eq(1).all(), "选参记录错误")
    check(np.allclose(g.mean_ba, g[["inner1", "inner2", "inner3"]].mean(axis=1)), "内层均分错误")
    check(np.allclose(g[g.selected].set_index(keys).mean_ba.sort_index(),
                      g.groupby(keys).mean_ba.max()), "未选择最优参数")
    for row in b.itertuples():
        check(len(row.features.split()) == row.k and set(row.features.split()) <= set(FEATURES),
              "非法特征或特征数不符")
    for r in read("summary").itertuples():
        scores = [balanced_accuracy_score(x.code, x.prediction)
                  for _, x in p[p.model == r.model].groupby("subject")]
        check(len(scores) == 26 and np.isclose(np.mean(scores), r.ba), "平衡准确率复算失败")
    check(len(read("ablation_person")) == 130 and len(list(out.glob("*.png"))) >= 7, "缺少消融或图片")
    print("通过核验。26 人，7,673 次试验，30,692 条折外预测，3,510 条调参记录。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT / "results")
    verify(parser.parse_args().folder)
