"""在受试者层面并行，避免嵌套并行占满 CPU。"""
from joblib import Parallel, delayed, parallel_config
import pandas as pd
from models import EEGExperiment, MODELS, summarize


def compute(data, seed, jobs):
    experiment = EEGExperiment(seed)
    with parallel_config(backend="loky", inner_max_num_threads=1):
        runs = Parallel(n_jobs=jobs)(delayed(experiment.run_subject)(g)
                                     for _, g in data.groupby("subject"))
    pred, grid, best = [pd.concat(parts, ignore_index=True) for parts in zip(*runs)]
    keys = ["subject", "trial", "model"]
    if len(pred) != len(data)*len(MODELS) or pred.duplicated(keys).any():
        raise RuntimeError("每条试验、每种方法应有且仅有一次外层测试预测。")
    subjects, summary, pairs = summarize(pred, seed)
    return dict(predictions=pred, tuning=grid, best_params=best, by_subject=subjects,
                summary=summary, paired=pairs)
