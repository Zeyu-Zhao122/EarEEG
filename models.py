"""同一个人的试验只在此人内部划分。每个模型独立调参，共享划分。"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from dataset import FEATURES

MODELS = ["LR", "LinearSVM", "RBF", "Majority"]
K_GRID = [8, 16, 32]
C_GRID = [0.1, 1.0, 10.0]


def rank_score(x, y):
    """Mann–Whitney 双侧检验。-log(p) 越大，排名越靠前。"""
    p = mannwhitneyu(x[y == 1], x[y == 2], axis=0,
                     alternative="two-sided", method="asymptotic").pvalue
    return -np.log(np.maximum(np.nan_to_num(p, nan=1.0), np.finfo(float).tiny))


def make_search(name, splits):
    classifiers = {
        "LR": LogisticRegression(solver="liblinear", max_iter=3000, random_state=0),
        "LinearSVM": SVC(kernel="linear"),
        "RBF": SVC(kernel="rbf", gamma="scale"),
    }
    pipe = Pipeline([("select", SelectKBest(rank_score)),
                     ("scale", StandardScaler()),
                     ("clf", classifiers[name])])
    grid = {"select__k": K_GRID, "clf__C": C_GRID}
    return GridSearchCV(pipe, grid, cv=splits, scoring="balanced_accuracy",
                        refit=True, error_score="raise", n_jobs=1)


@dataclass
class EEGExperiment:
    """一个对象保存一次实验的随机种子和划分规则。"""
    seed: int = 20261216

    @threadpool_limits.wrap(limits=1)
    def run_subject(self, frame):
        sid = int(frame.subject.iloc[0])
        x = frame[FEATURES].to_numpy(dtype=float)
        y = frame.code.to_numpy()
        outer = StratifiedKFold(5, shuffle=True, random_state=self.seed + sid)
        predictions, tuning, choices = [], [], []
        for fold, (train, test) in enumerate(outer.split(x, y), 1):
            inner = StratifiedKFold(3, shuffle=True, random_state=self.seed + 100*sid + fold)
            # 下标相对于外层训练集。内层完全看不到外层测试数据。
            splits = list(inner.split(x[train], y[train]))
            for name in MODELS:
                key = dict(subject=sid, fold=fold, model=name)
                if name == "Majority":
                    fit = DummyClassifier(strategy="most_frequent").fit(x[train], y[train])
                    score = fit.predict_proba(x[test])[:, 1]
                else:
                    search = make_search(name, splits).fit(x[train], y[train])
                    fit = search.best_estimator_  # 已按最优参数用整个外层训练集重新拟合
                    score = fit.decision_function(x[test])
                    for j, params in enumerate(search.cv_results_["params"]):
                        scores = [search.cv_results_[f"split{i}_test_score"][j] for i in range(3)]
                        row = dict(**key, k=params["select__k"], C=params["clf__C"],
                                   inner1=scores[0], inner2=scores[1], inner3=scores[2],
                                   mean_ba=np.mean(scores), selected=(j == search.best_index_))
                        tuning.append(row)
                    support = fit.named_steps["select"].get_support()
                    choices.append(dict(**key, n_train=len(train), n_test=len(test),
                                        k=int(support.sum()), C=fit.named_steps["clf"].C,
                                        inner_ba=search.best_score_,
                                        features=" ".join(np.array(FEATURES)[support])))
                pred = fit.predict(x[test])
                predictions.append(pd.DataFrame(dict(**key, trial=frame.trial.to_numpy()[test],
                                                     code=y[test], prediction=pred, score=score)))
        print(f"受试者 {sid:02d} 完成，共 {len(y)} 次试验。", flush=True)
        return pd.concat(predictions), pd.DataFrame(tuning), pd.DataFrame(choices)


def interval(values, indices):
    """按受试者抽样，成对比较时对差值抽样。"""
    v = np.asarray(values)
    if len(v) < 2:
        return np.nan, np.nan
    return np.quantile(v[indices].mean(axis=1), [0.025, 0.975])


def summarize(predictions, seed):
    records = []
    for (sid, name), g in predictions.groupby(["subject", "model"]):
        correct = g.code == g.prediction
        # 不同外层折的决策分数尺度可能不同，AUC 在折内算再平均。
        auc = [roc_auc_score(f.code == 2, f.score) for _, f in g.groupby("fold")]
        records.append(dict(subject=sid, model=name, n=len(g), accuracy=correct.mean(),
                            ba=balanced_accuracy_score(g.code, g.prediction), auc=np.mean(auc),
                            recall_1=correct[g.code == 1].mean(), recall_2=correct[g.code == 2].mean()))
    subjects = pd.DataFrame(records)
    wide = subjects.pivot(index="subject", columns="model", values="ba")
    idx = np.random.default_rng(seed).integers(len(wide), size=(10000, len(wide)))
    summary, pairs = [], []
    for name in MODELS:
        g = subjects[subjects.model == name]
        lo, hi = interval(wide[name], idx)
        metrics = g[["accuracy", "ba", "auc", "recall_1", "recall_2"]].mean().to_dict()
        summary.append(dict(model=name, n_subjects=len(g), **metrics, lo=lo, hi=hi,
                            above_half=int((g.ba > 0.5).sum())))
    for a, b in combinations(["RBF", "LinearSVM", "LR", "Majority"], 2):
        delta = wide[a] - wide[b]
        lo, hi = interval(delta, idx)
        pairs.append(dict(first=a, second=b, delta_ba=delta.mean(), lo=lo, hi=hi,
                          wins=(delta > 0).sum(), ties=(delta == 0).sum(), losses=(delta < 0).sum()))
    return subjects, pd.DataFrame(summary), pd.DataFrame(pairs)


def ablation(data, predictions, seed):
    """复核原项目五组输入。锁定线性核与 C=1，不再做监督筛选。"""
    groups = {"A": FEATURES, "B": FEATURES[:-4], "C": FEATURES[-4:],
              "D": FEATURES[:8], "E": [c for c in FEATURES if c != "asym_theta"]}
    test_folds = predictions.loc[predictions.model == "LR", ["subject", "trial", "fold"]]
    aligned = data.merge(test_folds, on=["subject", "trial"], validate="one_to_one")
    rows = []
    for sid, g in aligned.groupby("subject"):
        y = g.code.to_numpy()
        for group, columns in groups.items():
            x = g[columns].to_numpy()
            pred = np.zeros(len(g), dtype=int)
            for fold in range(1, 6):
                test = g.fold.to_numpy() == fold
                pipe = Pipeline([("scale", StandardScaler()), ("clf", SVC(kernel="linear", C=1))])
                pipe.fit(x[~test], y[~test])
                pred[test] = pipe.predict(x[test])
            rows.append(dict(subject=sid, group=group, n_features=len(columns),
                             ba=balanced_accuracy_score(y, pred)))
    individual = pd.DataFrame(rows)
    scores = individual.pivot(index="subject", columns="group", values="ba")
    idx = np.random.default_rng(seed).integers(len(scores), size=(10000, len(scores)))
    records = []
    for group in groups:
        diff = scores["A"] - scores[group]
        lo, hi = interval(diff, idx)
        records.append(dict(group=group, n_features=len(groups[group]), ba=scores[group].mean(),
                            A_minus_group=diff.mean(), lo=lo, hi=hi))
    return individual, pd.DataFrame(records)
