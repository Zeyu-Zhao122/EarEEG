"""报告图。图 2 只使用原项目全体样本的波形汇总，自备数据不绘制。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
from matplotlib.ticker import PercentFormatter
import numpy as np

from dataset import ASYM
from models import MODELS

TEAL, ORANGE, BLUE, GREY = "#00796E", "#CB592C", "#416AB2", "#667989"
NAMES = ["逻辑回归", "线性 SVM", "RBF 核 SVM", "多数类"]
COLORS = [TEAL, BLUE, ORANGE, GREY]
BANDS = ["Theta", "Alpha", "Beta", "低 Gamma"]


def style():
    fonts = {f.name for f in fontManager.ttflist}
    choices = ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC", "Noto Sans CJK JP"]
    font = next((name for name in choices if name in fonts), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False, "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#B6C6CF", "axes.labelcolor": "#324859",
                         "xtick.color": "#324859", "ytick.color": "#324859",
                         "text.color": "#173447", "legend.frameon": False})


def save(fig, out, name):
    fig.tight_layout(pad=1.1)
    fig.savefig(out / f"{name}.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def counts_plot(table, out):
    fig, ax = plt.subplots(figsize=(10.8, 3.4))
    x = np.arange(len(table))
    for offset, col, color, label in [(-.2, "left", TEAL, "左手"), (.2, "right", ORANGE, "右手")]:
        ax.bar(x+offset, table[col], width=.38, color=color, label=label)
    ax.set(xticks=x, xticklabels=table.subject, xlabel="受试者编号", ylabel="保留试验数",
           ylim=(0, table[["left", "right"]].max().max()*1.22), xlim=(-.7, len(x)-.3))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.18)
    ax.legend(ncol=2, loc="upper right", borderaxespad=0)
    save(fig, out, "01_counts")


def spectrum(psd, out):
    fig, ax = plt.subplots(figsize=(10.8, 3.8))
    ax.axvspan(8, 13, color="#FFEBC6", alpha=.58)
    for (name, label, color, line) in [("Left hand", "左手", TEAL, "-"),
                                       ("Right hand", "右手", ORANGE, "--")]:
        g = psd[psd.hand == name]
        ax.fill_between(g.hz, g.lo, g.hi, color=color, alpha=.13)
        ax.plot(g.hz, g.mean_psd, color=color, label=label, linestyle=line, lw=2.2)
    ax.text(10.5, .055, "Alpha", ha="center", color="#805021")
    ax.set(xlabel="频率（Hz）", ylabel="平均功率谱密度（µV²/Hz，对数轴）",
           yscale="log", xlim=(4, 45), xticks=[4, 8, 13, 20, 25, 30, 35, 40, 45])
    ax.legend(ncol=2)
    ax.grid(alpha=.15)
    save(fig, out, "02_spectrum")


def asymmetry(data, tables, out):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 5.2), sharex=True, sharey=True)
    for ax, col, name in zip(axes.flat, ASYM, BANDS):
        for code, color, label in [(1, TEAL, "左手"), (2, ORANGE, "右手")]:
            values = data.loc[data.code == code, col]
            ax.hist(values, bins=np.linspace(-1, 1, 51), density=True, histtype="step",
                    color=color, label=label, lw=1.9, ls="-" if code == 1 else "--")
        ax.set_title(name, loc="left", fontsize=12)
        ax.grid(axis="y", alpha=.15)
    axes[0, 0].legend(fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("概率密度")
    for ax in axes[-1]:
        ax.set_xlabel("双耳不对称性")
    save(fig, out, "03_distribution")

    fig, ax = plt.subplots(figsize=(10.8, 3.6))
    diff = tables["differences"]
    for i, col in enumerate(ASYM):
        y = i + np.linspace(-.22, .22, len(diff))
        ax.scatter(diff[col], y, s=19, alpha=.55, color=BLUE, label="个人差值" if i == 0 else None)
        row = tables["effects"].iloc[i]
        ax.plot([row.lo, row.hi], [i, i], color=ORANGE, lw=3.2)
        ax.scatter(row.mean_diff, i, s=45, marker="D", color=ORANGE, zorder=3,
                   label="等权均值和 95% 区间" if i == 0 else None)
    ax.set(yticks=range(4), yticklabels=BANDS, xlabel="同一人的平均不对称性之差（左手任务减右手任务）")
    ax.axvline(0, ls="--", lw=1, color=GREY)
    ax.invert_yaxis()
    ax.legend(ncol=2, loc="lower left", fontsize=9)
    save(fig, out, "04_differences")


def performance(tables, out):
    fig, ax = plt.subplots(figsize=(10.8, 3.3))
    for i, row in enumerate(tables["summary"].itertuples()):
        ax.plot([row.lo, row.hi], [i, i], color=COLORS[i], lw=3)
        ax.scatter(row.ba, i, s=65, color=COLORS[i], zorder=4)
        ax.text(1.015, i, f"{row.ba:.2%}", transform=ax.get_yaxis_transform(), va="center")
    ax.axvline(.5, ls="--", color=GREY, lw=1)
    ax.set(yticks=range(4), yticklabels=NAMES, ylim=(3.5, -.5), xlabel="受试者平均平衡准确率和 95% 区间")
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.grid(axis="x", alpha=.16)
    save(fig, out, "05_models")

    wide = tables["by_subject"].pivot(index="subject", columns="model", values="ba").sort_values("LR", ascending=False)
    fig, ax = plt.subplots(figsize=(11, 4.1))
    x = np.arange(len(wide))
    for i, name in enumerate(MODELS[:3]):
        ax.scatter(x+(i-1)*.18, wide[name], s=36, marker=["o", "s", "^"][i],
                   color=COLORS[i], label=NAMES[i], zorder=3)
    ax.axhline(.5, color=GREY, ls="--", lw=1.2)
    ax.set(xticks=x, xticklabels=wide.index, xlim=(-.7, len(wide)-.3),
           xlabel="受试者编号（按逻辑回归成绩降序）", ylabel="平衡准确率")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper right", ncol=3)
    ax.grid(axis="y", alpha=.2)
    save(fig, out, "06_people")


def tuning_plot(table, out):
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6))
    for i, name in enumerate(MODELS[:3]):
        g = table[table.model == name]
        freq = g.groupby(["k", "C"]).selected.sum().unstack()
        ax = axes[i]
        ax.imshow(freq, cmap="BuGn", vmin=0, vmax=max(1, freq.values.max()*1.5))
        for (r, c), count in np.ndenumerate(freq.to_numpy()):
            ax.text(c, r, str(count), va="center", ha="center", color="#102934", weight="bold")
        ax.set(xticks=range(len(freq.columns)), xticklabels=freq.columns,
               yticks=range(len(freq)), yticklabels=freq.index, xlabel="正则化参数 C", ylabel="特征数 k")
        ax.set_title(NAMES[i], fontsize=12)
    save(fig, out, "07_tuning")


def draw_all(data, tables, out):
    style()
    counts_plot(tables["counts"], out)
    if "psd" in tables:
        spectrum(tables["psd"], out)
    asymmetry(data, tables, out)
    performance(tables, out)
    tuning_plot(tables["tuning"], out)
