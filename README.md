# 双耳脑电能否预测想象的是哪只手？

本项目只研究同一受试者、同次实验内的左右手握拳想象分类。每人单独训练，使用未参与训练的试验评分。沿用原项目的 32 个特征、分层嵌套交叉验证及五组特征消融。本版把三种模型放入相同的调参流程，并加入 RBF 核 SVM。无需 GPU，运行主分析无需下载波形。

## 1. 最快查看方式

1. 下载仓库并解压，进入包含本 README 的目录。可先阅读 [分析 Notebook](analysis.ipynb)，或在本地用浏览器打开 EEG_Report.html。
2. 在 VS Code 打开整个文件夹。**analysis.ipynb** 有对应的分析、代码和结果。默认读取 results 里的全量结果，把第一段代码的 RETRAIN 改为 True 会重新训练并读取 rerun。正文中的具体数字和解释对应随包默认实验，修改数据或参数后请以重新计算的表格为准。
3. 只看模型结果请打开 results/summary.csv。按人查看用 by_subject.csv，逐试验检查用 predictions.csv。以 Excel 打开时保留小数精度。BA 列的 0.5358 表示 53.58%。

## 2. 在 Windows、VS Code 或 Anaconda 运行

在项目根目录打开终端。已有 Python 3.11 或 3.12 时，可以跳过前两行。

```bash
conda create -n ear_eeg python=3.12 -y
conda activate ear_eeg
python -m pip install -r requirements.txt
python verify.py
python run.py --jobs 2
python verify.py rerun
```

第一条 verify 核验已有全量结果。run.py 会重新生成表格和图片到 rerun，最后一条命令核验新结果。运行期间每完成一位受试者就打印进度，编号可能乱序。默认种子为 20261216。CPU 较慢或内存有限时用 --jobs 1。可先运行下列命令做小范围试跑。只跑两人不会生成全体受试者的频谱图，也不能使用全量核验命令。

```bash
python run.py --subjects 1 13 --jobs 1 --out demo
python -m unittest test_cleaning
```

要在 VS Code 运行 Notebook，另装 Jupyter 扩展和内核，再选择 ear_eeg 环境。

```bash
python -m pip install ipykernel
```

本次全量实测环境为 Python 3.12.16、NumPy 2.3.5、pandas 2.2.3、SciPy 1.17.0、scikit-learn 1.8.0、Matplotlib 3.10.8、joblib 1.5.3、threadpoolctl 3.6.0。版本、输入哈希和种子记录在 results/run.json 中。不同版本的求解器或浮点运算可能带来微小差异。

## 3. 数据从哪里来

- [OSF 数据及代码](https://osf.io/tq4u8/) · [数据 DOI](https://doi.org/10.17605/OSF.IO/TQ4U8) · [Scientific Data 论文](https://doi.org/10.1038/s41597-026-08763-2)
- Hosseini, S. M., Haghighatkhah, M., Sheykh Jebeli, M. E., Faraji, M., Nazari, R., Mohammadpour, R., & Ebrahimpour, R. (2026). *Introducing an In-Ear EEG Dataset Recorded During a Binary Motor Imagery Task*. Open Science Framework.
- 依据 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。原项目从作者预处理文件提取双耳特征、汇总频谱和质量标记。本次保留这些派生数据，重新分析、建模和绘图。请保留署名、来源、许可和修改说明。
- data/features32.csv 共 7,673 行、35 列。subject 为受试者编号，trial 为该人保留试验的序号，code 为手别。依据 OSF README 的预处理编码，1 对应左手，2 对应右手。论文部分文字有相反说法。data/reference_counts.csv 摘录作者补充表的分手别计数和通道顺序，本项目逐人核对计数。
- data/signal_audit.csv 和 data/psd.csv 为前期波形核验与 Welch 频谱的汇总，仅用于全量原数据的探索性展示，不进入分类。图 2 使用原项目的 3,000 次受试者重抽样区间。其余区间按受试者重抽样 10,000 次。频谱估计和构造分类特征所用的周期图用途不同，详见报告第 3 节。

| 字段 | 列数 | 定义 |
|---|---:|---|
| P_ | 8 | 校正后的想象期双耳四频带功率 |
| B_ | 8 | P 除以同耳同频段的注视期功率 |
| ratio_ | 12 | 同耳四个频段两两作比 |
| asym_ | 4 | 各频段 (右耳功率 − 左耳功率) / (右耳功率 + 左耳功率) |

R、L 分别指右耳和左耳。Theta、Alpha、Beta、低 Gamma 频率范围为 [4,8)、[8,13)、[13,30)、[30,45) Hz。32 项输入由白名单指定，编号和标签均在其外。

## 4. 代码怎么读

| 文件 | 关键内容 |
|---|---|
| run.py | 主入口，解析命令行，捕获文件、数据和运行异常，记录配置 |
| dataset.py | load_data 函数检查列名、非有限数、重复、冲突主键、功率和类别数 |
| analysis.py | explore 函数统计样本、分位数、偏度、同一个人的左右手差异 |
| models.py | EEGExperiment 类、run_subject 方法、Pipeline、GridSearchCV、指标、区间及消融 |
| compute.py | 调用类和函数，按受试者并行，合并并检查预测 |
| plots.py | 生成七张中文图 |
| verify.py | 复算全部受试者的平衡准确率，检查折外预测、参数和输出文件 |
| test_cleaning.py | 使用临时测试数据验证去重、缺失、冲突和试验不足等分支 |

试验特征表未发现需额外删除的记录。完全重复的记录只保留一行。相同 subject 与 trial 对应不同内容会要求复核。缺失、无穷和明显越界特征按预定条件处理。前期极端振幅标记只用于说明风险，不据此删样本。

## 5. 训练、调参与评价

每人外层五折、内层三折，三个模型使用相同划分。每个训练折内独立按 Mann–Whitney U 双侧检验排序、选前 k 项、标准化并拟合。k 取 8、16、32，C 取 0.1、1、10。RBF 采用 gamma="scale"。内层平均 BA 最大的组进入外层重拟合，同分按候选顺序取第一组。多数类基线只根据外层训练集计数决定。每个人只有一组折外预测，任何试验都不参与为它预测的模型的选参与拟合。

全量共有 26 × 5 × 3 × 9 = 3,510 条候选记录。每条包含三个内层分数。best_params.csv 保存 390 条选参记录及实际特征名。用 1 号受试者第 1 折筛选 tuning.csv，能看到报告中的调参例子。

| 结果文件 | 阅读要点 |
|---|---|
| cleaning、counts、statistics、signal_audit | 清洗步骤、人数及类别、分布和波形复核记录 |
| psd、differences、effects | 频谱、逐人不对称性均值差与区间 |
| tuning、best_params | 九种组合的内层分数、每折最终参数和特征 |
| predictions | 每条试验的外层折号、真值、预测、决策分数，正类为 2 |
| by_subject、summary | 个人成绩与 26 人等权平均，lo 和 hi 是平均 BA 的区间 |
| paired | first 减 second 的配对 BA 差，乘 100 换算成百分点 |
| ablation_person、ablation | 固定 C=1 的线性 SVM 的五组特征消融，差值方向为 A 减当前组 |
| 01 至 07 的 PNG | 试验数、频谱、分布、个体差值、模型比较、个人成绩、调参频数 |

BA 为两类召回率的平均。AUC 在每个外层测试折内计算后平均。全体均按人等权。逻辑回归、线性 SVM、RBF 核 SVM、多数类规则的 BA 依次为 53.58%、53.16%、52.68%、49.90%。模型间差异较小，不能把排名当作确定的优劣。结论只适用于同一个人、同次采集的随机留出试验。

## 6. 可选的波形重建和故障排查

正常复现无需执行本节。optional 文件夹沿用原项目下载和特征提取逻辑。若希望从 OSF 预处理 MAT 文件重建 32 个特征，额外下载约 2.89 GB。已有文件可直接放在 optional/data/sub_01.mat 至 sub_26.mat，跳过下载。可选脚本只重建特征表，不重建旧频谱与质控汇总。

```bash
python -m pip install h5py
python optional/download_eeg.py --workers 2
python optional/rebuild.py
python run.py --data optional/rebuilt.csv --out rebuilt_results
```

- 本次已从特征表完成全量计算。可选 MAT 下载与重建未重新执行。重建脚本核对前期记录的 SHA-256，若文件版本变化，先核实通道顺序和标签。
- 指定不同输入时请提供相同字段名，不会叠加原数据专属的频谱和质控汇总。不同实验请使用不同的输出目录。
- 遇到 ModuleNotFoundError，请在当前 VS Code 解释器对应的终端重新安装依赖。中文图形显示方框时安装微软雅黑、黑体或 Noto Sans CJK 字体并重启 Python。
