# Project 2：分类器可视化与证据记录

这是课程 starter 的完成版，使用课程给定的模型、特征和数据划分。Iris 通过 scikit-learn 自带的 `load_iris()` 加载，不需要联网下载。Task 4 选择概率切片，不使用 saved-state 动画；原始 `data/` 与讲义保留供查阅。

## 环境与运行

建议使用独立虚拟环境。先进入本文件所在目录。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe main.py --completed
.venv\Scripts\python.exe check.py
```

如需严格对齐这次的依赖版本，改用 `requirements-lock.txt`。该文件记录实测依赖版本，并非已经在所有 Python 版本上验证的通用锁文件；跨版本复现时须记录自己的版本和结果，不要照抄旧日志。项目实测 Python：3.14.6。

也可在已有环境直接运行：

```powershell
python main.py --completed
python check.py
```

从其他工作目录启动也可，默认结果目录始终位于项目内。自定义目录使用 `--out`；两个程序要传同一个目录。每次运行会覆盖该目录的同名结果，需要保留历史时指定新的目录：

```powershell
python main.py --completed --out outputs/run_02
python check.py --out outputs/run_02
```

正常退出码都是 0。main 未完成或发生异常时非零退出，详细 traceback 写入 `run.log`；check 中“预期异常被正确捕获”属于 PASS，不代表程序运行失败。不要只看退出码，还需检查图片的轴、颜色、样本及图注。

## 结构与职责

| 文件 | 作用 |
|---|---|
| main.py | 保留课程拟合流程、固定划分、评估、记录误分类、保存图和追溯信息 |
| tasks.py | 完成四个必需绘图函数；增加数值平面求解与 Task 4 概率切片 |
| check.py | 14 项有效输入、异常输入和数值回归检查；主动注入漏标准化错误 |
| requirements.txt | 课程依赖范围 |
| requirements-lock.txt | 这次实测版本（含主要间接依赖） |
| outputs/run.log | 含时间、级别、误分类明细和生成文件的原始运行日志 |
| outputs/metrics.json | 划分索引、模型参数、混淆矩阵、指标和平面残差 |
| outputs/misclassifications.csv | 全部验证集误分类，含原始样本编号、真值、预测和三列概率 |
| outputs/checks.jsonl | 每项测试的预期、实际、异常消息、完整 traceback 和处理办法 |
| outputs/fault_injection.json | 漏标准化错误的受控对照，明确不冒充历史调试失败 |
| outputs/manifest.json | 运行状态、版本、参数、源代码及提供数据的 SHA-256 |
| outputs/console_main.txt / console_check.txt | 本次实际执行的控制台输出和退出码 |
| task-sources/（仅本地材料包） | 原始任务 PDF，公开库不重复分发 |
| data/ | 原始可选学习状态与历史，本方案不依赖它们完成 Task 4 |

## Task 和图像对应

- Task 1：`logistic_regions.png`、`forest_regions.png`、两张对应的 `*_probabilities.png`。
- Task 2：`boundary_3d.png`，灰色平面是 P(virginica)=0.5。
- Task 3：`probability_3d.png`，1815 个合成探针与描边真实样本。
- Task 4：`extension_slices.png`，固定萼片宽度的三个条件概率切片，白线为 0.5 等值线。

二维区域图展示全部 150 个样本用于定位；黑圈标记验证集，红叉标记验证集错误，指标仅在留出的 45 个样本上计算。三维模型使用全部 100 个非 setosa 样本拟合，只报告几何，不报告独立测试成绩。

## 本次实测

| 模型 | 正确数 | Accuracy | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| LogisticRegression | 41/45 | 0.911111 | 0.910714 | 0.225573 |
| RandomForestClassifier | 43/45 | 0.955556 | 0.955556 | 0.101562 |

混淆矩阵行是真值、列是预测；两者顺序均为 setosa、versicolor、virginica。

logistic
```text
[15, 0, 0]
[0, 14, 1]
[0, 3, 12]
```

forest
```text
[15, 0, 0]
[0, 14, 1]
[0, 1, 14]
```

## 仓库与提交

仓库完整 URL：https://github.com/maiziding/project2-classifier-visualization 。仓库为公开状态。

必须保留真实提交记录；不要补造日期或把受控故障注入写成亲身历史失败。正式报告的个人贡献应根据你真实阅读、修改和复核的情况填写；工具生成的初稿和代码不能自动算作本人独立完成。

请从一开始就用 Git 记录后续真实修改。可以按“补齐绘图”“增加日志与验证”“完善报告”分阶段提交，但只为真实发生的修改提交，不要为了看起来丰富人为拆空提交。


## 提交与证据说明

本项目代码、七张任务图与验证日志一起保存。报告中的代码版本应引用GitHub实际提交SHA。附带日志来自本次实测；个人复跑请使用新的输出目录保留记录。
