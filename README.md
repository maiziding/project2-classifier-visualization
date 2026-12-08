# Iris 分类器可视化

这个项目使用 Iris 数据集，对比逻辑回归和随机森林的分类结果，并用二维区域图、概率图和三维视图展示模型的判断。除了画图，我也保留了误分类样本和异常输入测试，方便回头检查结果。

二维分类使用花瓣长度、花瓣宽度两个特征；三维视图增加萼片宽度，用来观察 versicolor 和 virginica 的分界。所有特征的单位都是厘米。

## 运行

进入项目目录后执行：

```powershell
python -m pip install -r requirements.txt
python main.py --completed --out outputs/new_run
python check.py --out outputs/new_run
```

Iris 数据由 scikit-learn 自带，无需另外下载。图片和日志会保存在 `outputs/new_run`。再次运行时可以换一个目录名，保留前一次的结果。

我这次使用的环境是 Windows、Python 3.14.6、NumPy 2.4.6、Matplotlib 3.11.0、scikit-learn 1.9.0。具体依赖版本记录在 `requirements-lock.txt`，需要对齐本次环境时可以使用它安装。

## 文件说明

| 文件 | 内容 |
|---|---|
| `main.py` | 加载数据、拟合模型、计算指标、保存图片与运行记录 |
| `tasks.py` | 二维分类区域、概率图、三维边界和概率切片的绘制 |
| `check.py` | 输入异常检查、网格坐标核对、平面数值验证和故障对照 |
| `requirements.txt` | 运行依赖 |
| `requirements-lock.txt` | 本次环境的依赖版本 |
| `outputs/` | 图片、指标、误分类明细和测试记录 |
| `data/` | 保存的模型状态与历史数据，当前运行流程不使用这些文件 |

## 图像内容

- 分类区域：对比两个模型的预测边界，标出验证样本和误分类位置。
- 三类概率图：分别展示每种花的预测概率，色标统一为 0–1。
- 三维边界：绘制二分类逻辑回归中 `P(virginica) = 0.5` 的平面。
- 三维概率：用 1,815 个合成探针观察概率在空间中的变化。
- 概率切片：固定三个不同的萼片宽度，查看相同花瓣尺寸下的预测变化。

主程序共生成七张图片。下面是其中的概率切片，白线表示概率为 0.5 的位置。

![固定萼片宽度后的 virginica 概率切片](outputs/my_run_01/extension_slices.png)

## 结果

2026-12-08 运行结果如下。二维模型使用同一组 105 个训练样本和 45 个验证样本，分层划分的随机种子为 42。标准化参数只在训练集上拟合。

| 模型 | 验证集正确数 | Accuracy | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| 逻辑回归 | 41/45 | 0.911111 | 0.910714 | 0.225573 |
| 随机森林 | 43/45 | 0.955556 | 0.955556 | 0.101562 |

随机森林在这次划分中多判断正确两个样本，但两个模型仍然共同错判了编号 77 和 106 的样本。其中，随机森林对 106 号样本的错误预测概率达到 0.821，说明预测概率高也可能出错。这些样本保留在 `misclassifications.csv` 中。

三维模型使用全部 100 个非 setosa 样本拟合，其图像用于解释模型几何，不作为独立验证成绩。合成探针只是用来查询模型的坐标，不是新增的真实样本。

## 日志与检查

本次完整运行记录保存在 [`outputs/my_run_01`](outputs/my_run_01)：

- `run.log`：运行过程、指标和误分类记录。
- `metrics.json`：数据划分、模型参数、混淆矩阵及数值结果。
- `misclassifications.csv`：错误样本的编号、特征、真实类别、预测类别和概率。
- `checks.jsonl`：各项检查的预期、实际结果和异常信息。
- `fault_injection.json`：故意省略标准化后的对照结果。
- `manifest.json`：环境版本、运行参数与源文件校验值。

本次检查结果为 `14/14 passed`。日志中的 `WARNING MISCLASSIFIED` 表示模型预测错误；异常输入测试出现预期的 `ValueError` 或 `IndexError` 时，也会记为通过。

具体案例、处理办法和验证结果见 [测试记录](TESTING.md)。[PowerShell 原始截图](outputs/my_run_01/screenshots/README.md)可与对应日志一起查看。
