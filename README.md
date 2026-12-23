# 布朗运动与漂移修正

[2026 基础物理实验 · 组别 1](https://github.com/users/d1f0228/projects/1)

本仓库收录实验报告附录 B 表 12 中的 10 个文件。下载后请保留三个目录的相对位置。

| 目录 | 内容 |
| --- | --- |
| [data](data/) | 三颗油滴的逐帧坐标、过线记录、下落位置、实验参数和视频信息，共 5 个 CSV 文件 |
| [analysis](analysis/) | 实测数据处理、逐滴匹配模拟、补充模拟和 Origin 工作表生成脚本 |
| [origin](origin/) | 用 OriginPro 2026b 打开 `ScaleLab.opju`，可查看图 1 和图 3 至图 10 的数据及图层 |

## 复算

在仓库根目录用 Python 3.12 按顺序运行以下命令。

```sh
python -m pip install numpy==2.3.5 pandas==3.0.1 scipy==1.16.3
python analysis/measure.py
python analysis/matched.py
python analysis/controls.py
python analysis/origin_data.py
```

`analysis/matched.csv` 汇总 27 个模拟情景，`analysis/matched_trials.csv` 保存 54,000 条逐次结果。最后一步在 `origin/tables/` 中生成 9 张工作表的 CSV 文件。

`data/parameters.csv` 保留原始记录。主分析采用 296.35 K 和 101600 Pa，修正公式见报告第三节。
