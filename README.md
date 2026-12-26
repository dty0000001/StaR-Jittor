# StaR-Jittor

减论培育期小样本复现。选题来自播种期五篇论文汇报。论文 *See, Think, Act: Teaching Multimodal Agents to Effectively Interact with GUI by Identifying Toggles* 由 Wu 等发表于 CVPR 2026。

本项目使用官方 State Control Benchmark 的公开图片和标签。在已知目标控件位置的情况下，训练一个小型 CNN 识别当前开关状态，再比较指令目标并输出 `CLICK` 或 `COMPLETE`。原论文训练多模态大模型并评估点击定位和动态任务。本项目的数值对应局部图像的离线单步实验。

- [论文与方法](https://arxiv.org/abs/2509.13615)
- [作者代码](https://github.com/ZrW00/StaR)
- [官方数据，CC BY 4.0](https://huggingface.co/datasets/ZrW00/StaR_state_control_benchmark)
- [Jittor-Sprouts 选题排重清单](https://github.com/GrokCV/Jittor-Sprouts)

## 环境

在 Ubuntu / WSL2 的 CPU 环境运行。需要 Python 3.11、G++、curl，以及以下依赖。首次导入 Jittor 会编译内核。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "numpy==1.26.4" "jittor==1.3.11.0" pillow
python -m pip install "torch==2.8.0+cpu" --index-url https://download.pytorch.org/whl/cpu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export use_parallel_op_compiler=0 use_mkl=0
```

## 准备数据

```bash
python download.py --out raw
python prepare.py --raw raw --out data --limit 6000
```

图片归档约 1.59 GB。脚本固定官方数据版本，按归档顺序处理前 6,000 张。保持官方划分，过滤与测试集共享轨迹的训练记录，并按原图解码像素指纹检查交叉重复。优先用像素点击点，其次用归一化点击点或标注框中心。裁剪缩放至 48×24 RGB，按每个区域构造开启、关闭两条指令。

训练 5,273 个区域及 10,546 条指令，测试 607 个区域及 1,214 条指令。图片归档、生成数据和权重不随仓库分发。下载数据请遵循其许可。

## 训练、测试和演示

```bash
python train.py --backend jittor --mode state --epochs 12 --out results/jittor-state
python train.py --backend pytorch --mode state --epochs 12 --out results/pytorch-state
python train.py --backend jittor --mode direct --epochs 12 --out results/jittor-direct

python test.py --run results/jittor-state
python test.py --run results/pytorch-state
python test.py --run results/jittor-direct
python compare.py
python port_check.py
python demo.py --index 557
python demo.py --index 19
```

显式模型的监督标签是当前状态，动作由当前状态与期望状态异或得到。直接模型把期望状态也送进分类头，监督标签是动作。两框架的显式模型共享初始化数组、每轮样本顺序、批大小 64 和 SGD 配置。交叉熵按每批样本数加权后记录。每份测试日志包含总体动作准确率、点击召回、保持召回、配对准确率、灰度测试及 CPU 推理耗时。

数据前缀中 AITW 占主导，报告结果应结合界面风格分布和标注质量理解。灰度实验重新输入去色截图，标签和训练权重沿用彩色条件。本地的准确率口径不含像素坐标匹配，不能与原论文 AMR 直接比较。



## 实验结果

预先固定单个种子 2026，训练 12 轮。在同一台 i9-14900HX、Ubuntu/WSL2 上记录，设备为 CPU。Jittor 使用 1.3.11.0 并关闭 MKL 外部算子，PyTorch 使用 2.8.0+cpu。两框架使用 Python 3.11.2、NumPy 1.26.4，BLAS 与 OpenMP 线程参数设为 1。GCC 15 环境下，Jittor 的编译器调用额外加了 -include cstdint 与 -Wno-template-body。常规环境可优先使用 Jittor 文档支持的 GCC 版本。

| 测试模型 | 动作准确率 | 点击召回 | 保持召回 | 两条指令都正确 |
| --- | ---: | ---: | ---: | ---: |
| Jittor 直接动作 | 75.12% | 74.79% | 75.45% | 71.99% |
| Jittor 显式状态 | 75.78% | 75.78% | 75.78% | 75.78% |
| PyTorch 显式状态 | 77.92% | 77.92% | 77.92% | 77.92% |

初始 64 条指令的最大 logit 绝对差为 3.22e-6。相同的 PyTorch 权重加载至 Jittor 后，1,214 条测试指令类别完全一致，最大 logit 差 1.34e-5。独立训练后动作预测一致率为 88.63%，训练每轮平均 Loss 的最大绝对差为 0.00585。相同权重的推理对齐和独立训练结果应分别解读。

Jittor 显式模型的彩色动作准确率为 75.78%，灰度为 56.84%。真实开启样本识别正确 392/433，真实关闭样本识别正确 68/174。误判样例 19 的裁剪仅保留标题局部，提示定位标注不一定对准控件。

### 实验与性能日志

| 运行 | 第 1 轮 Loss | 第 12 轮 Loss | 第 2–12 轮每轮耗时中位数 | 预热后推理中位数 |
| --- | ---: | ---: | ---: | ---: |
| Jittor 显式状态 | 0.565653 | 0.353790 | 2.910 s | 0.123901 ms/指令 |
| PyTorch 显式状态 | 0.565892 | 0.350683 | 0.244 s | 0.005881 ms/指令 |
| Jittor 直接动作 | 0.663795 | 0.450877 | 2.978 s | 0.116685 ms/指令 |

推理计时采用批大小 64，先完整预热一次，再重复整个测试集 5 次。表中是包含张量构建与同步取值的批量测试耗时，除以指令数。配置不同、CPU 内核不同，不能用该表推断两框架的一般性能。第一轮 Jittor 包含当前图结构的内核编译开销，稳态训练耗时统计去掉第一轮。

- 训练曲线数据：[Jittor 显式状态](results/jittor-state/train.csv)、[PyTorch 显式状态](results/pytorch-state/train.csv)、[Jittor 直接动作](results/jittor-direct/train.csv)
- 测试指标与逐次耗时：[Jittor 显式状态](results/jittor-state/test.json)、[PyTorch 显式状态](results/pytorch-state/test.json)、[Jittor 直接动作](results/jittor-direct/test.json)
- 对齐证据：[独立训练及初始差异](results/alignment.json)、[相同权重前向](results/same_weights.json)
- [训练终端日志](results/experiment.log) 与[测试样例日志](results/demo.log)

代码使用 MIT 许可。公开基准与论文遵循各自的许可。
