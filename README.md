# Neural Communication Autoencoder

**基于自编码器的端到端通信仿真**

本项目基于 PyTorch 实现端到端通信系统，以块错误率（BLER）为主要性能指标，分析信号表示、发射功率约束及用户间干扰对通信可靠性的影响。

- **单用户通信**在加性高斯白噪声（AWGN）信道下，对比自编码器（AE）与传统正交振幅调制（QAM）的星座分布和传输性能。
- **双用户通信**在两个用户共享信道的条件下，联合训练两组发射机和接收机，并以相同速率、相同平均功率的分时传输（TS）为基线。

项目包含八组实验的模型权重、原始数据及性能图表。现有结果可直接查阅，无需安装运行环境。

八组主实验均采用**平均功率约束和固定训练信噪比**。[四项扩展实验](#扩展实验概览)分别考察逐码字固定能量、训练信噪比策略、单用户码本几何以及双用户信号子空间与码字间距。

| 章节 | 内容索引 |
|---|---|
| [项目结构与运行环境](#项目结构与运行环境) | [目录结构](#目录结构) · [环境配置](#环境配置) · [计算设备与运行记录](#计算设备与运行记录) |
| [运行指南](#运行指南) | [命令行参数](#命令行参数) · [运行模式与文件读写](#运行模式与文件读写) · [常用组合命令](#常用组合命令) · [扩展实验命令](#独立扩展实验) |
| [实验设计与参数配置](#实验设计与参数配置) | [消息与信道维度](#消息与信道维度) · [八组实验配置](#八组实验配置) · [通信模型与训练方法](#通信模型与训练方法) · [训练与评估参数](#训练与评估参数) |
| [实验结果与数据说明](#实验结果与数据说明) | [综合图表](#综合图表) · [分组实验图表](#分组实验图表) · [扩展实验概览](#扩展实验概览) · [性能指标与图表解读](#性能指标与图表解读) · [结果文件与数据字段](#结果文件与数据字段) |

## 项目结构与运行环境

### 目录结构

项目运行所需的源码与配置均位于 `neural-communication-autoencoder/` 内。程序在运行期间随机生成消息和信道噪声，无需外部数据集或预训练模型。

```text
neural-communication-autoencoder/
├── README.md                       使用说明
├── requirements.txt                PyTorch、NumPy、Matplotlib 依赖版本
├── .gitignore                      虚拟环境、缓存及试运行目录的忽略规则
├── main.py                         解析命令、选择设备、组织实验、读写结果
├── config.py                       预设实验、训练与评估参数
├── communication.py                噪声、干扰信道、QAM 调制判决、TS
├── models.py                       发射机、接收机、能量归一化
├── train.py                        单用户和双用户训练、动态损失权重
├── evaluate.py                     批量测试、误块统计、导出码本坐标
├── plot.py                         用已有数据生成单组图和综合图
├── docs/                           课程设计报告与答辩材料
│   ├── report/                     课程设计报告
│   │   ├── report.md               报告正文（Markdown）
│   │   ├── report.pdf              报告阅读版（PDF）
│   │   └── training_loss.png       八组主实验的训练损失曲线
│   └── presentation/               答辩幻灯片
│       ├── index.html              可在浏览器中放映的独立网页
│       ├── presentation.pdf        PDF 版幻灯片
│       └── presentation.pptx       可编辑的 PowerPoint 幻灯片
├── experiments/                    扩展实验及独立说明
│   ├── README.md                   复现命令、对照方法和结论
│   ├── __init__.py                 包说明
│   ├── __main__.py                 扩展实验命令行入口
│   ├── fixed_energy.py             逐码字固定能量与平均功率对照
│   ├── snr.py                      训练信噪比策略对照
│   ├── geometry.py                 单用户最近邻距离分布与共用距离统计
│   └── pca.py                      双用户码本投影、正交性演化与间距分析
└── results/                        正式结果
    ├── single_4/
    ├── single_16/                  以此为例，列出各组共有的文件
    │   ├── config.json             本组参数、种子及设备记录
    │   ├── model.pt                训练结束时的网络权重
    │   ├── training.csv            训练损失、权重和学习率
    │   ├── loss.png                训练损失曲线
    │   ├── constellation.csv       各消息在各时隙的 I/Q 坐标
    │   ├── constellation.png       星座图
    │   ├── bler.csv                各信噪比的错误数、块数和 BLER
    │   └── bler.png                BLER 对比曲线
    ├── single_64/
    ├── single_256/
    ├── dual_1_1/
    ├── dual_2_2/
    ├── dual_4_4/
    ├── dual_4_8/
    │   └── checkpoints.pt          dual_2_2、dual_4_4、dual_4_8 各自额外保存
    ├── experiments/                仅由扩展实验写入
    │   ├── fixed_energy/           八组固定能量模型及功率约束对照
    │   ├── snr/                    多种子训练策略对照数据及图表
    │   ├── geometry/               单用户距离统计、逐消息数据及累积分布图
    │   └── pca/                    双用户投影、正交性演化与距离统计
    └── figures/                    跨实验综合图
        ├── single_constellations.png
        ├── single_bler.png
        ├── dual_constellations.png
        └── dual_bler.png
```

程序以 [main.py](main.py) 所在目录为输出根目录。使用 uv 创建的虚拟环境位于 `.venv/`。快速模式在 `quick_results/` 下按与正式结果相同的结构保存所选实验。

### 环境配置

以下命令适用于 Windows 64 位 PowerShell，在包含 `main.py` 的项目根目录执行。仅查阅已有图表和 CSV 无需安装依赖。复现实验时，已有 `dl_basic` 环境可直接复用，新环境建议使用 uv。两种方式任选其一。

| 项目 | 随附结果的运行环境 |
|---|---|
| Python | 3.11.15 |
| PyTorch | `2.11.0+cu126`，对应 CUDA 12.6 构建 |
| NumPy / Matplotlib | 2.4.6 / 3.10.8 |
| GPU / NVIDIA 驱动 | GeForce RTX 4060 Laptop GPU / 566.24 |

表中为实测配置，其他支持相应 CUDA 构建的 NVIDIA 显卡和驱动也可使用。先执行 `nvidia-smi` 检查系统是否能识别显卡。PyTorch 自身的 CUDA 构建版本以 `torch.version.cuda` 为准。

#### 复用 Conda 环境

```powershell
conda activate dl_basic
python -c "import sys; print(sys.executable)"
```

确认解释器路径属于 `dl_basic`，然后执行下方的 [GPU 验证](#gpu-验证)。验证通过后可直接运行实验。已有环境若缺少依赖或安装了 CPU 版 PyTorch，建议使用下一节的独立环境，以免改动其他项目共用的依赖。

#### 使用 uv 创建独立环境

以下命令需要已安装支持 `--torch-backend` 的 uv。首次创建 `.venv` 时执行第一行，已有 Python 3.11 虚拟环境时可跳过。若需将下载缓存放到 D 盘，可先在当前终端执行 `$env:UV_CACHE_DIR = 'D:\uv-cache'`。

```powershell
uv venv --python 3.11
uv pip install --python .\.venv\Scripts\python.exe --torch-backend=cu126 -r requirements.txt "torch==2.11.0+cu126"
.\.venv\Scripts\Activate.ps1
```

[requirements.txt](requirements.txt) 固定三项直接依赖的版本。安装命令另行指定 PyTorch 的 CUDA 12.6 软件源和构建号，避免已有同版本的 CPU 构建被视为满足要求。若 PowerShell 限制激活脚本，可跳过最后一行，将后续命令开头的 `python` 替换为 `.\.venv\Scripts\python.exe`。

#### GPU 验证

在选定环境中依次执行版本检查和实际的 GPU 矩阵乘法。第二条命令显式指定 `cuda`，设备不可用时会报错。

```powershell
python -c "import sys, torch, numpy, matplotlib; print(sys.executable); print(torch.__version__, numpy.__version__, matplotlib.__version__); print(torch.version.cuda, torch.cuda.is_available())"
python -c "import torch; x=torch.ones((32,32), device='cuda'); print(torch.cuda.get_device_name(0), x.device, (x@x)[0,0].item())"
```

参考环境中，第一条命令的版本输出为 `2.11.0+cu126 2.4.6 3.10.8` 和 `12.6 True`，第二条输出显卡名称、`cuda:0` 和 `32.0`。随后可运行 `python main.py --quick --experiment single_4 --device cuda` 验证训练、评估和绘图全流程。输出仅写入 `quick_results/single_4/`。

| 现象 | 排查方式 |
|---|---|
| `nvidia-smi` 无法识别 GPU | 检查 NVIDIA 显卡及驱动能否被当前系统或运行环境访问 |
| `torch.version.cuda` 为 `None` | 核对 `sys.executable` 所指的环境，再按上节命令安装指定 CUDA 构建 |
| CUDA 版本有值但可用性为 `False` | 核对驱动与所选构建的兼容性、设备可见性及矩阵乘法的报错信息 |
| 终端可以运行，IDE 中无法使用 GPU | 将 IDE 的 Python 解释器设为验证通过的 `sys.executable` 路径 |

主实验指定 `--device cuda` 可禁止自动回退至 CPU。扩展实验中，固定能量和 SNR 对照的训练与评估、PCA 的检查点推理使用 CUDA。单用户码本几何分析无需 GPU。仅重绘图表时可使用 `python main.py --mode plot` 或扩展模块的 `--plot`，无需 GPU。

### 计算设备与运行记录

指定 `--device cuda` 时，程序在终端显示显卡型号、CUDA 版本及各实验的运行设备。训练和评估完成后，`config.json` 中的 `train_device` 和 `test_device` 分别记录两个阶段使用的设备。`cuda:0` 表示 PyTorch 可见的第一块 CUDA 设备。

运行期间可在另一终端执行 `nvidia-smi -l 1`，以 1 秒为间隔监测 GPU 利用率和显存占用，按 Ctrl+C 结束监测。CSV 读写和 Matplotlib 绘图由 CPU 完成，这两个阶段的 GPU 利用率通常较低。

## 运行指南

[main.py](main.py) 是主实验入口。`--experiment` 指定实验范围，`--mode` 指定起始阶段。完整选项可通过 `python main.py --help` 查询。

> **结果覆盖范围**  
> 默认命令 `python main.py` 将重新初始化并训练全部八组模型，覆盖 `results/` 中的同名文件。首次验证运行环境建议使用 `python main.py --quick --device cuda`。如需对比多次正式训练的结果，应提前备份对应实验目录。

**报告与答辩材料的同步**　[报告正文](docs/report/report.md)的图 2 至图 10 直接引用 `results/` 中的图片，重新生成同名图片后，打开正文即可看到新图。图 1 的训练损失汇总图、正文数值和表格不会自动更新。若采用新结果，需同步核对这些内容、实验结论及[答辩幻灯片](docs/presentation/index.html)中的图表和文字，再更新报告 PDF、幻灯片 PDF 和 PowerPoint 文件。

### 命令行参数

| 选项 | 默认值 | 可选值或类型 | 作用及生效范围 | 示例 |
|---|---|---|---|---|
| `-h`、`--help` | 关闭 | 开关 | 显示帮助信息后退出，无文件写入 | `python main.py -h` |
| `--experiment` | `all` | `all`、`single`、`dual` 或单个实验名 | 适用于全部模式，每次指定一个实验范围 | `--experiment dual_4_8` |
| `--mode` | `all` | `all`、`evaluate`、`plot` | 分别从训练、加载模型评估、读取数据绘图三个阶段开始执行 | `--mode evaluate` |
| `--device` | `auto` | `auto`、`cuda`、`cpu` | `auto` 优先使用 CUDA，不可用时回退至 CPU。`cuda` 强制使用 GPU，不可用时报错。`cpu` 指定 CPU。绘图模式忽略该选项 | `--device cuda` |
| `--seed` | `42` | 整数 | 仅在 `--mode all` 下设置训练种子。每组训练前重置种子，测试种子为训练种子加一。复测沿用已保存的种子 | `--seed 123` |
| `--quick` | 关闭 | 开关 | 使用 `quick_results/` 目录。完整运行时缩减训练和测试规模，复测或重绘时读取该目录的已有结果 | `--quick` |

#### 实验选择范围

`--experiment` 支持以下分组及实验名称。各组的信号维度、传输速率和传统基线见[八组实验配置](#八组实验配置)。

| 参数值 | 实验范围 | 对比内容 |
|---|---|---|
| `all` | 全部八组 | 单用户与双用户的全部实验及综合图表 |
| `single` | 四组单用户 | 消息数对星座及 BLER 的影响 |
| `dual` | 四组双用户 | 同时传输与分时传输的性能差异 |
| `single_4` | 4 种消息 | 学习所得四点星座与 4-QAM 的几何关系 |
| `single_16` | 16 种消息，平均功率 | 平均功率 AE 与 16-QAM 的性能比较 |
| `single_64` | 64 种消息 | 高阶星座的点间距与传输性能 |
| `single_256` | 256 种消息 | 高阶密集星座与 256-QAM 的性能比较 |
| `dual_1_1` | 每用户 1 个复时隙、1 bit | 两用户信号方向的正交性 |
| `dual_2_2` | 每用户 2 个复时隙、2 bit | 码字在两个时隙中的信号分布 |
| `dual_4_4` | 每用户 4 个复时隙、4 bit | 相同传输速率下，不同码字长度配置的通信性能比较 |
| `dual_4_8` | 每用户 4 个复时隙、8 bit | 每用户速率加倍后的 AE 与 TS 性能 |

### 运行模式与文件读写

正式模式的实验目录为 `results/<实验名>/`，快速模式为 `quick_results/<实验名>/`。下表列出各模式的输入文件及更新范围。

| 模式 | 输入 | 更新内容 | 保留内容 |
|---|---|---|---|
| `all` | 项目源码、运行依赖及 [config.py](config.py) 中的预设参数 | 重新训练并保存模型、配置、3 份 CSV 和 3 张 PNG，多时隙组另存检查点 | 未选中的实验目录 |
| `evaluate` | `model.pt`、`config.json`，绘制损失图还需 `training.csv` | 重新生成测试样本，更新 `bler.csv`、`constellation.csv`、配置中的评估信息及 3 张 PNG | 模型权重、训练历史 |
| `plot` | `config.json`、`training.csv`、`constellation.csv`、`bler.csv` | 仅重绘 PNG，适合调整配色、标注或排版 | 权重、配置、全部 CSV |

选择 `single`、`dual` 或 `all` 时，程序同步更新对应分组的综合图。选择单个实验时，仅更新该实验子目录。综合图的刷新方式见[常用组合命令](#常用组合命令)。

### 常用组合命令

#### 快速试运行

以下命令在 GPU 上执行八组实验的简化训练、评估与绘图，适用于环境和流程验证。

```powershell
python main.py --quick --device cuda
```

单组试运行可进一步限定实验范围。例如，以下命令仅生成 `quick_results/single_16/` 下的文件。

```powershell
python main.py --quick --experiment single_16 --device cuda
```

对应的重绘命令为 `python main.py --quick --experiment single_16 --mode plot`。省略 `--quick` 时，程序读取正式结果目录。

#### 正式训练与评估

| 命令 | 执行范围及输出 |
|---|---|
| `python main.py --device cuda` | 在 GPU 上重新训练并评估八组模型，生成 24 张分实验图和 4 张综合图 |
| `python main.py --experiment single --device cuda` | 训练四组单用户实验，更新对应结果及 2 张单用户综合图 |
| `python main.py --experiment dual --device cuda` | 训练四组双用户实验，更新对应结果及 2 张双用户综合图 |
| `python main.py --experiment dual_4_8 --device cuda` | 仅训练并评估 `dual_4_8`，更新该组的权重、检查点、配置、数据和 3 张图 |
| `python main.py --experiment single_16 --seed 123 --device cuda` | 训练种子为 123，测试种子为 124。输出仍写入 `results/single_16/`，目录名不含种子 |
| `python main.py --experiment single_4 --device cpu` | 在 CPU 上按正式规模运行 `single_4` |

#### 模型复测与图表重绘

| 命令 | 执行范围及输出 |
|---|---|
| `python main.py --mode evaluate --device cuda` | 加载八组权重及其配置，在 GPU 上重新评估并更新全部图表 |
| `python main.py --mode evaluate --experiment dual_4_4 --device cuda` | 仅复测 `dual_4_4`，保留训练记录和权重，适用于核对同一模型的错误计数 |
| `python main.py --mode plot` | 从八组已有 CSV 和配置重绘全部 28 张图，不加载模型 |
| `python main.py --mode plot --experiment dual` | 重绘四组双用户实验的 12 张图和 2 张综合图 |
| `python main.py --mode plot --experiment single_256` | 仅重绘 256 点单用户实验的星座图、损失图和 BLER 图 |
| `python main.py --quick --mode evaluate --experiment single_16 --device cuda` | 加载快速试运行的权重，按快速配置复测，正式结果保持不变 |

#### 单组更新与综合图同步

调整 `dual_4_8` 的训练参数后，可依次执行以下命令。第一条重新训练并评估指定模型，第二条依据四组双用户数据更新图表，其余三组模型保持不变。

```powershell
python main.py --experiment dual_4_8 --device cuda
python main.py --mode plot --experiment dual
```

#### 独立扩展实验

在项目根目录执行下列命令。主实验与扩展实验使用独立入口。扩展实验按需读取 `results/` 中的正式结果，所有输出均写入 `results/experiments/`。从空目录复现时，请先执行 `python main.py --device cuda`。

| 命令 | 执行范围及输出 |
|---|---|
| `python -m experiments` | 依次运行固定能量、SNR、单用户码本几何和双用户 PCA 四项独立实验 |
| `python -m experiments geometry` | 从四组单用户码本计算最近邻距离，绘制与同阶 QAM 的累积分布对比图 |
| `python -m experiments pca` | 分析三组多时隙双用户码本及其训练检查点，比较投影码本与 TS 的间距 |
| `python -m experiments geometry pca` | 连续执行两项码本分析，无需重新训练或测试 BLER |
| `python -m experiments fixed_energy pca` | 仅运行指定的两项。名称可单独使用，也可用空格组合 |
| `python -m experiments --plot` | 依据已有数据更新全部扩展图表及对照汇总，无需训练或信道仿真 |

分项命令、单次策略试验、输入文件及覆盖范围见[扩展实验运行说明](experiments/README.md#运行方式与输出)。主实验不接受调度参数，也不会自动刷新扩展结果。

## 实验设计与参数配置

### 消息与信道维度

发射机从 $M$ 种等概率消息中随机选取一条，将其编码为由 $n$ 个复数符号组成的码字。接收机根据完整码字的带噪观测估计原始消息编号。单用户和双用户实验均以**每个用户的一条消息**为单位定义参数。

| 符号 | 本项目的定义 | 单用户 `single_16` | 双用户 `dual_4_8`，按每个用户计 |
|---|---|---:|---:|
| $k$ | 一条原始消息包含的信息比特数 | 4 bit | 8 bit |
| $M=2^k$ | 可选消息数，消息编号从 0 到 $M-1$ | 16 | 256 |
| $n$ | 每条消息占用的复数信道使用次数，即复时隙数 | 1 | 4 |
| $2n$ | 每条码字的实数维度，即编码器输出宽度 | 2 | 8 |
| $R=k/n$ | 每用户每个复时隙传输的平均信息比特数 | 4 | 2 |

一个复数符号 $x=I+jQ$ 对应两个实数分量。网络按 $[I_1,Q_1,\ldots,I_n,Q_n]$ 排列各符号的同相分量和正交分量。因此，$n$ 个复数信道使用次数对应 $2n$ 个实数维度。

#### 单用户命名规则

`single_M` 中的 $M$ 表示消息数。例如，`single_16` 每条消息携带 $\log_2 16=4$ bit，编码器将其映射为一个二维星座点。接收机根据带噪的 I、Q 分量，从 16 个候选编号中选择估计值。`single_256` 每条消息携带 8 bit，同样只占用一个复时隙。

#### 双用户命名规则

`dual_n_k` 中的 $n$ 和 $k$ 分别表示每条消息占用的复时隙数和携带的信息比特数。以 `dual_4_8` 为例，两个用户各自独立发送 8 bit 消息，共享 4 个复时隙。每用户速率为 2 bit/复时隙，系统总速率为 4 bit/复时隙。

两个接收机均观测到两路信号的叠加，各自仅恢复目标用户的消息。每个解码器输出 $2^8=256$ 个类别分数，以最高分对应的编号作为判决结果。

### 八组实验配置

各组采用固定的训练 $E_b/N_0$，每个训练批次独立生成噪声样本。评估阶段保持模型权重不变，逐点改变 $E_b/N_0$，以考察同一模型在不同噪声条件下的通信性能。

| 实验 | $n$ | $k$ | $M$ | 输出实数维度 | $R$ | 训练 $E_b/N_0$ | 更新步数 | 每用户对照方案 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `single_4` | 1 | 2 | 4 | 2 | 2 | 7 dB | 1,200 | 1 个 4-QAM 符号 |
| `single_16` | 1 | 4 | 16 | 2 | 4 | 7 dB | 3,000 | 1 个 16-QAM 符号 |
| `single_64` | 1 | 6 | 64 | 2 | 6 | 12 dB | 6,000 | 1 个 64-QAM 符号 |
| `single_256` | 1 | 8 | 256 | 2 | 8 | 17 dB | 9,000 | 1 个 256-QAM 符号 |
| `dual_1_1` | 1 | 1 | 2 | 2 | 1 | 7 dB | 1,500 | TS，每两条消息合发 1 个 4-QAM 符号 |
| `dual_2_2` | 2 | 2 | 4 | 4 | 1 | 7 dB | 2,000 | TS，1 个 4-QAM 符号 |
| `dual_4_4` | 4 | 4 | 16 | 8 | 1 | 7 dB | 4,000 | TS，2 个 4-QAM 符号 |
| `dual_4_8` | 4 | 8 | 256 | 8 | 2 | 10 dB | 9,000 | TS，2 个 16-QAM 符号 |

### 通信模型与训练方法

#### 编码、传输与判决

```text
消息编号 → 编码器 → 能量归一化 → 信道 → 解码器 → 类别分数 → 消息判决
```

1. **编码**　[models.py](models.py) 使用 Embedding 层学习消息编号的向量表示，经 ReLU 和线性层输出 $2n$ 个实数。编码器隐藏层宽度为 $\max(32,M)$。
2. **能量归一化**　编码器基于全部 $M$ 条码字计算能量。平均功率约束使整个码本的平均码字能量为 $n$，各码字的能量可以不同。固定能量约束使每条码字的能量均为 $n$，因此 $n=1$ 时所有星座点均位于单位圆上。
3. **信道传输**　单用户接收信号为 $y=x+z$。双用户接收信号分别为 $y_1=x_1+x_2+z_1$ 和 $y_2=x_1+x_2+z_2$，其中 $z_1$ 和 $z_2$ 为相互独立的高斯噪声。
4. **解码与判决**　每个用户配备独立的两层全连接解码器，隐藏层采用 ReLU 激活函数，宽度为 $\max(64,2M)$。训练阶段以原消息编号为标签，根据类别分数计算交叉熵。测试阶段采用 `argmax` 判决，结果与对 Softmax 输出取最大概率的判决相同。
5. **联合优化**　[train.py](train.py) 使用 Adam 同时更新发射机和接收机参数。双用户初始损失权重均为 0.5，后续批次按上一批中各用户交叉熵占总交叉熵的比例分配权重，使损失较大的用户获得较高权重。

#### 噪声方差与功率归一化

对消息和复时隙取平均后，每个用户的平均符号能量为 1。令 $g=10^{(E_b/N_0)_{\mathrm{dB}}/10}$，则每比特能量为 $1/R$。I、Q 各自的噪声方差和标准差为

$$
\sigma^2=\frac{1}{2Rg},\qquad \sigma=\sqrt{\frac{1}{2Rg}}.
$$

以 `single_16` 为例，$E_b/N_0=10$ dB 时，$R=4$、$g=10$，每个实数分量的噪声方差为 $1/80=0.0125$，标准差约为 0.1118。[communication.py](communication.py) 中的 `noise_std()` 返回每个实数分量的标准差。公式已计入 I、Q 两路的噪声功率分配，无需额外缩放。

#### 双用户分时传输基线

分时传输为每个用户分配一半时隙。为维持每用户速率 $R$，每个活跃时隙需传输 $2R$ bit，对应 $2^{2R}$ 阶 QAM。活跃时隙的平均符号能量为 2，空闲时隙的能量为 0，使每用户的平均功率与 AE 方案一致。两种方案采用相同的噪声方差。

下表以 `dual_4_8` 为例，列出两种方案的时隙分配。$x_{ij}$ 表示用户 $i$ 的码字在第 $j$ 个时隙发送的复数符号。

| 用户与方案 | 时隙 1 | 时隙 2 | 时隙 3 | 时隙 4 | 每用户总信息量 |
|---|---|---|---|---|---:|
| AE 用户 1 | $x_{11}$ | $x_{12}$ | $x_{13}$ | $x_{14}$ | 8 bit |
| AE 用户 2 | $x_{21}$ | $x_{22}$ | $x_{23}$ | $x_{24}$ | 8 bit |
| TS 用户 1 | 16-QAM | 空闲 | 16-QAM | 空闲 | 8 bit |
| TS 用户 2 | 空闲 | 16-QAM | 空闲 | 16-QAM | 8 bit |

AE 为每个用户提供 256 条长度为 4 的复数码字。TS 采用两个 16-QAM 符号表示一条消息，共有 $16^2=256$ 种组合。仿真仅计算 TS 的活跃时隙。接收机分别在 I、Q 两轴进行最近电平判决，再将各符号重组为原消息。

`dual_1_1` 采用跨消息配对。每个用户将相邻的两条 1 bit 消息合并为一个 4-QAM 符号，接收端完成判决后再拆分为两条消息。错误统计仍以原始的单比特消息为单位。

### 训练与评估参数

`--seed` 是命令行支持的数值型训练参数。其余超参数在 [config.py](config.py) 中定义。`Experiment` 提供训练参数默认值，`EXPERIMENTS` 指定各组预设值，`Evaluation` 定义正式评估条件。

#### 训练参数

| 字段 | 当前值 | 作用及约束 |
|---|---|---|
| `users` | 1 或 2 | 决定模型数量和信道类型，当前仅支持这两种场景 |
| `n`、`k` | 见八组配置 | 决定码字维度、类别数、速率及基线。改动后需重新训练，旧权重可能不匹配 |
| `steps` | 1,200 至 9,000 | 优化器更新次数。每步在线生成新样本，无固定数据集轮次 |
| `train_db` | 通常为 7，`single_64` 为 12，`single_256` 为 17，`dual_4_8` 为 10 | 只控制训练噪声强度，评估范围由 `start_db` 和 `stop_db` 控制 |
| `fixed_energy` | 主实验为 `False` | 主实验统一缩放整个码本。扩展实验 `fixed_energy` 将其设为 `True`，对每条码字分别归一化 |
| `batch_size` | 通常为 1,024，`single_256`、`dual_4_8` 为 2,048 | 每步每用户的训练消息数。减小可降低训练显存需求 |
| `learning_rate` | 0.003 | Adam 初始学习率，随训练进度按余弦曲线降到接近初值的 10% |

程序根据 $M=2^k$ 和 $R=k/n$ 自动计算 `messages` 与 `rate`。单组参数可在 `EXPERIMENTS` 的对应条目中调整。例如，下列配置将 `single_16` 的训练步数设为 5,000，初始学习率设为 0.001。

```python
"single_16": Experiment(1, 1, 4, 5000, learning_rate=0.001),
```

修改后执行 `python main.py --experiment single_16 --device cuda` 重新训练该组模型。对照实验应分别保存修改前后的配置与输出。

#### 正式评估与快速模式

| 参数 | 正式模式 | `--quick` | 作用 |
|---|---:|---:|---|
| `Experiment.steps` | 按实验配置 | 100 | 训练更新次数 |
| `Experiment.batch_size` | 1,024 或 2,048 | 256 | 每步每用户的训练样本数 |
| `Evaluation.start_db` | −2 | 0 | 测试起点，包含该点 |
| `Evaluation.stop_db` | 14，`single_64` 为 18，`single_256` 为 22 | 4 | 测试终点，包含该点，间隔 1 dB |
| `Evaluation.batch_size` | 32,768 | 2,048 | 每批每用户的测试块数，末批按剩余配额调整 |
| `Evaluation.min_blocks` | 131,072 | 2,048 | 每个信噪比、每用户的最低测试块数 |
| `Evaluation.min_errors` | 300 | 50 | 达到最低块数后，各用户的 AE 和基线分别需累计的最少错误数 |
| `Evaluation.max_blocks` | 1,000,000 | 4,096 | 每个信噪比、每用户的测试块数上限 |

每个信噪比下，程序按批次累计测试块数和错误数。达到最低测试块数且所有用户的两种方法均满足错误数阈值时，评估结束。若未满足该条件，则在达到最大测试块数时结束。高信噪比下的错误事件较少，通常需要更多样本。

快速模式的参数在 [main.py](main.py) 的 `run()` 中设置，仅用于验证程序流程。性能比较采用正式评估数据。

#### 配置生效范围与复现条件

- **重新训练**　`--mode all` 从 `config.py` 读取预设值。网络结构、功率约束或训练参数发生变化后，需重新训练模型。
- **模型复测**　`--mode evaluate` 从实验目录的 `config.json` 读取 `experiment`、`evaluation` 和 `seed`。仅调整扫描上限时，修改 `evaluation.stop_db` 后复测即可，无需重新训练。
- **固定能量对照**　运行或重绘 `fixed_energy` 时，程序逐组检查八组主实验的 `experiment` 和 `evaluation` 是否与 [config.py](config.py) 中的预设完全一致。更改扫描范围、批大小或采样停止条件都会使校验失败。运行全部扩展实验时也会执行这项检查。
- **随机性控制**　各组独立重置种子，随项目提供的结果采用训练种子 42、测试种子 43。复现时应保持软件版本、设备、模型配置与采样条件一致。跨设备或跨版本训练可能产生不同的星座方向和错误计数。

#### 新增主实验配置的适用条件

现有单用户基线按每条消息发送 1 个方形 QAM 符号实现。双用户基线要求每个活跃符号的比特数 $2k/n$ 为正偶数。除 `dual_1_1` 采用跨消息配对外，每条消息均需对应整数个 QAM 符号。对于 `dual_1_1`，每个测试批次的消息数均须为偶数，包括最后一批。

综合图采用每组四个实验的固定布局。扩充实验预设时，需同步核对 [communication.py](communication.py) 和 [evaluate.py](evaluate.py) 的调制映射，以及 [plot.py](plot.py) 的图表布局。

## 实验结果与数据说明

八组实验共提供 24 张分实验图和 4 张综合图，均为 300 dpi 的 PNG 文件。[plot.py](plot.py) 采用 Matplotlib 的 Agg 后端，直接将图表保存至实验子目录及 `figures/`，不弹出交互窗口。程序在终端末尾输出 `Results:` 及结果目录路径。

### 综合图表

| 图表 | 比较对象 | 图例与分析要点 |
|---|---|---|
| [single_constellations.png](results/figures/single_constellations.png) | 四种消息数下的星座分布 | 从左至右、从上至下依次为 4、16、64、256 点。各子图同时展示 AE 与同阶 QAM |
| [single_bler.png](results/figures/single_bler.png) | 四种消息数下的 AE 与 QAM | 同色曲线对应相同的消息数和速率。圆点实线表示 AE，方块虚线表示 QAM。4、16 点的测试上限为 14 dB，64、256 点分别为 18、22 dB |
| [dual_constellations.png](results/figures/dual_constellations.png) | 四种配置的逐时隙 I/Q 投影 | 第一行展示 $(1,1)$ 和 $(2,2)$，第二、三行分别展示 $(4,4)$ 和 $(4,8)$。共 11 幅子图，每幅对应一个复时隙。蓝点和红叉分别代表用户 1 和用户 2 |
| [dual_bler.png](results/figures/dual_bler.png) | 四组双用户配置下的 AE 与 TS | 同色曲线对应相同的 $(n,k)$。实线表示 AE 平均 BLER，虚线表示 TS 平均 BLER |

### 分组实验图表

下表所列现象对应项目附带的正式结果。各行链接分别指向该组的星座图、训练损失曲线和 BLER 曲线。

| 实验 | 星座 | 训练损失 | 性能曲线 | 主要现象 |
|---|---|---|---|---|
| `single_4` | [4 点](results/single_4/constellation.png) | [损失](results/single_4/loss.png) | [BLER](results/single_4/bler.png) | 四个星座点近似构成旋转后的正方形，AE 与 4-QAM 的性能接近 |
| `single_16` | [16 点](results/single_16/constellation.png) | [损失](results/single_16/loss.png) | [BLER](results/single_16/bler.png) | 星座点分布在不同半径上，训练损失在初期快速下降，后期趋于稳定 |
| `single_64` | [64 点](results/single_64/constellation.png) | [损失](results/single_64/loss.png) | [BLER](results/single_64/bler.png) | 达到 1% 和 0.1% BLER 时，AE 相对 64-QAM 的信噪比增益分别约为 0.322 dB 和 0.313 dB |
| `single_256` | [256 点](results/single_256/constellation.png) | [损失](results/single_256/loss.png) | [BLER](results/single_256/bler.png) | 19 dB 时，AE 与 256-QAM 的 BLER 分别约为 0.949% 和 1.170% |
| `dual_1_1` | [1 个时隙](results/dual_1_1/constellation.png) | [损失](results/dual_1_1/loss.png) | [BLER](results/dual_1_1/bler.png) | 两用户各自的两点连线近似正交，两个用户的 BLER 接近 |
| `dual_2_2` | [2 个时隙](results/dual_2_2/constellation.png) | [损失](results/dual_2_2/loss.png) | [BLER](results/dual_2_2/bler.png) | 两个时隙的星座投影不同，AE 与 TS 的平均 BLER 曲线接近 |
| `dual_4_4` | [4 个时隙](results/dual_4_4/constellation.png) | [损失](results/dual_4_4/loss.png) | [BLER](results/dual_4_4/bler.png) | 两个用户的星座沿不同方向展开。7 至 8 dB 时，AE 平均 BLER 低于 TS |
| `dual_4_8` | [4 个时隙](results/dual_4_8/constellation.png) | [损失](results/dual_4_8/loss.png) | [BLER](results/dual_4_8/bler.png) | 每用户具有 256 条码字，单时隙投影较密集。11 至 13 dB 时，AE 平均 BLER 低于 TS |

### 扩展实验概览

| 扩展实验 | 核心问题与观测结果 | 主要图表 |
|---|---|---|
| [固定能量](experiments/README.md#固定能量对照) | 单时隙下，固定码字能量将星座限制在单位圆上。与平均功率约束相比，单用户四点星座的性能接近，16、64 和 256 点星座的 BLER 大幅升高。双用户中，性能损失在 `dual_4_8` 组最明显 | [单用户](results/experiments/fixed_energy/figures/single_comparison.png) · [双用户](results/experiments/fixed_energy/figures/dual_comparison.png) |
| [训练信噪比](experiments/README.md#信噪比调度对照) | 八组平均功率模型采用五种训练策略，共 130 次训练。部分策略降低了区间平均 BLER，但未在各组低误块率门限下取得一致增益 | [增益热图](results/experiments/snr/gain.png) · [相对 BLER](results/experiments/snr/relative_bler.png) |
| [单用户码本几何](experiments/README.md#单用户码本几何分析) | 16、64、256 点星座的最小距离均小于同阶 QAM，平均最近邻距离均较大，超过基线点距的码字占 58.2% 至 64.1% | [距离统计](results/experiments/geometry/geometry.csv) · [累积分布](results/experiments/geometry/neighbors_cdf.png) |
| [双用户子空间与码本几何](experiments/README.md#双用户信号子空间与码本几何分析) | 三组多时隙码本的最小主夹角为 88.89° 至 89.69°。两个四时隙配置中，双方的最小投影距离均超过 TS 点距 | [正交性演化](results/experiments/pca/orthogonality.png) · [投影码本统计](results/experiments/pca/geometry.csv) |

**性能增益来自码本几何优化。** 联合训练调整码字位置和接收机的判决边界。三组单用户高阶星座中，多数码字的最近邻距离超过同阶 QAM 的点距。两组双用户四时隙模型中，各用户码本投影到自身主子空间后，所有码字的最近邻距离均超过 TS 网格的点距。相邻消息更容易区分，这解释了上述五组模型在 1% 和 0.1% 两档目标 BLER 下的信噪比增益。

**双用户通过近似正交的子空间抑制干扰。** 三组多时隙模型中，两个用户在各时隙均发送信号。联合训练使双方的码字集中在近似正交的子空间内，因此另一用户的信号在目标用户主子空间内的投影很小。分时传输同样能隔离用户，四时隙模型相对 TS 的额外增益来自各自子空间内的码字排布。

主实验的星座图按复时隙展示 I/Q 坐标。扩展实验将同一消息的所有时隙合并成一条码字，分别给出 [dual_2_2](results/experiments/pca/dual_2_2_pca.png)、[dual_4_4](results/experiments/pca/dual_4_4_pca.png)、[dual_4_8](results/experiments/pca/dual_4_8_pca.png) 的共同坐标投影。计算方法、指标含义与数值分析见[扩展实验说明](experiments/README.md)。

### 性能指标与图表解读

#### 星座图

`constellation.png` 以同相分量 I 为横轴、正交分量 Q 为纵轴，展示发射机输出的无噪声码字。单用户图中的蓝点表示 AE，红叉表示传统 QAM。双用户图中的蓝点和红叉分别表示用户 1 和用户 2 的发射信号。

当 $n>1$ 时，每条码字包含 $2n$ 个实数分量。程序将码本从 $(M,2n)$ 重排为 $(M,n,2)$，第 $j$ 幅子图 `Symbol j` 展示所有消息的 $(I_j,Q_j)$ 坐标。不同码字在某一时隙的投影可能重合，接收机仍可利用其余时隙的信息进行联合判决。

#### 训练损失曲线

`loss.png` 以参数更新步数为横轴、交叉熵为纵轴，纵轴采用对数刻度。每个采样点表示一个记录区间内的平均损失，默认每 50 步记录一次。双用户图中的蓝线、红线表示各用户损失，深色虚线表示用于优化的加权损失。损失曲线反映训练收敛情况及两用户之间的差异，通信可靠性由测试阶段的 BLER 衡量。

#### 块错误率曲线

`bler.png` 以每比特能量与噪声功率谱密度之比 $E_b/N_0$ 为横轴，单位为 dB。纵轴为对数刻度的 BLER，相邻主刻度相差 10 倍。双用户图中的两条点线表示各用户的 AE 错误率，深色实线和绿色虚线分别表示 AE 与 TS 的平均错误率。

- **相同信噪比下的可靠性**　BLER 越低，消息恢复的可靠性越高。`dual_4_8` 在 8 dB 时，AE 平均 BLER 约为 4.20%，TS 约为 7.14%。
- **相同目标 BLER 下的性能增益**　以 `dual_4_8` 为例，在相邻采样点之间对 $\log_{10}(\mathrm{BLER})$ 进行线性插值。达到 $10^{-3}$ 的 BLER 时，AE 和 TS 所需的 $E_b/N_0$ 分别约为 11.18 dB 和 12.04 dB，估计增益约为 0.86 dB。
- **有限样本的影响**　零错误点在 CSV 中保留为 0，在对数图中省略。有限样本下未观测到错误不能证明真实错误率为零。高信噪比下的微小差异应结合测试块数和错误计数判断。

#### 零错误点与测试样本量

以 [single_4 的逐点计数](results/single_4/bler.csv)为例，10 dB 时在 1,000,000 块中观测到 6 个 AE 错误块，11 dB 时同样的样本量下未观测到错误。对数纵轴无法表示 0，因此曲线止于最后一个非零点。零错误无需填充人为设定的极小值。

若单用户各块独立、错误概率恒为 $p$，在预定的 $N$ 块内出现零次错误的概率为 $(1-p)^N$。令该概率为 0.05，可以得到零错误时的单侧 95% 置信上限

$$
p_{\mathrm{upper}}=1-0.05^{1/N}\approx 3/N.
$$

因此，单用户 100 万块零错误对应的上限约为 $3\times10^{-6}$。双用户共享叠加信号，同一时隙的两次判决可能相关。应优先按用户分别估计上限，不能直接将 `mean` 行视为双倍数量的独立试验。

样本量应根据目标 BLER 和期望错误数确定。估计 $10^{-3}$ 附近的性能时，约 30 万块即可期望观测到 300 个错误。若目标为 $10^{-5}$，达到相同的期望错误数约需 3,000 万块。只需比较 1% 或 0.1% 门限时，优先检查门限附近的实际错误计数，无需为消除所有零值而增加整条曲线的测试量。

#### 临时加测与恢复

以 `single_4` 为例，若需加测指定区间并保留原有的[固定能量对照条件](#配置生效范围与复现条件)，可按以下步骤操作。

1. 将 `results/single_4/` 整个目录备份到项目外，再按需修改原目录 `config.json` 中的 `evaluation.start_db`、`evaluation.stop_db` 和 `evaluation.max_blocks`。
2. 运行 `python main.py --mode evaluate --experiment single_4 --device cuda`。该命令保留模型权重，覆盖本组的配置、评估数据和图表，不会拼接新旧测试区间。
3. 另存加测结果，再用备份恢复整个实验目录。若只备份了原始 `config.json`，恢复该文件后还需重新执行第 2 步的命令，使数据和图表与配置一致。
4. 单组复测不会更新综合图。若加测期间另行重绘了单用户综合图，恢复后运行 `python main.py --mode plot --experiment single`。双用户综合图使用 `--experiment dual`。

### 结果文件与数据字段

#### 实验配置与模型权重

以 [dual_4_8/config.json](results/dual_4_8/config.json) 为例，`experiment` 保存网络与训练参数，`evaluation` 保存测试范围与停止条件，`seed` 记录训练种子。`python` 和 `torch` 记录训练环境版本，`train_device` 和 `test_device` 分别记录训练设备及最近一次评估设备。

CUDA 训练额外记录显卡型号 `gpu`、CUDA 版本 `cuda` 和峰值显存 `train_peak_mib`。峰值显存以 MiB 为单位，统计训练期间 PyTorch 为张量分配的显存，统计范围与任务管理器中的整卡显存占用不同。

`model.pt` 保存各用户编码器和解码器的参数与缓冲区。复测时，程序依据同组配置重建网络并加载权重。权重文件未保存优化器状态，当前入口不支持从中断位置继续训练。

`dual_2_2`、`dual_4_4` 和 `dual_4_8` 还各自保存一份 `checkpoints.pt`。文件以已完成的更新步数为键，保存两用户网络的权重快照。记录时点包括初始化（第 0 步）、第 1、5、10、25、50、100、200 步和每完成 10% 训练时的状态，重复步数只保存一次。正式配置分别产生 17、18、18 个检查点。复测和重绘均保留这些文件。

#### 训练记录

[training.csv](results/dual_4_8/training.csv) 按统计区间记录学习率、损失及用户权重。

| 字段 | 定义 |
|---|---|
| `step` | 统计区间结束时的累计更新次数。例如首行 `50` 对应第 1 至 50 步 |
| `lr` | 区间最后一步的学习率 |
| `loss` | 区间内各步加权总损失的平均值 |
| `loss_1`、`loss_2` | 各用户交叉熵的区间平均值。单用户仅记录 `loss_1` |
| `weight_1`、`weight_2` | 各用户损失权重的区间平均值。单用户仅记录 `weight_1=1` |

训练程序先计算每一步的加权损失，再对整个区间求平均。由于用户权重随训练步变化，使用表中的平均权重和平均损失重新加权可能产生偏差。终端中的 `loss A -> B` 分别表示首个和最后一个记录区间的平均总损失。

#### 星座坐标

[constellation.csv](results/dual_4_8/constellation.csv) 中，`user` 和 `slot` 分别为从 1 开始的用户编号和复时隙编号，`message` 为从 0 开始的消息编号，`i`、`q` 为对应的实部和虚部。按 `user`、`message` 筛选后，按 `slot` 升序排列即可重建完整码字。

以 `dual_4_8` 为例，前四行数据对应用户 1 的消息 0。首个时隙的复数符号约为 $-0.8996-0.6546j$。全表包含 $2\times256\times4=2048$ 行数据。单用户图中的 QAM 参照点由绘图程序独立计算。

#### 误块统计

[bler.csv](results/dual_4_4/bler.csv) 以一条原始消息为一个统计块。只要判决的消息编号与发送编号不同，就计为一个错误块，无论该消息包含多少个错误比特。BLER 按消息统计，误比特率（BER）按比特统计。

| 列名 | 含义 |
|---|---|
| `ebn0_db` | 当前测试的 $E_b/N_0$，单位 dB |
| `user` | 单用户为 `1`。双用户每个信噪比下各有 `1`、`2` 和 `mean` 三行 |
| `blocks` | 当前行的消息总数。`mean` 行记录两个用户的块数之和 |
| `ae_errors`、`baseline_errors` | AE 和对照方案的错误块数。单用户对照为 QAM，双用户为 TS |
| `ae_bler`、`baseline_bler` | 对应错误块数除以 `blocks`。数值为小数，乘以 100 得百分数 |

下表节选自 `dual_4_4` 在 $E_b/N_0=8$ dB 时的评估结果。

| 用户 | 测试块数 | AE 错误块 | TS 错误块 | AE BLER | TS BLER |
|---|---:|---:|---:|---:|---:|
| 1 | 1,000,000 | 302 | 725 | 0.000302 | 0.000725 |
| 2 | 1,000,000 | 274 | 741 | 0.000274 | 0.000741 |
| mean | 2,000,000 | 576 | 1,466 | 0.000288 | 0.000733 |

AE 的平均 BLER 为 $(302+274)/2{,}000{,}000=0.000288$，即 0.0288%。由于两位用户的测试块数相等，合并统计结果等于各用户 BLER 的算术平均值。`mean` 行已包含两位用户的数据，汇总时应避免重复计数。
