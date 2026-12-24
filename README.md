# GAT-GM

<font size=1>Prediction of Drug Properites using GAT-FPGNN with 3D Features</font>

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](#)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.13.0-EE4C2C?logo=pytorch&logoColor=white)](#)
[![CUDA](https://img.shields.io/badge/CUDA-11.7-success?logo=nvidia&logoColor=white)](#)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-success?logo=nvidia&logoColor=white)](#)
[![RDKit](https://img.shields.io/badge/RDKit-2024.03.6-00CC00?logo=rdkit&logoColor=white)](#)
[![Model](https://img.shields.io/badge/Model-FPGNN%20%2B%203D--GAT%20%2B%20RDKit-ff69b4)](#)
![Version](https://img.shields.io/badge/version-1.2.0-blue)

# 使用 (Usage)

## 1.环境部署：

- 本研究基于Ubuntu系统，强烈建议使用Ubuntu系统运行
- 构建conda环境使用<a href="https://anaconda.org/">anaconda</a>，点击前往官网下载，可以参考<a href="https://blog.csdn.net/JineD/article/details/129507719">这篇教程</a>
- 建议使用VSCode，以免产生不必要的麻烦

  使用environment文件搭建环境，按照自己是否有NVIDIA显卡选择cpu/gpu，I卡和A卡请使用CPU版本。
- 查看显卡驱动支持的CUDA（不是已安装CUDA的版本）：

```
nvidia-smi
```

- 驱动支持CUDA<12.0：

```
conda env create -f environment-gpu-117.yaml
```

- 驱动支持CUDA>=12.0：

```
conda env create -f environment-gpu-128.yaml
```

- CPU：

```
conda env create -f environment-cpu.yaml
```

- 激活环境：

```
conda activate miku
```

之后请检查numpy的版本，确保在1.x（建议1.26.4）

**排错：**

- 报错：is excluded by strict repo priority

```
conda config --set channel_priority flexible
```

- 如果因网络等问题安装中断，请使用update指令如：

```
conda env update -f environment-gpu-128.yaml
```

- 中国大陆地区部分包的安装需要科学上网

**文件结构：**

```
├── data  *训练用数据集
├── gatgm  
│   ├── __init__.py 
│   ├── data  
│   │   ├── __init__.py  
│   │   ├── data.py  
│   │   ├── graph.py  
│   │   ├── pubchemfp.py  
│   │   └── scaffold.py  
│   ├── model  
│   │   ├── __init__.py 
│   │   └── gatgm.py 
│   ├── tool  
│   │   ├── __init__.py  
│   │   ├── abstract.py  
│   │   ├── args.py  
│   │   └── tool.py  
│   └── train  
│       ├── __init__.py  
│       └── train.py  
├── bayes_tune.py  *寻优
├── predict.py  *预测
├── train.py  *训练
└── utils.py
```

## 2.运行

### 通用参数

| 参数名                 | 类型/可选值                         | 默认值         | 说明                                                                   |
| ---------------------- | ----------------------------------- | -------------- | ---------------------------------------------------------------------- |
| `--data_path`        | str                                 | 无（必填）     | 输入的训练数据集 CSV 文件路径                                          |
| `--save_path`        | str                                 | `model_save` | 训练好的模型保存目录                                                   |
| `--log_path`         | str                                 | `log`        | 日志文件保存目录                                                       |
| `--dataset_type`     | `classification` / `regression` | 无（必填）     | 数据集任务类型：分类或回归                                             |
| `--is_multitask`     | int (0/1)                           | 0              | 是否为多任务学习，0=单任务，1=多任务                                   |
| `--train_each_label` | 标志（无需值）                      | False          | 开启对多标签任务进行拆分训练（每个标签独立训练一个模型），否则联合训练 |
| `--task_num`         | int                                 | 1              | 多任务学习中的任务数量                                                 |
| `--seed`             | int                                 | 0              | 随机种子（用于数据划分和模型初始化）                                   |
| `--batch_size`       | int                                 | 50             | 批次大小（训练/推理/解释模式通用）                                     |

### 数据划分相关

| 参数名            | 类型/可选值               | 默认值              | 说明                                                     |
| ----------------- | ------------------------- | ------------------- | -------------------------------------------------------- |
| `--split_type`  | `random` / `scaffold` | `random`          | 数据划分方式：随机划分或基于骨架（scaffold）划分         |
| `--split_ratio` | float（三个数）           | `[0.8, 0.1, 0.1]` | 训练/验证/测试集划分比例，例如 `0.8 0.1 0.1`           |
| `--val_path`    | str                       | None                | 额外的验证集 CSV 文件路径（可选）                        |
| `--test_path`   | str                       | None                | 额外的测试集 CSV 文件路径（可选）                        |
| `--num_folds`   | int                       | 1                   | 交叉验证的折数（>1 时启用多次独立随机试验，非严格 k 折） |

### 训练超参数

| 参数名                | 类型/可选值                      | 默认值               | 说明                                                                                                                   |
| --------------------- | -------------------------------- | -------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| `--epochs`          | int                              | 30                   | 训练总轮数                                                                                                             |
| `--patience`        | int                              | 10                   | 早停耐心值：验证集指标多少轮不提升就停止训练                                                                           |
| `--metric`          | `auc` / `prc-auc` / `rmse` | 自动根据任务选择     | 评估指标，分类默认 `auc`，回归默认 `rmse`                                                                          |
| `--init_lr`         | float                            | `1e-4`             | NoamLR 初始学习率（`reinforce` 模式下会被覆盖为 `5e-5`）                                                           |
| `--max_lr`          | float                            | `1e-3`             | NoamLR 最大学习率（`reinforce` 模式下会被覆盖为 `5e-5`）                                                           |
| `--final_lr`        | float                            | `1e-4`             | NoamLR 最终学习率（`reinforce` 模式下会被覆盖为 `1e-5`）                                                           |
| `--warmup_epochs`   | float                            | `2.0`              | NoamLR 学习率预热轮数（`reinforce` 模式下会被覆盖为 `1.0`）                                                        |
| `--num_lrs`         | int                              | 1                    | 学习率调度器数量                                                                                                       |
| `--double_div_mask` | bool (`true`/`false`)        | True                 | 是否在 `epoch_train` 损失计算中额外除以 `mask.sum()`                                                               |
| `--cuda`            | bool (`true`/`false`)        | 自动检测是否可用 GPU | 是否启用 CUDA（默认自动检测；`reinforce` / `predict` / `hyper` / `interfp` / `intergraph` 模式下均自动检测） |

### 指纹、3D 特征与缓存设置

| 参数名                | 类型/可选值            | 默认值       | 说明                                                            |
| --------------------- | ---------------------- | ------------ | --------------------------------------------------------------- |
| `--fp_type`         | `morgan` / `mixed` | `mixed`    | 分子指纹类型：纯 Morgan 指纹或混合指纹                          |
| `--use_3d_features` | 标志（无需值）         | False        | 是否启用 3D 空间特征提取并在 GAT 中使用                         |
| `--edge_dim`        | int                    | 20           | GAT 中 3D 边特征的维度                                          |
| `--rdkit_threads`   | int                    | 0            | RDKit ETKDGv3 线程数（0 为自动检测；服务器建议设为 1 避免死锁） |
| `--rdkit_seed`      | int                    | 42           | RDKit 3D 构象生成的随机种子                                     |
| `--cache_dir`       | str                    | `3d_cache` | 3D 特征缓存存储目录                                             |
| `--cache_share`     | 标志（无需值）         | False        | 启用后不在缓存目录路径后追加数据集名称                          |

### GAT（图注意力网络）参数

| 参数名            | 类型/可选值 | 默认值 | 说明                     |
| ----------------- | ----------- | ------ | ------------------------ |
| `--nhid`        | int         | 64     | GAT 注意力头的隐藏层维度 |
| `--nheads`      | int         | 4      | 注意力头数               |
| `--dropout_gat` | float       | 0.1    | GAT 层的 Dropout 比例    |

### FPN（指纹全连接网络）参数

| 参数名         | 类型/可选值 | 默认值 | 说明                         |
| -------------- | ----------- | ------ | ---------------------------- |
| `--fp_2_dim` | int         | 256    | 指纹分支第一层全连接后的维度 |
| `--dropout`  | float       | 0.1    | 指纹分支的 Dropout 比例      |

### 多模态融合与共享维度参数

| 参数名               | 类型/可选值                                                      | 默认值     | 说明                                                            |
| -------------------- | ---------------------------------------------------------------- | ---------- | --------------------------------------------------------------- |
| `--hidden_size`    | int                                                              | 256        | GAT、FPN、最终 FFN 共享的隐藏层维度                             |
| `--fusion_mode`    | `fpn_only` / `gat_only` / `linear` / `gate` / `concat` | `concat` | 多模态融合策略                                                  |
| `--fusion_alpha`   | float                                                            | 0.5        | 线性融合权重（仅在 `fusion_mode=linear` 时生效）              |
| `--fusion_heads`   | int                                                              | 4          | 融合模块注意力头数（预留参数）                                  |
| `--fusion_dropout` | float                                                            | None       | 模态融合模块的 Dropout 比例（为 `None` 时复用 `--dropout`） |

### 预测与解释模式专用参数（predict / interfp / intergraph）

| 参数名             | 类型/可选值 | 默认值         | 说明                                               |
| ------------------ | ----------- | -------------- | -------------------------------------------------- |
| `--predict_path` | str         | 无（必填）     | 待预测或待解释的分子 CSV 文件路径                  |
| `--model_path`   | str         | 无（必填）     | 训练好的模型文件路径（`.pt`）                    |
| `--result_path`  | str         | `result.txt` | 预测结果输出路径（`predict` / `interfp` 模式） |
| `--figure_path`  | str         | `figure`     | 可视化图表保存目录（`intergraph` 模式）          |

### 使用模式对应函数

| 运行模式         | 对应函数                      | 主要用途                 |
| ---------------- | ----------------------------- | ------------------------ |
| 训练             | `set_train_argument()`      | 正常训练模型             |
| 预测             | `set_predict_argument()`    | 使用训练好的模型进行预测 |
| 超参数搜索       | `set_hyper_argument()`      | 进行超参数自动搜索       |
| 指纹解释性分析   | `set_interfp_argument()`    | 分析重要指纹位           |
| 图结构解释性分析 | `set_intergraph_argument()` | 生成注意力图可视化       |

### e.g.

训练

```
python train.py \
  --data_path data/bace.csv \
  --dataset_type classification \
  --use_3d_features \
  --fusion_mode concat \
  --hidden_size 300 \
  --fp_2_dim 256 \
  --dropout 0.2 \
  --batch_size 32 \
  --epochs 200 \
  --patience 10 \
  --seed 0 \
  --save_path model_save/bace_seed0
```

**贝叶斯寻优**

`bayes_tune.py` 基于 Optuna 对 `dropout`、`dropout_gat`、`nheads`、`hidden_size`、`fp_2_dim`、`init_lr`、`max_lr`、`final_lr` 等超参数进行搜索，以验证集指标作为优化目标并将最优结果记录到 `bayes_trials/debug.log`。按数据集切换 `DATA_PATH`、任务类型与标签数等后直接运行：

**Bash**

```
python bayes_tune.py
```

**预测**

**Bash**

```
python predict.py \
  --predict_path data/your_dataset.csv \
  --model_path model_save/bace/Seed_0/model.pt \
  --result_path result/your_result.csv \
  --batch_size 512
```

**--bach_size**根据显存调整，**--dataset_type**根据任务类型（分类/回归）调整，rdkit_threads根据CPU核数调整。大部分控制台输出也可以在日志里找到，默认在log/debug.log

<br>

# 原理 (Principle)

本项目构建了一个融合  **3D 增强图注意力网络（GAT）** 、**分子指纹网络（FPN）** 与 **RDKit 2D 三轨描述符编码器** 的多模态分子属性预测框架，并通过 **原子级交叉注意力（NodeLevelCrossAttention）** 与 **多模态融合模块（ModalityFusion）** 完成跨模态信息整合。

## 整体架构

<img width="4892" height="2752" alt="GAT-GMtoumei" src="https://github.com/user-attachments/assets/b2cdcc8d-bc71-4997-a77e-df48830cb38d" />





## 核心模块说明

1. **分子预处理与多模态输入构建**

* **分子清洗与去盐**：解析 SMILES 后去除盐离子并保留最大分子碎片（重原子图）。
* **3D 构象与特征提取**：在 `--use_3d_features` 开启时，使用 ETKDGv3 生成多构象并经 MMFF94 优化筛选最低能量构象，提取原子间距离/RBF 特征、成键与空间邻接关系、二面角（sin\cos）、氢键供受体信息、质心距离、空间位阻及全局 3D 特征，支持按数据集或共享目录缓存（`3d_cache`）；构象生成失败时自动回退至 2D 距离矩阵或零特征填充。
* **指纹分支（FPN）**：支持 `morgan`（1024 维）与 `mixed`（默认，MACCS + ErG + PubChem 共 1489 维），经 `Linear -> Dropout -> ReLU -> Linear` 映射到 `hidden_size`。
* **RDKit 2D 三轨特征（`RDKitTrackFusion`）**：将描述符拆分为物理值轨、计算失败掩码轨与极值掩码轨；批处理时对物理值轨做中位数填充与标准化，掩码轨保留 `0/1` 状态，经门控与偏置融合及 `LayerNorm` 输出 `rdkit_h`。

2. **3D 增强 GAT 与原子序列提取**

* 每个重原子编码为 `135` 维特征（原子类型、度、形式电荷、手性、氢原子数、杂化方式、芳香性、归一化原子量 + 质心距离与空间位阻）。
* `GATLayer` 在注意力打分中融合邻接掩码、RBF 距离投影、22 维边特征投影、软距离门控与距离截断（cutoff），多头拼接后输出原子级表征 `node_seq` 与分子级均值池化向量 `gat_h`；若提供 `global_3d`，还会通过 Cross-Attention 做残差融合与 `LayerNorm`。

3. **原子级交叉注意力（`NodeLevelCrossAttention`）**

* 以 `fpn_h` 与 `rdkit_h` 分别为 `Query`，以补齐后的原子序列 `node_seq`（配合 `padding_mask` 屏蔽填充位）为 `Key` 和 `Value`，通过多头交叉注意力获取原子上下文，并经门控残差与 `LayerNorm` 得到 `fused_fpn` 与 `fused_rdkit`。

4. **多模态融合与预测头（`ModalityFusion` & `FFN`）**

* 支持 `fpn_only`、`gat_only`、`linear`、`gate`、`concat` 等融合策略：
* `concat`：拼接 `[gat_h, fused_fpn, fused_rdkit]`（`3 * hidden_size`）并经 MLP 映射回 `hidden_size`。
* `gate`：基于三路特征计算自适应门控权重进行加权融合与残差归一化。
* `linear`：按 `--fusion_alpha` 进行线性组合。
* 融合特征进入含 `ResidualBlock` 的 `FFN` 输出任务预测；分类任务训练时使用 `BCEWithLogitsLoss`（结合 `pos_weight`、`mask` 与 `task_weights`），推理阶段自动施加 `Sigmoid`；回归任务使用 `MSELoss`。

## 训练与优化策略

* **优化器与调度器**：采用 `Adam` 配合 `NoamLR`（线性 warmup 后指数衰减）。
* **早停与模型保存**：监控验证集指标，连续 `--patience` 轮无提升提前终止，保存验证集最佳权重（`model.pt`）。
* **划分与任务支持**：支持单任务与多任务（含逐标签独立训练 `--train_each_label`）、随机划分与骨架划分。

## 结果

| 数据集名称	| 任务类型|	任务数量 |	划分方式 |	评估指标 |	测试集平均性能|
|------------|----------|--------|--------|---------|---------------|
|BBBP|	二分类	|1	|Random / Scaffold|	ROC-AUC	|0.935/0.902|
|BACE	|二分类|	1	|Random / Scaffold|	ROC-AUC|	0.885/0.862|
|Tox21	|二分类|	12|	Random / Scaffold|	ROC-AUC	|0.852/0.825|
|HIV	|二分类|1	|Scaffold|	ROC-AUC|	0.800|
|ESOL|回归	|1	|Random|	RMSE	|0.592|

# 注释

1.该研究参考了<a href="https://github.com/idrugLab/FP-GNN">FP-GNN</a>模型

2.该模型由大连医科大学附一临床2023**刘骐**、基础生工2021**马铭泽**、基础生工2019**张斌**共同完成，由大连医科大学基础医学院**宋涛**老师指导，使用请注明出处

3.建议在运行过程中使用Htop工具监视CPU状态，下载：

```
sudo apt install htop
```

同时监视显卡状态：

```
watch -n 1 nvidia-smi
```

4.所有模型都不是万能的，该模型可能在某些数据集的训练效果较好，但部分数据集表现较差，部分情况下重新做贝叶斯寻优会更有效，否则建议使用其他模型。
&emsp;
