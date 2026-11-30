# UVDownscaler

UVDownscaler 是一个面向福建近海区域的深度学习风场降尺度项目。它将 ERA5 0.25° 的
`u10/v10` 三小时历史场插值到 0.025° ICON 网格，并以高分辨率地形和海陆掩码为条件，
先训练确定性的海陆双头残差 U-Net，再冻结该模型并用 EDM 扩散模型学习
`truth - deterministic_prediction` 的残差集合。

## 数据契约

- 输入为 `t-2h`、`t-1h`、`t` 三个低分辨率时刻，变量顺序固定为 `u10,v10`。
- 目标为同一 `t` 的 ICON `u_10m,v_10m`。高分辨率纬度和经度按源文件顺序保留，
  因此降序纬度无需翻转输出。
- 每个样本还包含目标时间 `t` 的 4 维 `time_features`（float32），顺序固定为
  `sin_time_of_day,cos_time_of_day,sin_day_position,cos_day_position`。时间按无时区解析值
  直接使用；`time_of_day` 包含小时、分钟和秒的小数，`day_position` 使用从 0 开始的
  年内日序加日内小数并除以该年实际天数（365 或 366）。编码版本为
  `periodic-sin-cos-v1`，并写入 checkpoint 数据契约。
- 静态变量为 `elevation` 与 `land_sea_mask`，mask 中 `1=land`、`0=sea`。
- split 由目标时间年份决定：训练 `2019-2022`、验证 `2023`、测试 `2024`。历史
  低分辨率输入允许跨年查询，但目标不能跨 split。2024 年只使用高低分辨率时间交集。
- 插值在目标坐标范围内部使用双线性方法，超出源网格的窄边条使用最近的边界值，
  不做外推。
- 地形归一化前执行 `sign(h) * log1p(abs(h))`。风、地形统计量只从训练目标与静态
  地形计算，并写入 checkpoint；验证、测试和预测不会重新拟合统计量。

确定性 U-Net 与扩散 EDM 去噪网络共享带时间 FiLM 的 U-Net 骨干。`time_features`
先经过 `Linear(4,D) -> SiLU -> Linear(D,D)` 编码，默认 `D=8`，由
`model.time_embedding_dim` 配置且必须为正数。编码结果以 `x * (1 + scale) + shift`
调制 stem、每级下采样块、bottleneck 和每级上采样块；所有 FiLM 投影初始为零，因此
训练开始时为恒等变换。时间向量不作为空间条件通道，扩散网络的空间条件仍为 10 通道。

数据文件不进入仓库。配置中使用 `${UVDOWNSCALER_DATA_ROOT}` 指向数据目录：

```bash
export UVDOWNSCALER_DATA_ROOT=/path/to/uv10
```

## Conda 环境

项目固定使用 Python 3.11、PyTorch 2.3.1 CUDA 12.1 和 Lightning 2.3 系列。不要在
`base`、系统 Python 或 `venv` 中运行本项目。

```bash
conda env create -f environment.yml
conda run -n uvdownscaler python -c "import sys, torch; print(sys.executable, torch.__version__, torch.cuda.is_available())"
conda run -n uvdownscaler python -m pip install -e '.[dev]'
```

如果环境已存在，使用：

```bash
conda env update -f environment.yml --prune
```

## 数据检查

首先执行完整的数据结构、时间交集和缺测检查。该命令只读取 NetCDF，不生成训练缓存：

```bash
conda run -n uvdownscaler uvdownscaler inspect-data \
  --config configs/default.yaml \
  --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --output outputs/inspection.json
```

报告包含低/高分辨率网格、每个 split 的完整样本数、目标时间范围、源文件以及非有限
值计数。若只需快速检查时间索引，可加 `--skip-missing`。

## 阶段一：确定性训练

默认使用一张 V100、混合精度 FP16 和 TensorBoard。`training.devices: 2` 会自动启用
双卡 DDP。显式请求 GPU 但 CUDA 不可用时程序直接报错，不会静默退化到 CPU。

```bash
conda run -n uvdownscaler uvdownscaler train \
  --config configs/default.yaml \
  --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --stage deterministic
```

确定性阶段的基础损失 `B_k` 保持为区域 `k` 内 masked SmoothL1 与
`gradient_loss_weight *` masked 水平梯度 L1 之和。可选物理损失在物理 `m s-1`
空间计算：先将按海陆掩码选择的确定性残差加回 baseline，再用训练统计量反归一化；
真值使用未归一化的 `raw_target`。

- `deterministic.speed_loss_weight`：风速损失 `S_k` 的权重。`S_k` 是预测与真值风速
  向量范数之间的 masked PyTorch SmoothL1 损失，默认 `beta=1`。
- `deterministic.direction_loss_weight`：方向损失 `D_k` 的权重。方向使用
  `theta=atan2(v,u)`，最短圆周差为 `atan2(sin(delta_theta), cos(delta_theta))`；
  `D_k=sum(w_target*(1-cos(delta_theta)))/sum(w_target)`，其中
  `w_target=mask*target_speed`。
- `deterministic.direction_min_speed_mps`：方向损失独立使用的真值风速门槛，默认
  `0.5 m s-1`，与 `evaluation.wind_direction_min_speed` 分开配置。仅按真值风速筛选，
  不按预测风速筛选；没有有效格点时方向损失为可反传的 0。

每个区域使用 `L_k=B_k+direction_loss_weight*D_k+speed_loss_weight*S_k`，总损失为
`0.5*(L_land+L_sea)`。验证使用相同的已配置物理项，但不加入水平梯度项；`val_loss`
仍用于早停和最佳 checkpoint 监控。TensorBoard 分别记录 `train_base_loss`、
`train_direction_loss`、`train_speed_loss` 以及对应的 `val_*` 分项。

两个新增权重默认均为 `0.0`，因此默认行为保持为基础损失主导。可通过现有 `--set`
启用作为初始对照：

```bash
conda run -n uvdownscaler uvdownscaler train \
  --config configs/default.yaml --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --stage deterministic \
  --set deterministic.direction_loss_weight=0.05 \
  --set deterministic.speed_loss_weight=0.1
```

上述示例权重只是进行对照实验的起点，不是已验证的最优值；本项目不据此声称精度提升。

训练器使用 AdamW、余弦学习率、早停和 top-1/last checkpoint。结束时生成
`outputs/checkpoints/deterministic.ckpt` 便携 bundle，包含权重、完整配置、训练统计、
通道顺序、网格、时间特征版本与顺序以及时间约定。便携 bundle 使用 schema 2；schema 1
旧 checkpoint 不包含时间 FiLM 契约，会明确报不兼容并需要重新训练。Lightning 的
epoch checkpoint 可用于断点恢复：

```bash
conda run -n uvdownscaler uvdownscaler train \
  --config configs/default.yaml --stage deterministic \
  --resume outputs/checkpoints/deterministic/deterministic-best-epoch=003-val_loss=0.12345.ckpt
```

## 阶段二：扩散训练

扩散训练读取 `training.deterministic_checkpoint`，冻结阶段一模型。它遍历训练目标并在
GPU 上计算 `truth - deterministic_prediction` 的均值与 EDM `sigma_data`，然后训练
预条件去噪网络。条件为三时刻风场、静态场及确定性组合残差，共 10 个空间通道；目标
时间的 4 维周期特征作为独立输入进入 FiLM，不追加到空间条件张量。

扩散阶段使用独立的 `diffusion.train_batch_size`，默认值为 `1`，避免与确定性阶段的
`data.batch_size` 耦合。默认值已在单张 V100 16GB、281x321 真实数据和默认网络规模下
完成前向、反向验证。

```bash
conda run -n uvdownscaler uvdownscaler train \
  --config configs/default.yaml \
  --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --stage diffusion
```

输出为 `outputs/checkpoints/diffusion.ckpt`。该 bundle 同时嵌入冻结的确定性权重、残差
统计量、EDM 参数和数据约定，因此验证与推理不依赖主机上的原确定性文件路径。

## 验证与指标

```bash
conda run -n uvdownscaler uvdownscaler evaluate \
  --config configs/default.yaml --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --stage deterministic --checkpoint outputs/checkpoints/deterministic.ckpt \
  --split val --device cuda --output outputs/metrics/deterministic_val.json

conda run -n uvdownscaler uvdownscaler evaluate \
  --config configs/default.yaml --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --stage diffusion --checkpoint outputs/checkpoints/diffusion.ckpt \
  --split test --device cuda --output outputs/metrics/diffusion_test.json
```

两种阶段均报告 `all/land/sea` 的 RMSE、MAE、bias、风速 RMSE 和
`wind_direction_mae_deg`。风向误差先由 `atan2(v, u)` 计算预测与真值方向，再按
`[-180°, 180°]` 圆周差取绝对值的平均，因此 0°/360° 环绕不会产生虚假大误差。仅当
预测和真值风速都不低于 `evaluation.wind_direction_min_speed`（默认 `0.5 m s-1`）时
才纳入统计；某个区域没有有效格点时该指标为 `null`。扩散阶段额外报告 CRPS、平均
spread、spread-skill ratio 和 spread-skill correlation。评估默认使用配置中
的 16 成员和 18 步 Heun 采样；`--limit` 可用于冒烟测试。扩散评估使用独立的
`diffusion.inference_batch_size`，并通过 `diffusion.member_chunk_size` 分块执行成员采样。
两者默认均为 `1`；成员分块不改变固定 seed 下的成员噪声序列。

预测和评估会为每个 DataLoader batch 使用 `diffusion.seed + batch_index` 派生种子。
相同配置和数据顺序下，完整 seed 序列及输出可复现，同时避免不同目标时刻重复使用同一张
初始 Gaussian 噪声图。

## 集合推理

```bash
conda run -n uvdownscaler uvdownscaler predict \
  --config configs/default.yaml --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --stage diffusion --checkpoint outputs/checkpoints/diffusion.ckpt \
  --split test --device cuda --save-members \
  --output outputs/predictions/diffusion_test.nc
```

默认固定 `diffusion.seed`，每次预测的成员可复现。NetCDF 保留高分辨率源 `lat/lon`
顺序并写入 CF 风格变量：

- `u10`、`v10`：集合均值（确定性阶段即单值预测），单位 `m s-1`。
- `wind_speed`：由集合均值计算的风速。
- `u10_std`、`v10_std`：各风分量的集合标准差。
- `spread`：`sqrt(std(u10)^2 + std(v10)^2)`。
- `u10_member`、`v10_member`：仅在 `--save-members` 时输出，维度为
  `member,time,lat,lon`。

`diffusion.member_chunk_size` 只限制同时通过去噪网络的成员数，不改变输出成员数量或
初始噪声序列；同一 seed 和分块大小下结果可逐值复现，改变分块大小仅允许浮点级差异。

## 常用覆盖

YAML 值可用 `--set section.key=value` 覆盖，也支持双卡 DDP：

```bash
conda run -n uvdownscaler uvdownscaler train \
  --config configs/default.yaml --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --stage deterministic --set data.batch_size=4 --set training.devices=2
```

扩散训练和推理可分别覆盖，例如
`--set diffusion.train_batch_size=2 --set diffusion.inference_batch_size=1`。

主要默认值集中在 [configs/default.yaml](configs/default.yaml)，实现中由 dataclass 做
类型与取值范围校验；项目不使用 Hydra。

## 开发检查

```bash
conda run -n uvdownscaler python -m pytest
conda run -n uvdownscaler python -m ruff check .
conda run -n uvdownscaler python -m ruff format --check .
conda run -n uvdownscaler python -m mypy src
```

## 已知限制

- 在线 NetCDF 随机读取避免了大数据缓存，但每个 worker 会持有若干文件句柄；磁盘
  随机 I/O 是训练吞吐的主要风险。
- 当前统计量风场按全网格计算，不对海陆分别归一化；损失保持海陆头等权。
- 扩散 CRPS 和 spread-skill 基于有限集合成员估计，16 成员适合业务验证但不等于
  无限集合真值。
- 本项目只定义工程验收。正式精度仍需要在独立业务数据、阈值和推理配置上另行确认；
  本轮不包含完整多年训练或论文级精度结论。
