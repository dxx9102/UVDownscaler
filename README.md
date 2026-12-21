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
- 地形归一化前执行 `sign(h) * log1p(abs(h))`，仅陆地格点参与统计，海洋格点置零。
  输入风、目标风和地形统计量只从训练数据计算并写入 checkpoint；验证、测试和预测不会重新拟合统计量。

确定性 U-Net 与扩散 EDM 去噪网络共享带时间 FiLM 的 U-Net 骨干。`time_features`
先经过 `Linear(4,D) -> SiLU -> Linear(D,D)` 编码，默认 `D=8`，由
`model.time_embedding_dim` 配置且必须为正数。编码结果以 `x * (1 + scale) + shift`
调制 stem、每级下采样块、bottleneck 和每级上采样块；所有 FiLM 投影初始为零，因此
训练开始时为恒等变换。时间向量不作为空间条件通道，扩散网络的空间条件仍为 10 通道。

数据文件不进入仓库。将 NetCDF 文件放在项目根目录下的 `data/uv10/`，或将该目录链接到
现有数据目录。然后在项目根目录复制配置示例：

```bash
cp .env.example .env
```

提交包装脚本在 `UVDOWNSCALER_DATA_ROOT` 未设置或为空时加载项目根目录的 `.env`。已导出的
非空变量优先。`.env` 是 shell 代码，只加载可信的文件。使用示例里的相对路径时，从项目根目录
运行提交命令。提交包装脚本按调用时的工作目录解析该路径，训练作业脚本会先切换到项目根目录。

训练前先为当前训练年份和数据版本生成归一化统计缓存。低分辨率输入风场在原网格上
按训练样本的三个历史时刻统计，目标风场使用高分辨率训练目标统计：

```bash
uvdownscaler prepare-statistics \
  --config configs/default.yaml \
  --data-root "$UVDOWNSCALER_DATA_ROOT"
```

统计文件默认写入 `outputs/statistics/training_statistics.json`，包含数据文件大小、修改时间、
变量、年份和网格签名。训练发现缓存缺失或与当前数据不匹配时会直接报错；数据更新后使用
`--force` 重新生成。评估和预测从 checkpoint 内嵌的统计量读取，不依赖主机上的缓存文件。
归一化契约升级后，旧 schema 2 checkpoint 不再兼容，需要重新预计算统计并训练。

训练数据读取默认启用 `data.cache_low_res=true`。每个 DataLoader worker 首次需要低分辨率
风场时，会懒加载完整的 `u10/v10` 时间序列并保存在该 worker 进程内；单个 worker 若访问
全部低分辨率文件，解码后的缓存约 `0.38 GiB`，默认 4 个 worker 合计约 `1.5 GiB`。
高分辨率目标风场在训练和验证父进程预载；测试集评估在 `--limit` 裁剪后也会预载涉及的文件，
并输出一次缓存大小提示。缓存按文件粒度加载完整时间序列，因此 `--limit` 只减少涉及文件，
不会减少所选文件内部的读取次数。每个 worker 还会对 `elevation` 和 `land_sea_mask` 各做一次坐标
对齐，并在该 worker 内复用对齐结果；两个静态场合计约 `0.688 MiB/worker`。
如训练内存不足，可通过 `--set data.cache_low_res=false` 关闭低分辨率缓存并回退到逐时刻
NetCDF 读取；静态场仍按 worker 缓存一次。

训练阶段还会在 DataLoader 派生 worker 之前，于父进程预载 train 和 validation 所需的
`u_10m/v_10m` 高分辨率目标文件。该缓存默认由 `data.cache_high_res=true` 开启，当前四训练年
加一年验证数据预计占用约 `29.5 GiB`；Linux fork worker 通过 copy-on-write 共享数组，不会
各自复制一份。测试集评估同样遵循该开关并在评估进程中预载所涉及文件；测试集预测流程保持按需读取。
缓存关闭、未命中或其他流程仍走原 NetCDF 读取路径。如内存不足，可加
`--set data.cache_high_res=false` 禁用。

训练日志默认每 `50` 步写入标量指标，进度条默认每 `50` 步刷新。可通过以下覆盖示例独立
调整两者：

```bash
uvdownscaler train \
  --config configs/default.yaml --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --stage deterministic \
  --set training.log_every_n_steps=20 \
  --set training.progress_bar_refresh_rate=10
```

## Python 环境与集群作业

### 基线残差分析

无需 checkpoint 即可分析同一目标时刻的双线性插值 baseline 与高分辨率目标：

```bash
uvdownscaler analyze-baseline-residuals \
  --config configs/default.yaml --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --output-dir outputs/baseline-residuals --limit 100
```

该分析本身仍是 CPU 流式任务；但集群分区策略要求作业申请 GPU，因此包装脚本默认使用
`a800x_595` 分区并申请一张 GPU，供 CPU 分析作业满足调度要求；可通过
`UVDOWNSCALER_CPU_PARTITION` 覆盖分区。上面的直接命令
仅适合小规模调试，真实数据分析不要在登录节点执行。应使用包装脚本创建时间戳隔离的作业目录
并提交作业：

```bash
bash scripts/prepare_baseline_residual_analysis_yhbatch.sh --limit 1000
# 脚本自动提交作业；提交后查看运行目录中的 logs/yhbatch.log
```

提交命令包含 `yhbatch -p a800x_595 -G 1`，不设置 CPU `-c` 参数。包装脚本会输出运行目录、
日志路径、结果目录和提交状态；`yhbatch` 返回非零状态时包装脚本也以相同状态退出。

该入口逐样本流式读取 `UVDownscalerDataset` 的 `raw_baseline` 与 `raw_target`，按目标风速
`[0,3)、[3,5)、[5,8)、[8,12)、[12,∞)`、`YYYY-MM`、年份、全年以及 `all/land/sea`
统计。定义为 `Δu=GT_u-baseline_u`、`Δv=GT_v-baseline_v`、
`Δspeed=|GT|-|baseline|`，`vector_magnitude=sqrt(Δu²+Δv²)`，单位均为 m/s；计数比例的
分母是同一 period/region 的全部速度档有效格点。输出 `baseline_residuals.json`、完整列的
`baseline_residuals.csv`、未截断的 `baseline_residuals_histograms.json` 和带 P5/P50/P95、零线
及 m/s 坐标的 SVG。分位数采用 0.1 m/s 直方图的离散次序统计，rank=`floor(p*(n-1))`，箱中点
近似误差不超过 0.05 m/s；这不是 NumPy 默认线性插值。若模型输出归一化残差，则该残差
乘以对应 `target_wind` 标准差后才是物理 `Δu/Δv`；本分析直接使用 raw 物理值，
不混淆标量风速差。

确定性训练可由提交端包装脚本自动创建隔离的时间戳运行目录。脚本会把日志、checkpoint
和便携确定性 checkpoint 固定到该目录，并拒绝通过 `--set` 覆盖这些路径；训练使用的
统计缓存仍采用默认位置，不会复制或重新计算：

```bash
cp .env.example .env
# 编辑 .env，将路径改为实际数据目录
scripts/submit_deterministic_yhbatch.sh \
  --set data.batch_size=4 \
  --set deterministic.max_epochs=50
```

提交端只检查数据根目录并创建运行目录，不会在登录节点执行训练。提交前请先准备默认的
`outputs/statistics/training_statistics.json` 统计缓存；脚本会显示运行目录和 `yhbatch`
提交状态。不要传入 `training.log_dir`、`training.checkpoint_dir` 或
`training.deterministic_checkpoint` 的 `--set` 覆盖项。

扩散训练同样由提交包装器创建独立时间戳目录。必须用 `--checkpoint` 指定已训练的确定性
checkpoint；日志、Lightning 中间 checkpoint、扩散最终 checkpoint 都保存在本次运行目录：

```bash
scripts/submit_diffusion_yhbatch.sh \
  --checkpoint outputs/deterministic-20261202-120000/checkpoints/deterministic.ckpt \
  --set diffusion.max_epochs=50
```

包装器会检查确定性 checkpoint 存在，并将其传给 `training.deterministic_checkpoint`。可用
`--config`、`--resume` 和其他 `--set` 调整训练；从仓库外调用时，`--config` 与 `--resume`
的相对路径按调用时的当前目录解释。`training.log_dir`、`training.checkpoint_dir`、
`training.deterministic_checkpoint` 和 `training.diffusion_checkpoint` 均由包装器管理，不能
通过 `--set` 覆盖。包装器只提交作业，不会在登录节点训练。

项目固定使用 Python 3.11、PyTorch 2.3.1 CUDA 12.1 和 Lightning 2.3 系列。不要在
`base`、系统 Python 或 `venv` 中运行本项目。

当前集群使用 conda-pack 导出的环境。在每个交互 shell 或批处理脚本中先激活，并确认
解释器：

```bash
source /XYFS02/HDD_POOL/cmafj_klli/cmafj_klli_1/dx/envs/uvdownscaler/bin/activate
python -c "import sys; print(sys.executable)"
```

`environment.yml` 记录环境依赖；当前打包环境无需通过环境名使用 `conda run`。
需要安装项目开发依赖时，在激活环境后执行 `python -m pip install -e '.[dev]'`。

GPU 训练、评估、推理和 GPU 测试须通过 `yhbatch` 在 GPU 计算节点运行，默认由用户
手动提交。作业不继承提交时的工作目录，脚本须显式切换到项目目录并激活环境。例如，
将以下内容保存为 `job.sh`，并把数据路径和命令替换为实际任务：

```bash
#!/usr/bin/env bash
set -eo pipefail
cd /XYFS02/HDD_POOL/cmafj_klli/cmafj_klli_1/dx/UVDownscaler_main
source /XYFS02/HDD_POOL/cmafj_klli/cmafj_klli_1/dx/envs/uvdownscaler/bin/activate
set -u
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export UVDOWNSCALER_DATA_ROOT=/path/to/uv10
uvdownscaler train --config configs/default.yaml \
  --data-root "$UVDOWNSCALER_DATA_ROOT" --stage deterministic
```

先激活环境再启用 `set -u`，以免激活脚本引用未设置的变量时报错。除非任务另有资源
要求，按集群默认约定申请 `a800x_595` 分区的一张 GPU，并明确指定日志路径：

```bash
mkdir -p logs
yhbatch -p a800x_595 -G 1 -o "$PWD/logs/uvdownscaler-%j.log" job.sh
```

提交后检查指定日志；资源和日志路径可按任务调整。以下 GPU 命令应放入批处理脚本，
不要在登录节点直接执行。GPU/CUDA 可用性应在分配到 GPU 的作业内检查。

## 数据检查

训练前可通过独立批处理脚本完整检查数据并准备统计缓存。脚本只运行检查和统计命令，
不会自动提交训练；环境变量优先于项目根目录中可信的 `.env`。默认报告写入新的
`outputs/inspection/data-check-时间戳/inspect.json`，不会覆盖已有报告：

可用 `--report PATH` 指定报告位置；已有文件会被拒绝。数据更新或需要强制重算统计时，
使用 `--force`，该选项只传给 `prepare-statistics`。统计缓存始终遵循配置中的
`data.statistics_file`（默认 `outputs/statistics/training_statistics.json`）。报告中的
`missing` 计数需要人工复核；`inspect-data` 命令成功不代表数据无缺测或非有限值。确认
报告和统计准备结果后，再单独提交训练。

也可手动执行完整的数据结构、时间交集和缺测检查。该命令只读取 NetCDF，不生成训练缓存：

```bash
uvdownscaler inspect-data \
  --config configs/default.yaml \
  --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --output outputs/inspection.json
```

报告包含低/高分辨率网格、每个 split 的完整样本数、目标时间范围、源文件以及非有限
值计数。若只需快速检查时间索引，可加 `--skip-missing`。

完整检查和统计准备会产生数据读取开销，应在计算节点通过 `yhbatch` 运行，不要在登录节点
直接执行。脚本不自动提交，可显式提交：

```bash
mkdir -p logs
yhbatch -p a800x_595 -G 1 -o "$PWD/logs/data-check-%j.log" \
  scripts/prepare_training_data_yhbatch.sh
```

强制重算时，在脚本路径后追加 `--force`。也可追加 `--report PATH` 指定报告位置。

## 阶段一：确定性训练

默认使用一张 V100、混合精度 FP16 和 TensorBoard。`training.devices: 2` 会自动启用
双卡 DDP。显式请求 GPU 但 CUDA 不可用时程序直接报错，不会静默退化到 CPU。

```bash
uvdownscaler train \
  --config configs/default.yaml \
  --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --stage deterministic
```

确定性阶段的基础损失 `B_k` 保持为区域 `k` 内 masked SmoothL1 与
`gradient_loss_weight *` masked 水平梯度 L1 之和。可选物理损失在物理 `m s-1`
空间计算：先将按海陆掩码选择的确定性残差加回 baseline，再用训练统计量反归一化。
可将 `model.deterministic_head_mode` 设为 `scale_residual`，此时每个海陆头输出
2 个残差通道和 1 个逐格点尺度增量，最终归一化预测为 `y_hat=(1+a)*x+r`；尺度头
零初始化，因此训练初始点与旧残差模型等价。`deterministic.residual_orthogonality_weight`
和 `deterministic.scale_identity_weight` 分别约束尺度修正与残差的投影、以及尺度偏离恒等变换，
默认值为 `0.01` 和 `0.001`。扩散阶段条件中的确定性残差仍是组合后的总修正量。
真值使用未归一化的 `raw_target`。

也可将 head mode 设为 `sea_scale_residual`。该模式输出 5 个通道：陆地残差 `uv`、
海洋残差 `uv` 和海洋尺度增量；陆地保持 `x+r`，海洋使用
`(1+a)*x+r`。只有海洋尺度头零初始化，两个尺度正则也只作用于海洋，且总损失中的
海洋项仍按原有 `0.5` 系数计入。陆地尺度日志固定为恒等尺度 `1`、标准差 `0`；
扩散条件仍使用组合后的两通道确定性修正量。

例如：

```bash
./scripts/submit_deterministic_yhbatch.sh \
  --set model.deterministic_head_mode=sea_scale_residual \
  --set deterministic.max_epochs=100
```

该模式没有陆地格点时，陆地尺度均值和标准差遵守现有空区域有限值约定记为
`0` 和 `0`；存在陆地格点时则恒为 `1` 和 `0`。

GPU smoke 使用现有提交包装脚本；完整 epoch 仍会扫描训练数据，并不是轻量任务：

```bash
./scripts/submit_deterministic_yhbatch.sh \
  --set model.deterministic_head_mode=scale_residual \
  --set deterministic.max_epochs=1 \
  --set data.batch_size=2
```

确认 smoke 通过后，正式训练仍使用完整数据和足够 epoch，例如：

```bash
./scripts/submit_deterministic_yhbatch.sh \
  --set model.deterministic_head_mode=scale_residual \
  --set deterministic.vector_loss_weight=0.1 \
  --set deterministic.direction_loss_weight=0.05 \
  --set deterministic.speed_loss_weight=0.1 \
  --set deterministic.max_epochs=100
```

新 deterministic 模型训练完成后，必须为它准备残差统计并训练新的 diffusion；不能把旧
diffusion checkpoint 与新的 deterministic 模型组合使用。无 GPU smoke 资源时，可运行
`python -m pytest tests/test_models.py -k scale_residual` 做 CPU 合成张量检查，但它不替代
GPU 训练验证。

- `deterministic.vector_loss_weight`：物理空间向量平方误差项 `V_k` 的权重，默认
  `0.1`。记区域内有效格点数为 `N_k`，且
  `d_k=sum_valid((u_pred-u_true)^2+(v_pred-v_true)^2)`，训练统计给出的特征风速尺度为
  `scale_mps=sqrt(u_std^2+v_std^2)`，则 `V_k=d_k/(N_k*scale_mps^2)`。单格点同时包含
  `u/v` 两个分量，但 `N_k` 只计一次格点数；该损失无因次，并直接对齐物理
  `vector_rmse` 的平方误差定义。
- `deterministic.speed_loss_weight`：风速损失 `S_k` 的权重。`S_k` 是预测与真值风速
  向量范数之间的 masked PyTorch SmoothL1 损失，默认 `beta=1`。
- `deterministic.direction_loss_weight`：方向损失 `D_k` 的权重。方向使用
  `theta=atan2(v,u)`，最短圆周差为 `atan2(sin(delta_theta), cos(delta_theta))`；
  `D_k=sum(w_target*(1-cos(delta_theta)))/sum(w_target)`，其中
  `w_target=mask*target_speed`。
- `deterministic.direction_min_speed_mps`：方向损失独立使用的真值风速门槛，默认
  `0.5 m s-1`，与 `evaluation.wind_direction_min_speed` 分开配置。仅按真值风速筛选，
  不按预测风速筛选；没有有效格点时方向损失为可反传的 0。

- `deterministic.sea_high_wind_speed_loss_weight`：海面高风速径向速度损失权重，默认
  `0.05`。对海面且真值风速位于 `sea_high_wind_start_mps` 到
  `sea_high_wind_full_weight_mps` 之间的格点使用平滑权重
  `w=t^2(3-2t)`，其中 `t` 为线性归一化风速；损失为
  `sum(w*(speed_pred-speed_target)^2)/(sum(w)*scale_mps^2)`，只加入 sea 分支。
- `deterministic.sea_high_wind_start_mps` 和
  `deterministic.sea_high_wind_full_weight_mps`：平滑权重起点和满权重阈值，默认
  `8.0` 和 `12.0 m s-1`，后者必须严格大于前者。

训练和验证日志分别记录 `train_sea_high_wind_speed_loss` 与
`val_sea_high_wind_speed_loss`。验证阶段还记录海面且真值风速不低于满权重阈值的
`val_sea_high_wind_vector_rmse`、`val_sea_high_wind_speed_rmse` 和
`val_sea_high_wind_cell_count`；这些指标不参与 checkpoint 选择。
每个区域使用
`L_land=B_land+vector_loss_weight*V_land+direction_loss_weight*D_land+speed_loss_weight*S_land`，
`L_sea=B_sea+vector_loss_weight*V_sea+direction_loss_weight*D_sea+speed_loss_weight*S_sea`
`+sea_high_wind_speed_loss_weight*H_sea`，总损失仍为 `0.5*(L_land+L_sea)`。
因此日志中的 sea 高风速加权项进入总损失时乘以 `0.5`。向量项在 `land` 和 `sea` 区域分别用各自的格点数计算，
不会把区域大小隐含成不同样本权重。验证使用相同的已配置损失项，但不加入水平梯度项。

`vector_loss_weight` 必须有限且非负；方向、速度权重保持原有兼容语义。默认方向、速度
权重均为 `0.0`，向量权重为 `0.1`。可通过现有 CLI 参数 `--config`、`--data-root`、
`--stage` 和 `--set` 控制训练：

```bash
uvdownscaler train \
  --config configs/default.yaml --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --stage deterministic \
  --set deterministic.vector_loss_weight=0.1 \
  --set deterministic.direction_loss_weight=0.05 \
  --set deterministic.speed_loss_weight=0.1
```

上述方向、速度权重只是进行对照实验的起点，不是已验证的最优值；本项目不据此声称
精度提升。TensorBoard/Lightning 记录 `train_base_loss`、`train_vector_loss`、
`train_direction_loss`、`train_speed_loss` 及对应的 `val_*` 分项。验证 epoch 结束还会
汇总 `val_vector_rmse`、`val_land_vector_rmse`、`val_sea_vector_rmse`，单位为 `m s-1`；
它们先累计平方误差和与有效格点数，再在 DDP 中 `all_reduce` 后开方，不是 batch RMSE
的算术平均。`val_normalized_rmse` 保留为归一化空间诊断日志。

训练器使用 AdamW、余弦学习率、早停和 top-1/last checkpoint。结束时生成
`outputs/checkpoints/deterministic.ckpt` 便携 bundle，包含权重、完整配置、训练统计、
通道顺序、网格、时间特征版本与顺序以及时间约定。便携 bundle 使用 schema 2；schema 1
旧 checkpoint 不包含时间 FiLM 契约，会明确报不兼容并需要重新训练。确定性阶段的
EarlyStopping 和最佳 checkpoint 都监控物理 `val_vector_rmse`（`mode=min`），文件名格式为
`deterministic-best-{epoch:03d}-{val_vector_rmse:.5f}.ckpt`；扩散阶段继续监控
`val_loss`。最终便携 bundle 从同一最佳 checkpoint 恢复权重，因此最佳 checkpoint、
早停和最终选模使用同一物理指标。Lightning epoch checkpoint 可用于断点恢复：

```bash
uvdownscaler train \
  --config configs/default.yaml --stage deterministic \
  --resume outputs/checkpoints/deterministic/deterministic-best-epoch=003-val_vector_rmse=1.23456.ckpt
```

## 阶段二：扩散训练

扩散训练读取 `training.deterministic_checkpoint`，冻结阶段一模型。残差统计由
`uvdownscaler prepare-residual-statistics` 计算并缓存；训练时优先复用与当前确定性
checkpoint 和训练数据身份匹配的缓存，缓存不存在时自动计算，不会每次启动都重新遍历训练集。
统计包括 `truth - deterministic_prediction` 的均值与 EDM `sigma_data`。缓存目录由
`diffusion.residual_statistics_dir` 控制，默认是 `outputs/statistics/diffusion/residual`。

可在计算节点训练前单独准备残差统计。下面的 CLI 可在项目 Conda 环境中运行；`--config`、
`--data-root` 和 `--set` 可覆盖配置。需要通过集群提交计算时，用户可手动提交包装脚本：

```bash
uvdownscaler prepare-residual-statistics \
  --config configs/default.yaml \
  --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --checkpoint outputs/deterministic-20261202-120000/checkpoints/deterministic.ckpt

scripts/submit_residual_statistics_yhbatch.sh \
  --checkpoint outputs/deterministic-20261202-120000/checkpoints/deterministic.ckpt \
  --force
```

缓存写入 `diffusion.residual_statistics_dir`，默认目录为
`outputs/statistics/diffusion/residual`，文件名为
`residual_statistics-<canonical-identity-sha256>.json`。身份包含确定性 checkpoint SHA256、
训练时刻全集、数据根目录、训练文件元数据及算法版本，不同身份的缓存可以并存。新缓存的
JSON 使用相对路径 `data/uv10`，匹配时仍校验实际数据目录。数据目录迁移后会生成新的缓存。
缓存损坏时会报错。需要重算当前身份时，在上一节的准备命令中保留 `--checkpoint` 并追加
`--force`。扩散训练缺少缓存时会自动计算，断点恢复会校验缓存身份及统计值。

残差统计准备阶段冻结确定性模型，遍历训练目标计算 `truth - deterministic_prediction`；之后
训练预条件去噪网络。条件为三时刻风场、静态场及确定性组合残差，共 10 个空间通道；目标
时间的 4 维周期特征作为独立输入进入 FiLM，不追加到空间条件张量。

扩散去噪器默认使用 `diffusion.head_mode=shared`，海陆共用一对残差通道。设置为
`land_sea` 时，末层分别输出陆地和海洋的 `(Δu, Δv)`，根据海陆掩码逐格选择，再执行
EDM 的跳连和输出缩放。两种模式使用同一套残差统计和采样设置。推理从扩散 bundle
读取模式，旧 bundle 按 `shared` 加载。使用 `--resume` 时，训练配置须与 Lightning
checkpoint 的模式一致。

扩散阶段使用独立的 `diffusion.train_batch_size`，默认值为 `1`，避免与确定性阶段的
`data.batch_size` 耦合。默认值已在单张 V100 16GB、281x321 真实数据和默认网络规模下
完成前向、反向验证。

```bash
uvdownscaler train \
  --config configs/default.yaml \
  --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --stage diffusion
```

输出为 `outputs/checkpoints/diffusion.ckpt`。该 bundle 同时嵌入冻结的确定性权重、残差
统计量、EDM 参数和数据约定，因此验证与推理不依赖主机上的原确定性文件路径。

## 验证与指标

确定性模型测试集评估可通过提交包装脚本运行。包装脚本要求显式提供便携 checkpoint，
按时间戳创建独立目录，将 yhbatch 日志和 metrics JSON 放在该目录，并固定评估为
`deterministic/test/cuda`。环境变量优先于项目根目录 `.env`：

```bash
scripts/submit_deterministic_evaluation_yhbatch.sh \
  --checkpoint outputs/deterministic-20261202-120000/checkpoints/deterministic.ckpt \
  --set evaluation.wind_direction_min_speed=1.0
```

`--config`、`--limit` 和任意合法的 `--set section.key=value` 会透传到评估 CLI。
需要快速冒烟时可追加 `--limit 2`；完整测试集评估不要设置 `--limit`。
`data.root` 不允许通过 `--data-root` 或 `--set` 覆盖，数据根目录只从显式
`UVDOWNSCALER_DATA_ROOT` 或可信 `.env` 读取。
其他选项不会透传（包括 argparse 风格缩写）；
`--checkpoint`、`--output`、`--stage`、`--split` 和 `--device` 由脚本管理或固定。
脚本只准备并提交 GPU 作业，不会在登录节点执行评估。提交命令格式为：

```bash
yhbatch -p a800x_595 -G 1 -o outputs/deterministic-evaluation-<timestamp>/logs/yhbatch.log \
  scripts/evaluate_deterministic_yhbatch.sh --checkpoint <checkpoint> --output <metrics.json>
```

扩散模型验证使用同样的时间戳包装器，可选择 `val` 或 `test`，并将 JSON、yhbatch 日志和
`timing.txt` 保存在同一个运行目录。`--limit` 必须为正整数；`diffusion.member_chunk_size`
等合法配置可通过 `--set` 覆盖。扩散 checkpoint 是自包含 bundle，不需要额外的确定性 checkpoint：

```bash
scripts/submit_diffusion_evaluation_yhbatch.sh \
  --checkpoint outputs/diffusion-20261202-120000/checkpoints/diffusion.ckpt \
  --split val --limit 2 --set diffusion.member_chunk_size=4
```

完整评估省略 `--limit`。作业脚本用 `/usr/bin/time` 写入
`metrics/timing.txt`（elapsed、user、system 秒数及最大 RSS），包装器只准备并提交 GPU 作业。

```bash
uvdownscaler evaluate \
  --config configs/default.yaml --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --stage deterministic --checkpoint outputs/checkpoints/deterministic.ckpt \
  --split val --device cuda --output outputs/metrics/deterministic_val.json

uvdownscaler evaluate \
  --config configs/default.yaml --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --stage diffusion --checkpoint outputs/checkpoints/diffusion.ckpt \
  --split test --device cuda --output outputs/metrics/diffusion_test.json
```

两种阶段均报告 `all/land/sea` 的 `vector_rmse`、MAE、`u_bias`、`v_bias`、风速 RMSE、
`wind_direction_mae_deg` 和 `wind_direction_rmse_deg`。`vector_rmse` 为
`sqrt(sum(du^2 + dv^2) / 有效空间格点数)`；MAE 按有效 u/v 分量平均，u/v bias 分别
按有效空间格点平均。风速 RMSE 按有效空间格点平均。风向误差先由
`atan2(v, u)` 计算预测与真值方向，再按
`[-180°, 180°]` 圆周差取绝对值的平均，因此 0°/360° 环绕不会产生虚假大误差。仅当
区域有效且真值风速不低于 `evaluation.wind_direction_min_speed`（默认 `0.5 m s-1`）时
才纳入风向统计，不按预测风速筛选；风向 MAE 和 RMSE 均使用这套筛选。没有符合条件的
风向样本时对应指标为 JSON `null`。扩散阶段额外报告 `fair_crps`（有限集合 fair
estimator，按有效 u/v 分量平均）、平均 `spread`、spread-skill ratio 和
spread-skill correlation。`spread` 为 `sqrt(var(u) + var(v))`，与预测文件中的向量
spread 定义一致。平均 skill 为零时 spread-skill ratio 为 `null`；样本少于两个或任一
序列方差为零时 correlation 为 `null`。评估默认使用配置中
的 16 成员和 18 步 Heun 采样；`--limit` 可用于冒烟测试。扩散评估使用独立的
`diffusion.inference_batch_size`，并通过 `diffusion.member_chunk_size` 分块执行成员采样。
两者默认均为 `1`；成员分块不改变固定 seed 下的成员噪声序列。

评估 JSON 还包含 `baseline_metrics`，其结构与 `metrics` 相同，表示目标时刻的原始物理
单位双线性插值 baseline；源网格范围外的目标点使用最近边界值延拓后再插值（按
all/land/sea 区域直接累积误差）。`metrics` 始终只表示
模型输出；扩散阶段的集合指标不会出现在 baseline 中。`monthly` 按目标样本时间的
`YYYY-MM` 键组织，每项包含 `samples`、`metrics` 和 `baseline_metrics`，并使用与整体
评估相同的区域及风向阈值约定。一个 DataLoader batch 跨月时会按样本切分月度统计，
不会改变模型推理 batch 或 diffusion seed 序列；`--limit` 后的样本仍按实际目标月份归档。

顶层和每个 `monthly` 条目还包含 `speed_bins`，使用该时间/格点的真值目标风速
`sqrt(raw_target_u^2 + raw_target_v^2)` 分档，并在每个 `all/land/sea` 区域内与有效性
掩码相交。固定档位为 `[0, 3)`、`[3, 5)`、`[5, 8)`、`[8, 12)` 和 `[12, +inf)`
m/s；exact 边界值进入右侧档位，末档的 `upper_mps` 为 JSON `null`。每档的
`cell_counts` 是有效格点×时间计数，`cell_fractions` 是该计数相对同区域总有效格点的
比例。`vector_squared_error_shares` 和 `baseline_vector_squared_error_shares` 分别表示
模型和 baseline 在该档的向量平方误差相对同区域各自总向量平方误差的占比；空分母为
`0.0`。模型和 baseline 使用完全相同的真值风速及区域掩码。每档 `metrics` 与
`baseline_metrics` 提供确定性的 `all/land/sea` 指标；扩散阶段也只使用集合均值计算这些
分档指标，不在每档重复输出 `fair_crps`、`spread` 或 spread-skill 指标。
顶层 `checkpoint` 字段记录本次实际加载的 checkpoint 路径，相对于运行命令时的工作目录。
仓库的作业脚本会从项目根目录运行命令。迁移时可以保留 `outputs/` 和 `reports/` 的目录结构，
从新机器的项目根目录读取这些 JSON。诊断报告使用 `data/uv10` 表示数据根目录，可将配套
NetCDF 数据放在该目录，或将该目录链接到 `UVDOWNSCALER_DATA_ROOT` 指向的位置。

预测和评估会为每个 DataLoader batch 使用 `diffusion.seed + batch_index` 派生种子。
相同配置和数据顺序下，完整 seed 序列及输出可复现，同时避免不同目标时刻重复使用同一张
初始 Gaussian 噪声图。

### 指定时间窗口评估与可视化

`evaluate-period` 可对任意完整目标窗口 `[start, end)` 同时评估双线性插值 baseline、
确定性 D1 和使用海陆双头的扩散模型。窗口允许跨年并跨验证/测试年份，统计只包含
`start <= target_time < end` 的完整目标样本；命令会拒绝非 `land_sea` 扩散 checkpoint，
并核对扩散 bundle 内嵌的 D1 路径及 `deterministic_model_state_dict` 是否与显式提供的
D1 checkpoint 完全一致：

```bash
scripts/submit_period_evaluation_yhbatch.sh \
  --deterministic-checkpoint outputs/deterministic-20261203-144959/checkpoints/deterministic.ckpt \
  --diffusion-checkpoint outputs/diffusion-20261210-152941/checkpoints/diffusion.ckpt \
  --start 2023-11-01 --end 2024-03-01
```

该示例覆盖 2023-11、2023-12、2024-01 和 2024-02。包装器默认只准备并提交
`yhbatch -p a800x_595 -G 1` GPU 作业，创建唯一目录
`reports/period-evaluation-<YYYYMMDD-HHMMSS>/` 并将 yhbatch 日志写入其 `logs/`；
`--config`、`--limit` 和合法 `--set section.key=value` 会透传，`--output-dir`、
`--device`、`--stage`、`--split` 和 `data.root` 由脚本固定或管理。快速检查可加
`--limit 2`，完整窗口评估不要设置 `--limit`。

运行目录包含：

- `metrics/deterministic.json`、`metrics/diffusion.json`：窗口整体与按月的
  `all/land/sea` 风速 RMSE、风向 MAE/RMSE、矢量和分量误差，以及 `baseline_metrics`；
  扩散 JSON 还包含 `fair_crps`、`spread`、`spread_skill` 和 `ensemble_members`。
- `figures/regional_wind_metrics_comparison.png|pdf`：全区域、陆地、海洋的
  风速 RMSE、风向 MAE、风向 RMSE 三模型柱状图。
- `figures/monthly_wind_speed_comparison.png|pdf`、
  `figures/monthly_wind_direction_comparison.png|pdf`：按月的分区域风速与风向折线图。
- `figures/cases/<label>.png|pdf`：依据 D1 在窗口内逐样本矢量 RMSE 选出的代表样例，
  取 `typical`、`sea_high_wind`、`best_improvement` 和 `model_degradation` 对应的非空项。
  每张图仅包含目标、双线性插值 baseline、确定性 D1、扩散集合均值四个共享标尺面板。
- `case_summary.json`、`summary.md`、`metadata.json`：样例选择记录、中文指标汇总和
  输入 checkpoint、采样设置、窗口样本数及校验状态。

直接调用 CLI 时等价于 `uvdownscaler evaluate-period --config configs/default.yaml
--data-root "$UVDOWNSCALER_DATA_ROOT" --deterministic-checkpoint <D1> --diffusion-checkpoint
<diffusion> --start 2023-11-01 --end 2024-03-01 --output-dir reports/<run> --device cuda`。

### 基于 GDEX 真值的 D1 与海陆双头扩散模型评估

`evaluate-gdex` 使用显式 GDEX 文件作为真值，比较 D1 与海陆双头扩散集合均值。请在已设置
`UVDOWNSCALER_DATA_ROOT`（或项目根目录存在可信 `.env`）后手动运行包装器；包装器会创建
时间戳隔离的 `reports/gdex-evaluation-<YYYYMMDD-HHMMSS>/` 目录并调用 `yhbatch` 提交单卡
作业：

```bash
scripts/submit_gdex_evaluation_yhbatch.sh \
  --deterministic-checkpoint outputs/deterministic-20261203-144959/checkpoints/deterministic.ckpt \
  --diffusion-checkpoint outputs/diffusion-20261210-152941/checkpoints/diffusion.ckpt \
  --gdex-file data/uv10/gdex_ifs_10m_uv_20231101_20240229.nc \
  --mask-file data/uv10/fj_HR_new.nc \
  --start 2023-11-01 --end 2024-03-01
```

示例窗口覆盖 2023-11、2023-12、2024-01 和 2024-02。GDEX 为 6 小时时间分辨率，评估只在
`[start, end)` 内选取 GDEX 与模型目标时刻完全相同的 UTC 时间，不进行时间插值。GDEX 的
物理 `u10`、`v10` 分量按经纬度双线性空间插值到模型输出网格。当前 GDEX 源覆盖范围为纬度
`[20.9841823578, 28.9982419253]`、经度 `[115.03125, 124.03125]`；模型网格范围为纬度
`[21.5, 28.5]`、经度 `[115.5, 123.5]`，全部目标像元均位于 GDEX 源范围内。正式 CLI 使用
`reject` 边界策略，所有目标像元均采用严格内部双线性插值。任何目标坐标超出 GDEX 源范围时，
都会在模型推理前明确失败；不进行空间外推，也不使用最近边界值延拓。所需四个源角点任一缺测
或非有限的目标像元仍记为无效，边界统计会写入 metadata 和 summary。

`--mask-file` 同时用于模型静态输入和评分分区，且必须能与 checkpoint 输出经纬度按坐标
逐点对齐。该文件按 `1=陆地`、`0=海洋` 提供海陆掩码；`fj_HR_new.nc` 原始纬度顺序与
checkpoint 输出纬度顺序不同，评估流程先按坐标重排再供模型输入和评分共同使用。两个模型
都在相同时间、像元和有效掩码上配对统计 `all/land/sea` 及逐月的风速 RMSE、风向 RMSE、
矢量 RMSE 和 `diffusion - D1` 差值；风向 RMSE 使用最短圆周角差，并沿用真值风速下限
`evaluation.wind_direction_min_speed`。扩散指标使用固定 checkpoint 采样设置和确定性随机
种子的集合均值。

典型、最好、最差和高风案例只使用 GDEX 真值与 D1 样本指标选取，扩散结果不参与排序。
运行目录包含：

- `metrics/deterministic.json`、`metrics/diffusion.json`、`metrics/paired_comparison.json`：
  两个模型的总体与月度区域指标及配对差值和共同分母。
- `metrics/alignment.json`：时间交集计数、空间插值规则、掩码与 checkpoint 网格校验信息。
- `figures/regional_wind_metrics_comparison.png|pdf`：all、land、sea 风速与风向 RMSE 柱状图。
- `figures/monthly_wind_speed_comparison.png|pdf`、
  `figures/monthly_wind_direction_comparison.png|pdf`：逐月分区域折线图。
- `figures/cases/<label>.png|pdf`：GDEX 真值、D1 与扩散集合均值的风场和二者误差案例图。
- `case_summary.json`、`summary.md`、`metadata.json`：案例选择、中文汇总和输入来源记录。

`--config`、`--limit` 和合法 `--set section.key=value` 会透传；`--output-dir`、`--device`、
`--stage`、`--split` 和 `data.root` 由脚本管理。直接调用时的等价命令为
`uvdownscaler evaluate-gdex --config configs/default.yaml --data-root
"$UVDOWNSCALER_DATA_ROOT" --deterministic-checkpoint <D1> --diffusion-checkpoint <diffusion>
--gdex-file <GDEX.nc> --mask-file <fj_HR_new.nc> --start 2023-11-01 --end 2024-03-01
--output-dir reports/<run> --device cuda`。现有 checkpoint 未嵌入静态掩码内容哈希，metadata
会记录本次掩码网格和对齐结果指纹，但不能据此证明训练阶段使用的掩码来源。

### 扩散海陆双头对照实验

在仓库根目录运行下面的命令，用本轮的 D1 checkpoint 训练海陆双头。冒烟训练可把
`diffusion.max_epochs` 设为 `1`，验证导出后再按下面的配置重新训练。

```bash
scripts/submit_diffusion_yhbatch.sh \
  --checkpoint outputs/deterministic-20261203-144959/checkpoints/deterministic.ckpt \
  --set diffusion.head_mode=land_sea \
  --set diffusion.train_batch_size=32 \
  --set diffusion.learning_rate=0.0001 \
  --set diffusion.max_epochs=100 \
  --set diffusion.early_stopping_patience=12 \
  --set training.seed=20261130
```

把 `双头运行目录` 替换为提交脚本返回的目录。可先给双头评估加 `--limit 2` 检查
bundle 和采样，然后按以下命令对两组运行完整的 2023 验证集评估。

```bash
for checkpoint in \
  outputs/diffusion-20261209-112417/checkpoints/diffusion.ckpt \
  '双头运行目录/checkpoints/diffusion.ckpt'
do
  scripts/submit_diffusion_evaluation_yhbatch.sh \
    --checkpoint "$checkpoint" --split val \
    --set diffusion.ensemble_members=16 --set diffusion.sampler_steps=18 \
    --set diffusion.seed=20261130 --set diffusion.inference_batch_size=1 \
    --set diffusion.member_chunk_size=1
done
```

从两份 `metrics/diffusion_val.json` 比较 `speed_bins.speed_ge_12.metrics.sea.wind_speed_rmse`。
试验门槛是相对共享头下降至少 1%，且全域和陆地的 `vector_rmse`、海上和全域的
`fair_crps` 各自升幅至多 0.5%。同时检查海上 8–12 和 ≥12 m/s 的风矢量 RMSE、
逐月结果与 `spread_skill`。首组通过后，用 `training.seed=20261131` 从头各训一个
`shared` 和 `land_sea`，沿用同一评估配置和门槛。两组验证均通过后，再用
`--split test` 在 2024 测试集复核。

## 集合推理

```bash
uvdownscaler predict \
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

## 确定性结果可视化

可复用已经生成的 `deterministic_test.json` 汇总，并在 GPU 上重新流式推理确定性 checkpoint，
输出区域/真值风速分箱/月度的模型与 raw baseline 对比、逐格 vector RMSE、扩散目标残差
`raw_target - deterministic_prediction` 的 `u/v/矢量模长`统计，以及典型、海面大风、明显改善
和模型退化案例图。案例按固定排序选择且时次去重；无退化案例时 metadata 中该项为 `null`。
汇总图直接使用 JSON 中记录的全量范围；metadata 同时记录汇总样本数、GPU 推理范围与
`summary_matches_grid_sample_scope`，来源 JSON 不含明确起止时间时标记为 `unknown`；使用
`--limit` 时不会把限量网格统计误认为全量结果。metadata 保存来源 JSON 与本次 pooled 指标的
区域、风速分箱和月度差值，但只有同范围被样本数和时间边界共同证实时才声明同范围可比。
矢量风场图使用连续风速填色和箭头；三个案例共享风速色标，案例误差图共享色标；经纬度
坐标按源数据的原始方向绘制。

PNG/PDF 图保存在运行目录的 `figures/`，`grid_statistics.npz` 保存逐格数组和有效样本数，
`evaluation_summary.json` 保存来源汇总，`metadata.json` 记录 checkpoint、指标 JSON 来源、样本
范围、误差/残差公式、残差统计和案例选择结果。残差图/统计使用物理单位下未中心化的
`raw_target - deterministic_prediction`；扩散训练会再减去训练集残差均值。默认包装器只准备并提交作业，不代替用户提交：

```bash
scripts/submit_deterministic_visualization_yhbatch.sh \
  --checkpoint outputs/deterministic-YYYYMMDD-HHMMSS/checkpoints/deterministic.ckpt \
  --metrics-json outputs/deterministic-evaluation-YYYYMMDD-HHMMSS/metrics/deterministic_test.json
```

输出目录位于 `reports/deterministic-visualization-<timestamp>/`。如需冒烟检查可转发
`--limit N`；该选项只限制 GPU 样本推理，不会改变来源 JSON 的汇总范围。绘图依赖
`matplotlib>=3.8,<4.0`，已加入 `pyproject.toml` 和 `environment.yml`。

## 扩散结果可视化

扩散可视化复用已经生成的两份测试集评估 JSON：扩散集合均值指标通过
`--metrics-json` 提供，确定性 base 指标通过 `--base-metrics-json` 提供，两者均必填。
总体区域、误差分量、真值风速分箱、月度指标、误差占比和 ensemble diagnostics 图完全
读取 JSON，不重新计算全量扩散测试集。脚本会校验两份 JSON 的 stage、split、样本数、
baseline 指标容差、checkpoint 来源以及 checkpoint 内嵌的确定性模型和采样设置。

固定案例只从 `--case-report` 指向的确定性可视化报告读取，即
`<case-report>/metadata.json` 中 `case_selection.selected` 的非空案例。报告必须声明
`inference_split=test`；每个案例的原始 index 和 ISO timestamp 必须唯一，并与当前 test
split 对应。可视化不提供 `--limit`，不会遍历或采样未选案例。每个固定案例只执行一次
`diffusion_ensemble`，并使用
`seed=checkpoint.diffusion.seed+(original_index//inference_batch_size)` 复现评估 seed；
嵌入确定性预测只计算一次并复用给扩散采样。

输出目录包含 aggregate PNG/PDF（overall、MAE/u-v bias/方向误差分量、speed bins、
monthly、error shares、ensemble diagnostics）、每个案例的 compact PNG/PDF、
`case_summary.json`、`metadata.json`，以及两份输入 metrics JSON 的副本。
`metadata.json` 记录相对输入路径、checkpoint 采样设置、案例清单、校验状态和全部输出文件。
手动运行下面的 submit wrapper 时，它会创建
`reports/diffusion-visualization-<timestamp>/` 和 `logs/`，再调用 `yhbatch` 提交 GPU 作业：

```bash
scripts/submit_diffusion_visualization_yhbatch.sh \
  --checkpoint outputs/diffusion-YYYYMMDD-HHMMSS/checkpoints/diffusion.ckpt \
  --metrics-json outputs/diffusion-evaluation-YYYYMMDD-HHMMSS/metrics/diffusion_test.json \
  --base-metrics-json outputs/deterministic-evaluation-YYYYMMDD-HHMMSS/metrics/deterministic_test.json \
  --case-report reports/deterministic-visualization-YYYYMMDD-HHMMSS
```

## 四模型样例对比可视化

`uvdownscaler visualize-comparison` 使用与扩散可视化相同的扩散 checkpoint 和确定性
可视化报告，不需要两份指标 JSON。案例只读取 `--case-report` 中
`case_selection.selected` 的非空项；确定性模型 checkpoint 取自该报告，并与扩散
checkpoint 内嵌的确定性模型核对。每个案例生成一张 PNG/PDF，按目标、双线性基线、
确定性模型、扩散集合均值的顺序排成 2x2 面板，四幅风场共享风速色标、箭头尺度、
经纬度范围和有限值掩膜。扩散结果使用 checkpoint 采样设置下的集合均值，种子沿用
`checkpoint.diffusion.seed + original_index // inference_batch_size`；每个固定案例
只执行一次确定性前向，并将结果复用给扩散采样。

输出目录包含 `figures/<label>.png|pdf` 和 `metadata.json`，后者记录相对输入路径、
模型来源、案例映射、种子、采样设置和输出文件。该命令不生成汇总图，也不改变现有
`visualize-diffusion` 输出。提交包装器会创建
`reports/comparison-visualization-<timestamp>/` 和 `logs/`，再通过 `yhbatch` 提交：

```bash
scripts/submit_comparison_visualization_yhbatch.sh \
  --checkpoint outputs/diffusion-YYYYMMDD-HHMMSS/checkpoints/diffusion.ckpt \
  --case-report reports/deterministic-visualization-YYYYMMDD-HHMMSS
```

## 常用覆盖

YAML 值可用 `--set section.key=value` 覆盖，也支持双卡 DDP：

```bash
uvdownscaler train \
  --config configs/default.yaml --data-root "$UVDOWNSCALER_DATA_ROOT" \
  --stage deterministic --set data.batch_size=4 --set training.devices=2
```

扩散训练和推理可分别覆盖，例如
`--set diffusion.train_batch_size=2 --set diffusion.inference_batch_size=1`。

主要默认值集中在 [configs/default.yaml](configs/default.yaml)，实现中由 dataclass 做
类型与取值范围校验；项目不使用 Hydra。

## 开发检查

```bash
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m mypy src
```

## 已知限制

- 低分辨率输入默认按 worker 全量缓存以避免重复随机读取；关闭 `data.cache_low_res` 后
  在线 NetCDF 逐时刻读取会增加磁盘随机 I/O。
- 高分辨率训练和验证目标默认在训练父进程预载并由 fork worker 共享；关闭
  `data.cache_high_res` 会保留原 NetCDF 随机读取路径，但可能重新受 HR I/O 限制。
- 当前风场输入和目标分别使用各自的训练统计量；地形统计仅使用陆地格点，损失仍保持海陆头等权。
- 扩散 CRPS 和 spread-skill 基于有限集合成员估计，16 成员适合业务验证但不等于
  无限集合真值。
- 本项目只定义工程验收。正式精度仍需要在独立业务数据、阈值和推理配置上另行确认；
  本轮不包含完整多年训练或论文级精度结论。
