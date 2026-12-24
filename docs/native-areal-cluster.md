# 把机器人训练接入 AReaL 原生集群

审计基线为 [RoboAReaL 88e2452](https://github.com/shutongliu-dev/RoboAReaL/tree/88e245228e32df811cd33f13721096f3258a9a9a) 和 [AReaL v2.1.1](https://github.com/areal-project/AReaL/tree/2058d12c61d809f944501c1d437746d90bb3b674)。下文用模块所有权和数据流判断复用程度。按 import 数量计算百分比会漏掉被子类覆盖的初始化、批处理和发布逻辑。

**最主要的限制在控制器。** 原有 `train` 已经用到上游训练循环、FSDP 和推理后端，但在本地组织进程、供给轨迹和提交权重。新增 `cluster` 从上游训练器的构造函数开始复用。一个控制器负责整个作业，机器人代码只提供任务、工具环境、外部 Agent 和终局奖励。128 卡是可解析的资源方案，尚无该规模的训练结果。

## 逐层审计

| 层 | 基线入口 `train` | 原生入口 `cluster` |
|---|---|---|
| 入口和进程组 | [cli.py](../roboareal/cli.py) 设置 `AREAL_SPMD_MODE=1`，以 `torch.distributed.run --standalone` 启动。[distributed.py](../roboareal/trainer/distributed.py) 校验本机可见卡数和 world size。单改节点数无法扩展这个入口。 | [cluster.py](../roboareal/trainer/cluster.py) 直接调用 `PPOTrainer(config, train_dataset=...)`，上游 `RLTrainer._init_scheduler` 选择 Ray、Slurm 或本机调度器。 |
| 资源分配 | [native.py](../roboareal/trainer/native.py) 固定 FSDP 数据并行，TP、CP 为 1。[launch.py](../roboareal/inference/launch.py) 按本机 GPU 列表和回环端口起服务。 | `ModelAllocation.from_str` 解析每个角色。训练和采样分卡，上游 `TrainController` 与 `RolloutController` 创建进程、处理 RPC 和派发数据。无需在每个节点复制控制器。 |
| 训练循环与批次 | [AgentTrainer](../roboareal/trainer/async_train.py) 继承 `PPOTrainer.train`，自行初始化、使用空数据加载器和单组消费。控制进程广播组信息，训练 rank 从轨迹做本地切分。 | 任务索引组成 Hugging Face Dataset。原生 StatefulDataLoader、组采样、异步队列、策略滞后控制和数据并行分发共同决定批次。机器人端没有全局广播或第二套队列。 |
| 代理与多模态 | 默认 [vLLM recorder](../roboareal/inference/recorder.py) 写调用记录。可选 [PinnedEngine](../roboareal/inference/areal_proxy.py) 已用上游 SGLang 和 OpenAIProxyWorkflow，仍由本地管理代理和权重绑定。 | 原生 `RolloutController.start_proxy` 随 rollout worker 启动代理。每个样本得到独立会话。[RobotAgent.run](../roboareal/rollout/cluster.py) 转交会话地址和临时密钥，返回标量奖励。上游收集图像、token、logprob 和版本。 |
| 分组、奖励与损失 | [AgentActor](../roboareal/trainer/async_train.py) 继承 FSDPPPOActor，另做响应掩码、终止点截断、每局等权和训练分片。 | 原生 `GroupedRolloutWorkflow` 按逻辑样本归一化奖励，缺样整组丢弃。每次交互独立导出，终局折扣为 1，关闭 actor 二次奖励归一化。使用原生损失，长轨迹的权重、终止后输出和旧口径可能不同。 |
| 权重与版本 | 上游推理后端配合本仓库的版本注册表、摘要校验、路由、LoRA 磁盘发布或全参 XCCL。 | 由上游保存初始 LoRA、发布新版本、更新各个 SGLang 副本。示例使用共享盘，允许 1 步头部滞后。未移植原来整局固定摘要的保证，滞后上限也不等于整局版本固定。 |
| 恢复、监控和评测 | [RunJournal](../roboareal/backends/journal.py)、本地重启、策略校验、留出评测和配对实验已有各自的记录。 | 使用 AReaL saver、recover 和 stats_logger。示例每轮保存，恢复默认关闭。旧 journal 和配对报告不可直接接用。Slurm 重排队、节点失效和跨节点恢复需另做实测。 |
| 物理执行 | [ExternalRollouts](../roboareal/rollout/external.py) 管理应用进程、场景租约、工具网关、重置缓存、环境恢复和打分。[ElasticFleet](../roboareal/elastic.py) 能协调仿真资源。 | 两条路径共用场景和打分生命周期。每个 rollout 进程复用本地 ScenePool，工具密钥独立。仿真与推理共用该 worker 的第一张卡。没有跨机共享仿真池或自动迁移承诺。 |

上游关键实现可对照 [RLTrainer](https://github.com/areal-project/AReaL/blob/v2.1.1/areal/trainer/rl_trainer.py)、[控制器](https://github.com/areal-project/AReaL/tree/v2.1.1/areal/infra/controller)、[调度器](https://github.com/areal-project/AReaL/tree/v2.1.1/areal/infra/scheduler)、[组采样](https://github.com/areal-project/AReaL/blob/v2.1.1/areal/infra/remote_inf_engine.py)、[代理工作流](https://github.com/areal-project/AReaL/blob/v2.1.1/areal/experimental/openai/proxy/workflow.py) 和 [VLM 示例](https://github.com/areal-project/AReaL/blob/v2.1.1/examples/vlm/geometry3k_agent_grpo.yaml)。

## 适用范围

- 入口使用 AReaL 2.1.1 的 v1 单控制器、inline 代理、训练和推理分卡、无参考模型的 GRPO。原生 [OpenAI 客户端](https://github.com/areal-project/AReaL/blob/v2.1.1/areal/experimental/openai/client.py) 的 `_validate_multimodal_agent_backend` 会拒绝 vLLM 的可训练图像请求。这个限制已用真实 HTTP 请求复现。LoRA 选 FSDP 和 SGLang，上游不支持 Megatron LoRA 配 SGLang。
- [LIBERO 示例](../configs/cluster/libero.yaml) 使用本地 Qwen3.5 模型目录、LoRA rank 8 和所有匹配 q/v/o 投影。对缺少顶层文本维度的 Qwen3.5，复用本仓库已有逻辑传递 SGLang 的 `--json-model-override-args`，保留原模型文件。训练目标层和超参数需要单独标定。
- [任务配置](../configs/cluster/libero-robot.json) 相对 YAML 解析，256 个索引循环选择 16 个训练演示和两种 Agent。一个组的三次采样使用同一索引。自定义适配器的 `task(index)` 必须确定且线程安全。每个索引不代表一个独立场景。示例未开启 fused 模式或留出评测。
- 启动器对默认管理员密钥生成一次随机替代值。只在受信的集群内开放代理和 RPC。机器人配置会传给 worker，避免在其中写入密钥。仿真与 Agent 属于可信代码，外部进程可继承 worker 环境。超时和工具异常按失败上报，不能当作任务零分。异步取消时已经启动的子进程仍可能运行到自身超时。

## 部署与运行

使用 Linux、Python 3.11 和与 [AReaL v2.1.1 的依赖声明](https://github.com/areal-project/AReaL/blob/v2.1.1/pyproject.toml) 匹配的 FSDP、Ray 或 Slurm、OpenAI Proxy 依赖以及 SGLang 0.5.10.post1。控制器生成服务参数时也会检查 SGLang 包版本。预先在各节点准备环境，确认 `python3` 指向同一套依赖。旧的 vLLM 环境不宜就地覆盖。

在所有节点挂载同路径的代码、模型、LIBERO 数据和可写共享存储。在源码目录运行 `python -m pip install -e .`，将源码根目录加入 `PYTHONPATH`，因为 `examples` 和 `recipes` 没有打入 Python 包。仿真环境、演示文件与两个 Agent 的安装沿用 [LIBERO 运行指南](simulation-execution.md) 和 [Agent 指南](../examples/blackbox_agent/README.md)。将 `URA_ROOT`、`URA_PYTHON`、`QWEN_CLI`、`NODE_BIN` 设置在每个 rollout worker 的环境中，或显式写入调度配置的 `env_vars`。节点、worker 和 Agent 应可直接访问作业内网地址。

下面的路径为示例。在 Ray 集群上先检查 `ray status` 可见的资源，再从一个控制器执行命令。不要外套 torchrun。多机作业需确保集群间的 NCCL、代理和 RPC 通信正常。名称解析、日志和磁盘权重发布都依赖共享文件系统。

```bash
unset AREAL_SPMD_MODE
export AREAL_ROOT=/shared/robo-experiments
export MODEL=/shared/models/Qwen3.5-4B
export LIBERO_DATA=/shared/libero/datasets
export LIBERO_PYTHON=/shared/libero/runtime/libero-python
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
cfg=configs/cluster/libero.yaml

# 本机 2 卡，1 训练 + 1 采样
roboareal cluster --config "$cfg" --dry-run scheduler.type=local \
  cluster.n_nodes=1 cluster.n_gpus_per_node=2 actor.backend=fsdp:d1 \
  rollout.backend=sglang:d1 train_dataset.batch_size=2 \
  rollout.max_concurrent_rollouts=2 +total_train_steps=2 trial_name=smoke02

# Ray，2 节点 × 8 卡，8 训练 + 8 采样
roboareal cluster --config "$cfg" --dry-run trial_name=scale16

# Ray，16 节点 × 8 卡，32 训练 + 96 采样
roboareal cluster --config "$cfg" --dry-run trial_name=scale128 \
  cluster.n_nodes=16 actor.backend=fsdp:d32 rollout.backend=sglang:d96 \
  train_dataset.batch_size=64 rollout.max_concurrent_rollouts=128
```

去掉 `--dry-run` 才会申请资源。每次新实验换用独立的 `trial_name`。Slurm 环境用 `scheduler.type=slurm`，按所在集群配置上游调度器的分区、账户和启动参数。这里的 Slurm 验证只覆盖配置解析。

| 方案 | 每批组数 | 每组采样 | 名义每批局数 | 每轮名义批次 |
|---|---:|---:|---:|---:|
| 本机 2 卡 | 2 | 3 | 6 | 128，示例限 2 步 |
| Ray 16 卡 | 8 | 3 | 24 | 32 |
| Ray 128 卡 | 64 | 3 | 192 | 4 |

预检查只读配置、解析角色和检查容量，无法确认实际设备可用性、驱动、显存或共享目录。GPU 编号默认取每个 worker 的 `CUDA_VISIBLE_DEVICES` 第一项。对 UUID 或容器重映射，先确认 EGL 设备映射，必要时在机器人 JSON 设定 `render_gpu`。只有各 worker 都能安全使用同一个局部序号时才应覆盖。每进程最多六个仿真槽，需评估 CPU、内存与 GPU 渲染空间。

机器人记录位于 `$AREAL_ROOT/robot/<experiment_name>/<trial_name>/<worker-id>/<episode-id>/`，其中 `episode.json` 保存归一化前的奖励、场景槽、工具名和指标。AReaL 单独写训练日志、模型和恢复数据。控制器被强制退出时不能依赖进程退出钩子生成完整的资源报告。

## 验证范围和扩容标准

本次在隔离的 Linux 环境运行全套测试，284 项通过，9 项跳过。另用实际 LIBERO HDF5 数据逐一读取 256 个训练索引的重置计划，覆盖 16 个演示和两种 Agent。此检查只读取重置前缀，没有启动渲染或执行控制。SGLang 0.5.10.post1 的服务参数检查使用独立安装的包，未启动推理服务。

在装有上游代理依赖与本地 Qwen3.5 processor 的隔离环境复现测试。

```bash
CUDA_VISIBLE_DEVICES="" ROBOAREAL_TEST_PROCESSOR="$MODEL" \
  python -m unittest discover -s tests -p test_cluster.py -v
```

[测试](../tests/test_cluster.py) 覆盖配置拒绝、单控制器、设备选择、场景复用和失败传播。128 卡测试运行原生 PPOTrainer 初始化和数据加载路径，替换调度器并在 TrainController 启动 worker 前截停。另一项测试用真实代理 HTTP 路由、三个 Agent 子进程、图像处理器和 SGLang 请求构造器，检查图像、LoRA 版本、分组索引、原始奖励和组内归一化。模型输出由确定性测试源提供，未加载 GPU 模型。

1. **两卡闭环**。用独立资源跑两步，核对首个有效梯度、LoRA v0 到 v1 加载和下一批采样版本。记录实际 URA、Qwen Code 工具调用、图像及终止位置，排查全等分组和空响应。
2. **跨机 16 卡**。核对每个 rank 的主机和设备、每副本版本、共享盘发布耗时、队列等待和仿真槽利用率。单独做一次失败和恢复演练，检查数据游标、优化器及版本连续性。
3. **再扩至 128 卡**。上面的大小批次示例用于部署检查。评估扩展效率时需固定全局批次、任务与模型口径，增加训练轮数或任务数，并报告有效更新每小时、有效局数每 GPU 小时、尾部时延、丢组比例与策略滞后。验证学习收益另需独立留出集和同成功率耗时。旧版回放加速、单机结果和上游大规模论文都不能作为这个入口的实测结果。
