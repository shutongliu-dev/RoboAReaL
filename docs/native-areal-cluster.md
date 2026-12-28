# 把机器人训练接入 AReaL 原生集群

审计基线为 [RoboAReaL 88e2452](https://github.com/shutongliu-dev/RoboAReaL/tree/88e245228e32df811cd33f13721096f3258a9a9a) 和 [AReaL v2.1.1](https://github.com/areal-project/AReaL/tree/2058d12c61d809f944501c1d437746d90bb3b674)。下文用模块所有权和数据流判断复用程度。按 import 数量计算百分比会漏掉被子类覆盖的初始化、批处理和发布逻辑。

**最主要的限制在控制器。** 原有 `train` 已经用到上游训练循环、FSDP 和推理后端，但在本地组织进程、供给轨迹和提交权重。`cluster` 从上游训练器的构造函数开始复用，一个控制器负责整个作业。LIBERO 通过工作流和 FSDP 子类补充物理执行、策略绑定和按局计算的训练语义。128 卡是可解析的资源方案，尚无该规模的训练结果。

## 逐层审计

| 层 | 基线入口 `train` | 原生入口 `cluster` |
|---|---|---|
| 入口和进程组 | [cli.py](../roboareal/cli.py) 设置 `AREAL_SPMD_MODE=1`，以 `torch.distributed.run --standalone` 启动。[distributed.py](../roboareal/trainer/distributed.py) 校验本机可见卡数和 world size。单改节点数无法扩展这个入口。 | [cluster.py](../roboareal/trainer/cluster.py) 使用 `PPOTrainer` 的初始化和训练循环。LIBERO 子类选择机器人 actor 并记录初始摘要。上游调度器选择 Ray、Slurm 或本机执行。 |
| 资源分配 | [native.py](../roboareal/trainer/native.py) 固定 FSDP 数据并行，TP、CP 为 1。[launch.py](../roboareal/inference/launch.py) 按本机 GPU 列表和回环端口起服务。 | `ModelAllocation.from_str` 解析每个角色。训练和采样分卡，上游 `TrainController` 与 `RolloutController` 创建进程、处理 RPC 和派发数据。无需在每个节点复制控制器。 |
| 训练循环与批次 | [AgentTrainer](../roboareal/trainer/async_train.py) 继承 `PPOTrainer.train`，自行初始化、使用空数据加载器和单组消费。控制进程广播组信息，训练 rank 从轨迹做本地切分。 | 任务索引组成 Hugging Face Dataset。原生 StatefulDataLoader、组采样、异步队列、策略滞后控制和数据并行分发共同决定批次。机器人端没有全局广播或第二套队列。 |
| 代理与多模态 | 默认 [vLLM recorder](../roboareal/inference/recorder.py) 写调用记录。可选 [PinnedEngine](../roboareal/inference/areal_proxy.py) 使用上游 SGLang 和 OpenAIProxyWorkflow。 | [PinnedRobotWorkflow](../roboareal/rollout/pinned.py) 在每个推理 worker 内复用一个回环代理，用上游 OpenAIProxyWorkflow 生成独立会话。上游导出的交互直接进入组采样，省去训练前重读轨迹文件。普通自定义 `options` 仍走上游 `start_proxy` 和 [RobotAgent](../roboareal/rollout/cluster.py)。 |
| 分组、奖励与损失 | [AgentActor](../roboareal/trainer/async_train.py) 继承 FSDPPPOActor，另做响应掩码、终止点截断、每局等权和训练分片。 | 缺样和全等分组被过滤。LIBERO 只保留终止前的模型调用，使用 [RobotActor](../roboareal/trainer/robot_actor.py) 在每组内按局计算样本标准差。跨 DP 汇总有效 token 和局数，按每局有效 token 数反向加权。默认每个调用独立前向，可选[合并同一局的重复历史](#合并同一局的重复历史)。两种方式都只投影响应位置。 |
| 权重与版本 | 上游推理后端配合本仓库的版本注册表、摘要校验、路由、LoRA 磁盘发布或全参 XCCL。 | 上游发布权重并更新 SGLang 副本。记录共享盘 LoRA 文件的权重摘要，组内所有请求和重试使用同一个版本别名，逐 token 检查返回版本。训练侧检查策略滞后和同版本 logprob 偏差。文件摘要不能独立证明远端 GPU 常驻权重内容。 |
| 恢复、监控和评测 | [RunJournal](../roboareal/backends/journal.py)、本地重启、策略校验、留出评测和配对实验已有各自的记录。 | 使用 AReaL saver、recover 和 stats_logger。示例每轮保存，配对实验的两组训练每步保存恢复点。[ledger.py](../roboareal/rollout/ledger.py) 记录每组的去向、优化器更新和权重发布。每个已发布的 LoRA 按版本和摘要归档，可用 `evaluate` 做留出评测。已在单卡上验证中断恢复，Slurm 重排队和节点失效仍待实测。 |
| 物理执行 | [ExternalRollouts](../roboareal/rollout/external.py) 管理应用进程、场景租约、工具网关、重置缓存、环境恢复和打分。[ElasticFleet](../roboareal/elastic.py) 能协调仿真资源。 | 两条路径共用场景和打分生命周期。每个 rollout 进程复用本地 ScenePool，工具密钥独立。仿真与推理共用该 worker 的第一张卡。没有跨机共享仿真池或自动迁移承诺。 |

上游关键实现可对照 [RLTrainer](https://github.com/areal-project/AReaL/blob/v2.1.1/areal/trainer/rl_trainer.py)、[控制器](https://github.com/areal-project/AReaL/tree/v2.1.1/areal/infra/controller)、[调度器](https://github.com/areal-project/AReaL/tree/v2.1.1/areal/infra/scheduler)、[组采样](https://github.com/areal-project/AReaL/blob/v2.1.1/areal/infra/remote_inf_engine.py)、[代理工作流](https://github.com/areal-project/AReaL/blob/v2.1.1/areal/experimental/openai/proxy/workflow.py) 和 [VLM 示例](https://github.com/areal-project/AReaL/blob/v2.1.1/examples/vlm/geometry3k_agent_grpo.yaml)。

## 适用范围

- 入口使用 AReaL 2.1.1 的 v1 单控制器、inline 代理、训练和推理分卡、无参考模型的 GRPO。原生 [OpenAI 客户端](https://github.com/areal-project/AReaL/blob/v2.1.1/areal/experimental/openai/client.py) 的 `_validate_multimodal_agent_backend` 会拒绝 vLLM 的可训练图像请求。这个限制已用真实 HTTP 请求复现。LoRA 选 FSDP 和 SGLang，上游不支持 Megatron LoRA 配 SGLang。
- [LIBERO 示例](../configs/cluster/libero.yaml) 使用本地 Qwen3.5 模型目录、LoRA rank 8 和第 19、23、27、31 层的 q/v/o 投影（从 0 开始）。启动时核对每个目标层。对缺少顶层文本维度的 Qwen3.5 传递 SGLang 的 `--json-model-override-args`。SGLang 配置启用 1–8 的 CUDA Graph 批次，实际捕获和性能需看推理服务日志，未移植 vLLM 专属编译器及处理器缓存设置。
- [任务配置](../configs/cluster/libero-robot.json) 相对 YAML 解析，256 个索引循环选择 16 个训练演示和两种 Agent。一个组的三次采样使用同一索引。自定义适配器的 `task(index)` 必须确定且线程安全。每个索引不代表一个独立场景。示例未开启留出评测。
- `libero_arm` 直接选择[单机实验配置](../recipes/libero/execution_study.py)。默认 `integrated` 包含 native 物理步进、融合 OSC、延迟渲染、相机缓存、批量观测、重置图像与转移复用。使用[仿真指南](simulation-execution.md)在每个节点提前构建同一版本的原生扩展。预取使用同一张卡上的额外仿真进程，按收到的真实索引在等待场景槽时提前准备，避免在打乱的任务序列中猜测下一索引。仿真槽、预取进程和 SGLang 需共同纳入显存预算。
- 数据并行按完整任务组分发，每批组数至少等于训练 DP 数。短分片复用同模态输入补齐 FSDP 通信，缺少该模态时由一个持有样本的 rank 提供输入。补齐的前向不产生梯度贡献，不进入输出和归一化分母。
- 启动器对默认管理员密钥生成一次随机替代值。只在受信的集群内开放代理和 RPC。机器人配置会传给 worker，避免在其中写入密钥。仿真与 Agent 属于可信代码，外部进程可继承 worker 环境。超时和工具异常按失败上报，不能当作任务零分。异步取消时已经启动的子进程仍可能运行到自身超时。

## 部署与运行

单卡预跑记录的直接依赖版本见[训练约束](../recipes/libero/constraints-train-cu129.txt)与[评测约束](../recipes/libero/constraints-eval-cu129.txt)。分别在对应的 Python 3.11 环境中用 `pip -c` 约束安装过程，CUDA wheel 需要匹配的软件源。它们仅覆盖实测的关键包，不包含所有传递依赖。不要把 CPU 示例的依赖锁文件混入 GPU 环境。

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
mkdir -p "$AREAL_ROOT/names"
cfg=configs/cluster/libero.yaml

# 本机 2 卡，1 训练 + 1 采样，小批次冒烟
roboareal cluster --config configs/cluster/libero-2gpu.yaml --dry-run \
  train_dataset.batch_size=2 +total_train_steps=3 trial_name=smoke02

# Ray，2 节点 × 8 卡，8 训练 + 8 采样
roboareal cluster --config "$cfg" --dry-run trial_name=scale16

# 使用相同训练策略，切换为参考仿真和基础重置缓存
roboareal cluster --config "$cfg" --dry-run trial_name=reference16 \
  train_dataset.path=libero-reference.json

# Ray，16 节点 × 8 卡，32 训练 + 96 采样
roboareal cluster --config "$cfg" --dry-run trial_name=scale128 \
  cluster.n_nodes=16 actor.backend=fsdp:d32 rollout.backend=sglang:d96 \
  train_dataset.batch_size=64 rollout.max_concurrent_rollouts=128
```

去掉 `--dry-run` 才会申请资源。每次新实验换用独立的 `trial_name`。Slurm 环境用 `scheduler.type=slurm`，按所在集群配置上游调度器的分区、账户和启动参数。这里的 Slurm 验证只覆盖配置解析。

| 方案 | 每批组数 | 每组采样 | 名义每批局数 | 每轮名义批次 |
|---|---:|---:|---:|---:|
| 本机 2 卡冒烟 | 2 | 3 | 6 | 128，示例限 3 步 |
| 本机 1、2、4、6 卡 | 8 | 3 | 24 | 32 |
| Ray 16 卡 | 8 | 3 | 24 | 32 |
| Ray 128 卡 | 64 | 3 | 192 | 4 |

预检查解析角色和容量，拒绝已有的试验名，并在 `preflight` 中列出本机缺少的演示文件、Python 包、仿真解释器、原生扩展和 Agent 程序。使用本机调度器时，存在这些问题就不会启动。它不检查远端节点，也无法确认设备占用、驱动、显存或共享目录。GPU 编号默认取每个 worker 的 `CUDA_VISIBLE_DEVICES` 第一项。对 UUID 或容器重映射，先确认 EGL 设备映射，必要时在机器人 JSON 设定 `render_gpu`。只有各 worker 都能安全使用同一个局部序号时才应覆盖。每进程最多六个仿真槽，需评估 CPU、内存与 GPU 渲染空间。

### 单机配对实验

四份单机配置使用 AReaL LocalScheduler，无需启动 Ray。任务、批次、种子和优化器设置相同。单卡使用分时调度，多卡将训练和采样放在独立设备上。训练与采样的最优配比尚未实测。

| 配置 | FSDP 训练卡 | SGLang 与仿真卡 | 最大并发组数 |
|---|---:|---:|---:|
| [1 卡](../configs/cluster/libero-1gpu.yaml) | 1 | 与训练共用 | 2 |
| [2 卡](../configs/cluster/libero-2gpu.yaml) | 1 | 1 | 2 |
| [4 卡](../configs/cluster/libero-4gpu.yaml) | 1 | 3 | 6 |
| [6 卡](../configs/cluster/libero-6gpu.yaml) | 2 | 4 | 8 |

单卡使用 AReaL 的 `colocation`、独立采样进程和 `torch_memory_saver`。训练和推理轮流使用显存。策略滞后为 0，每批只消费同一版策略的样本，作业只计一张卡的 GPU 小时。LoRA 发布只传输增量，因此采样进程还通过 `--enable-weights-cpu-backup` 在主存中保留基座权重。多卡配置允许滞后一次更新，并发采样和训练。比较吞吐或成功率时，应在同一种调度模式内配对。用单卡与多卡的耗时直接计算扩展效率会混入调度差异。

#### 一条命令完成配对实验

`recipes.libero.native_study` 默认依次执行三步冒烟、冒烟评测、参考组训练、集成组训练和两组留出评测，最后输出配对报告。每个阶段都调用下文的手动命令，在前台同步运行。[每次更新 24 局的单卡冒烟](evidence/2026-12-26/native-smoke.md#eight-groups-per-update)已通过，正式配对收益仍待验证。

先在训练环境中设置 `MODEL`、`LIBERO_DATA`、`LIBERO_PYTHON` 和两个 Agent 的变量，并编译原生扩展。`AREAL_ROOT` 由命令设为实验目录下的 `areal/`。下例的 vLLM 位于另一个环境，该环境还需安装 `torch`、`transformers`、`safetensors`、`h5py` 和 `msgpack`。

```bash
export MODEL=/shared/models/Qwen3.5-4B LIBERO_DATA=/shared/libero/datasets
export LIBERO_PYTHON=/shared/libero/runtime/libero-python
export URA_ROOT=/shared/ura URA_PYTHON=/shared/ura-env/bin/python
export QWEN_CLI=/shared/qwen/cli.js NODE_BIN=/shared/node/bin/node
study="python -m recipes.libero.native_study /shared/robo-experiments/pair-812 \
  --gpus 0 1 2 3 4 5 --eval-python /envs/vllm/bin/python"

$study          # 只预检，不创建实验目录或分配 GPU
$study --run    # 开始实验，中断后用同一条命令继续
python -m recipes.libero.native_study /shared/robo-experiments/pair-812 --status   # 只读进度
python -m recipes.libero.native_study /shared/robo-experiments/pair-812 --report   # 离线复核
```

`--status` 读取已有记录，输出已完成阶段和首个尚未完成的阶段。训练只计已发布的更新，另列全等、失败和过期组数。评测按检查点列出通过校验的案例数、未解决的失败编号和已恢复的编号。阶段之间可能短暂显示 `absent`。此命令无需探测 GPU，不会启动服务、补写评测或生成 `comparison.json`。所有阶段结束后再用 `--report` 核对结果。

`--gpus` 接受 1、2、4 或 6 个 `nvidia-smi` 编号，并据此选择上表的配置。例如分配到一张卡且编号为 1 时用 `--gpus 1`。作业已有 `CUDA_VISIBLE_DEVICES` 时只能从中选取。计划列出预算、六条实际命令和阻碍启动的问题。有问题时返回非零状态。

#### 交替运行顺序

共享主机上的负载可能随时间变化。复测时可以让 Integrated 先运行，避免同一组总是在后一段时间占卡。冒烟和冒烟评测仍先执行，两组训练结束后再按相同顺序做留出评测。下面两轮只改变运行顺序和实验目录。

```bash
python -m recipes.libero.native_study runs/forward --gpus 1 --training-seed 812 --run
python -m recipes.libero.native_study runs/reverse --gpus 1 --training-seed 812 --integrated-first --run
```

顺序保存在实验计划里，续跑时保留 `--integrated-first`。只读查询 `--status` 返回 `arm_order`，最终报告的 `study.order` 列出实际使用的试验名。两种顺序都以 Reference 为基线，`candidate` 都指 Integrated。一次正序和一次反序可以检查对主机时间段的敏感性，估计不同训练种子的波动还需要独立重复。

#### 复用训练前向的对数概率

默认使用 AReaL 的 `recompute`，在更新前单独执行一次前向。可在新实验中加 `--reuse-train-logp`，让 AReaL 使用同一次训练前向计算的对数概率并分离梯度。冒烟、Reference 和 Integrated 会统一设置 `actor.prox_logp_method=reuse_train_logp`。恢复时必须保留原来的选项。

```bash
python -m recipes.libero.native_study runs/pair-reuse --gpus 1 --reuse-train-logp
python -m recipes.libero.native_study runs/pair-reuse --gpus 1 --reuse-train-logp --run
```

此选项要求关闭 dropout，每批只做一次 PPO 优化。行为概率始终来自生成时的策略。对于当前版本的样本，[一致性检查](../roboareal/trainer/logprob_parity.py)逐组比较训练和采样的响应令牌对数概率，要求绝对差的均值不超过 0.15、95 分位数不超过 0.50。允许滞后的样本仍检查覆盖范围和有限性。任意训练进程拒绝该批次时，所有进程都在优化器更新前停止。FSDP 为同步通信添加的空计算不参与核对。

两种模式的 [CPU 测试](#用-cpu-验证数值和策略发布)得到相同的更新。`timeperf/recompute_logp` 只记录单独前向的开销。要判断吞吐收益，需在相同设备和预算下比较完整作业的有效更新数与耗时。

#### 减少冻结层的反向计算

LIBERO 的 LoRA 只训练第 19、23、27、31 层的指定投影。AReaL 和 Transformers 会在安装适配器和启用梯度检查点时给输入注册梯度钩子。新实验可加 `--frozen-inputs`，复用原来本地训练入口的 [install_lora](../roboareal/trainer/frozen.py) 清理这些钩子，让 autograd 跳过不依赖任何可训练参数的计算。第一个 LoRA 层之后仍正常反向传播。该选项默认关闭，能和 `--reuse-train-logp` 单独或组合使用。

```bash
python -m recipes.libero.native_study runs/pair-fast --gpus 1 --frozen-inputs --reuse-train-logp
python -m recipes.libero.native_study runs/pair-fast --gpus 1 --frozen-inputs --reuse-train-logp --run
```

手动运行 `roboareal cluster` 时对应 Hydra 覆盖项为 `+actor.frozen_inputs=true`。仅支持原生 LIBERO LoRA 配置，要求开启梯度检查点。训练进程会验证所有启用的检查点都使用相同的非重入设置、输入钩子可移除且只有 LoRA 参数可训练。条件不满足时拒绝启动。预检列出各项优化的设置，重启和两组对照都要保持一致。

#### 合并同一局的重复历史

一个 Agent 可能连续调用模型数十次，每次都带着之前的工具对话。训练这些调用时，前面几轮的输入会被反复计算。新实验可以开启 `--pack-prefix-calls`，手动运行时设置 `+actor.pack_prefix_calls=true`。该选项默认关闭，能与上面两项优化组合使用。

```bash
python -m recipes.libero.native_study runs/pair-pack --gpus 1 --pack-prefix-calls
python -m recipes.libero.native_study runs/pair-pack --gpus 1 --pack-prefix-calls --run
```

1. 继续使用 AReaL 的独立 HF 导出。先逐条核对采样令牌、行为概率、版本和终止时间，再[检查相邻调用](../roboareal/rollout/prefixes.py)。
2. 前一次的完整输入和真实回答必须逐令牌出现在下一次提示的开头。模态位置、像素和图像网格也必须相同。历史被改写、图像变化、回答被截断或出现未知字段时，保留独立行。两段回答之间至少需要一个未监督令牌。
3. 用较长的原始序列训练。每段回答保留各自的版本和采样概率，只计一次损失。提示和工具返回保持屏蔽。每行合计监督令牌数受 `gconfig.max_new_tokens` 限制，避免把词表投影集中到一个过大的微批。要求关闭 dropout，重要性权重和拒绝采样都按令牌计算。

AReaL 的 M2PO 会在微批内按概率误差筛选令牌。合并两段回答可能改变筛选结果，因此只有 `actor.m2_threshold=null` 时才能使用该选项。

例如两次请求分别包含 10 和 13 个令牌，第二次保留了第一次的全部历史。合并后仍记录 2 次调用，训练 1 行、13 个输入令牌。此选项只减少训练侧的重复输入。它不会减少 Agent 请求、改变动作解析和奖励，或修改留出评测。

#### 推理环境检查

[推理环境检查](../recipes/libero/native_runtime.py) 在隐藏 GPU 的子进程中解析 AReaL 生成的 SGLang 参数，加载内核、HTTP 服务、Qwen3.5 和 OpenAI 代理，核对调度器与 CUTLASS 的延迟调用，并用 `nvcc` 编译一个 C++20 对象文件。通过预检后仍需在 GPU 上验证加载、生成、训练和评测。直接从源码导入且没有安装元数据的 AReaL 使用 Python 源码摘要。

Qwen3.5 的注意力门控和查询共用一个投影。SGLang 0.5.10.post1 默认按普通 QKV 分配 LoRA 缓冲区。原生入口为使用 Qwen3.5 LoRA 的 rollout worker 设置 `SGLANG_EXTERNAL_MODEL_PACKAGE=roboareal.inference.sglang_models`，通过 [SGLang 模型钩子](../roboareal/inference/sglang_models/qwen3_5.py) 提供 QKV 的完整宽度。其他投影仍由上游计算。预检会在 `meta` 设备上构造 Transformers 注意力层，核对实际注册类的 QKV 和输出投影尺寸。若已有其他模型注册包，启动前会报告冲突。无需修改权重或替换安装目录里的库文件。

| 失败位置 | 检查项 |
| --- | --- |
| 采样子进程导入失败 | AReaL 2.1.1 调用七参数 `configure_scheduler`。SGLang 0.5.11 已改接口，可用上游锁定的 0.5.10.post1，并核对内核与 PyTorch、CUDA 的链接。 |
| CUTLASS 构建或 FLA 反向传播失败 | CUTLASS DSL 4.9 需要 TVM-FFI 支持 `map_dataclass_to_tuple`。在 H100、Triton ≥ 3.4、TileLang 0.1.9 环境中，`apache-tvm-ffi==0.1.11` 已通过图文推理和反向传播实测。0.1.16 能启动 SGLang，但这版 TileLang 导入时会报 `ffi.Tensor` 冲突。配对实验按硬件和 FLA 环境检查这个延迟导入。 |
| 单卡 worker 启动时报 `libcudart.so.12` 缺失 | 训练进程在导入 PyTorch 前就要预加载 `torch_memory_saver`。将与训练环境匹配的 CUDA 运行库目录加入 `LD_LIBRARY_PATH`，例如该虚拟环境下的 `lib/python3.11/site-packages/nvidia/cuda_runtime/lib`。原生入口让 AReaL 在启动 SGLang 时去掉训练侧的预加载设置。 |
| 首次生成报缺少 `<concepts>` | 检查 worker 的 `CUDA_HOME`、`NVCC_CCBIN`、`CXX` 和 `PATH`。CUDA 12.8 配 G++ 10.5 能编译 H100 的 SGLang `resolve_future_token_ids` 内核。 |
| 已注册适配器，生成时报 `LoRA buffer shape` | Qwen3.5-4B 的 QKV 输出是 10,240 行，O 投影输入是 4,096 列。若 QKV 缓冲区只有 6,144 行，检查 rollout worker 的 `PYTHONPATH` 是否能导入本仓库，以及上述模型注册变量是否在服务启动前生效。 |
| 训练已更新，但不同版本输出概率相同 | SGLang 0.5.10.post1 的 Qwen3.5 模块名为 `model.layers.<n>.qkv_proj` 和 `model.layers.<n>.o_proj`，权重前缀里的 `self_attn` 不出现在这两个模块名中。预检会验证两者都能通过 LoRA 层筛选。实测可对同一图像按 v0 → v1 → v0 的顺序比较首个生成位置的候选对数概率，使用一次真实更新前后的权重。仅核对注册名、路径或最终生成的字符串无法检出这个问题。 |

本地训练启动失败时，训练器通过本次作业的 LocalScheduler 回收已注册的残留 worker。初始策略、每次更新和恢复时，控制器核对各 SGLang 副本 `/v1/models` 中的 LoRA 别名与路径。缺失、重复或指向其他路径都会阻止继续训练。

| 情况 | 处理方式 |
|---|---|
| GPU 被占用 | 每个阶段启动前检查一次计算进程和显存，占用时退出。不等待，也不结束其他进程。同一主机上的多个配对实验以 `/tmp` 中的锁互斥。手动启动的作业不持有该锁。 |
| Ctrl-C、SIGTERM 或终端断开 | 向当前阶段发送一次中断，等它写完结束记录并退出。评测会先完成正在运行的用例。不要再对控制器使用 `kill -9`。 |
| 训练失败 | 保留试验并退出。重跑时从最近的恢复点继续，已花费的时间计入结果。 |
| 控制器被强制终止 | 该次启动的耗时无法确认，配对比值不再成立。命令拒绝继续，加 `--new-attempt integrated` 可保留旧试验并从头训练该组。报告在 `discarded_attempts` 中列出弃用的试验。 |
| 冒烟未通过 | 下次运行使用新的试验名。单次启动须完成三次更新，每步改变权重并归档策略。允许滞后一步时，前两步都可能用初始策略的样本，因此还会核对至少一批实际用了更新后的策略。两种 Agent 都要有得分记录，每张采样卡都要有仿真。 |
| 评测中断 | 已完成的用例不重采。残留的工作目录移到 `interrupted/`，不删除。 |
| 代码、配置、设备、驱动、模型、依赖版本或种子改变 | 拒绝继续，并列出改变的字段。恢复原状，或换用新目录。 |

实验目录中的 `study.json` 固定全部设置，`comparison.json` 是最终报告。报告的 `withheld` 非空时返回非零状态。两组各训练 32 次更新，按相同的 68 个用例评测第 0、12、24、32 步。冒烟评测只用第 16 号演示检查评测环境，分数不参与比较。

配对实验在各阶段启动前复核 [外部输入](../recipes/libero/native_inputs.py)。`study.json` 的 `external_inputs` 和最终报告的 `study.external_inputs` 记录用于该任务的 HDF5、Qwen Code 入口与同目录的 JS 模块和分块、URA 和 OpenAI Codex SDK 源码、LIBERO、robosuite 和 MuJoCo 的 Python 源码摘要。有配套 Codex CLI 时也核对可执行文件，显式指定 `QWEN_CLI` 时核对 Node.js。摘要由 Agent 和仿真实际使用的解释器协助生成，不保存外部文件内容。若在相同路径下替换文件，下次检查会列出变化项并阻止继续。此检查不涵盖所有动态库、场景资源或运行中瞬时更改。离线 `--status`、`--report` 只读取留档，不要求这些环境仍可用。

实验有以下限制。

- 实验期间不要更新这份代码。命令在每个阶段前检查源码，训练中途的改动要到阶段结束后才能发现。
- 较早的实验若没有 `external_inputs` 字段，只核对 URA、Qwen Code 和 LIBERO 数据的路径。不能据此断定当时的文件内容与当前一致。
- 命令不检查磁盘余量，也无法发现其他容器中显存占用低于 1 GiB 的进程。
- 三步冒烟覆盖更新后策略的采样与消费。长期训练的稳定性和学习效果仍需查看正式训练的 `policy_revisions`、有效更新记录和留出集曲线。
- `PYTHONPATH` 会同时传给训练和评测环境，不要在其中加入某个环境的 `site-packages`。

#### 手动分步运行

以下命令仍可单独使用。

沿用上面的环境变量。下面假设作业获分配 GPU 0–5。在共享机器上使用实际获分配的数字编号，不要覆盖资源管理器给出的限制。实际启动会检查编号是否重复和 CUDA 可见卡数，无法判断其他作业是否占卡。

先跑三步冒烟。最后一条命令在记录不一致、训练未正常结束或更新不足三次时返回非零状态。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5
cfg=configs/cluster/libero-6gpu.yaml
trials=$AREAL_ROOT/robot/robo_libero
id=$(date +%Y%m%d%H%M%S)
roboareal cluster --config "$cfg" --dry-run trial_name="smoke_$id" +total_train_steps=3
roboareal cluster --config "$cfg" trial_name="smoke_$id" +total_train_steps=3
roboareal cluster-report "$trials/smoke_$id" --require-updates 3
```

冒烟通过后，在同一组 GPU 上依次训练两组。开启逐步恢复点后，中断时用原命令重跑即可继续。

```bash
recover="recover.mode=on +recover.freq_steps=1"
roboareal cluster --config "$cfg" trial_name="ref_$id" $recover train_dataset.path=libero-reference.json
roboareal cluster --config "$cfg" trial_name="opt_$id" $recover
roboareal cluster-compare "$trials/ref_$id" "$trials/opt_$id"
```

留出评测沿用单机实验的 vLLM 服务和 68 个用例，需在旧入口的 vLLM 环境中运行，并设置相同的 `MODEL`、`LIBERO_DATA` 和 `LIBERO_PYTHON`。两组依次评测，使用同一个 Agent 工作目录。步数不能超过实际更新数。

```bash
for arm in ref opt; do
  roboareal evaluate "$trials/${arm}_$id" --output "runs/${arm}_$id-panel" \
    --policy-gpu 0 --render-gpus 0 --steps 0 12 24 32 --seeds $(seq 16 49) \
    --sampling-seed 731 --agent-workspace runs/cases
done
roboareal cluster-compare "$trials/ref_$id" "$trials/opt_$id" --target-hits 42 --gpu-hours 1 2 3 \
  --reference-panels "runs/ref_$id-panel" --candidate-panels "runs/opt_$id-panel"
```

`cluster-compare` 离线读取记录。两组的任务、种子、批次、优化设置或基础模型不同时拒绝比较，并列出不同的字段名。下列任一情况会使所有比值为空，原因写在 `withheld` 中。

- 记录不一致，有一组未正常结束，或恢复前的某次启动缺少结束记录，无法确认耗时。
- 任意一次启动的卡数、并发或 RoboAReaL 代码不同。
- 初始 LoRA 摘要不同，或有效更新数不同。

比值大于 1 表示候选组更好。达到目标分数的耗时只在两组都通过训练达标时计算，并要求评测的权重摘要与该步发布的权重一致。耗时为控制器运行时间，包含启动和恢复时丢弃的工作，不含两次启动之间的间隔。单个种子的差异不能说明学习效率，至少换用几个 `seed` 重复配对。

#### 同一训练预算能拿到什么策略

先选好训练预算，再用 `--gpu-hours` 指定一个或多个 GPU 小时上限。对于一键实验，完成两组评测后也可以单独运行下面的离线命令。若某组从头重试过，把目录名换成 `comparison.json` 中 `study.order` 对应的实际名称。

```bash
root=runs/pair-812
trials="$root/areal/robot/robo_libero"
roboareal cluster-compare "$trials/reference-1" "$trials/integrated-1" \
  --reference-panels "$root/panels/reference-1" --candidate-panels "$root/panels/integrated-1" \
  --gpu-hours 1 2 3 --target-hits 42
```

`held_out.gpu_budgets.points` 给出每组在预算内最后发布且有评测记录的版本、实际花费、剩余预算和得分。按发布时间选取，即使更早的版本分数更高也不会改选。第一个已评测更新还未发布时使用初始策略。检查点之间不插值，超过训练总时长后沿用最后一版。

花费按发布前累计的控制器秒数乘分配卡数、再除以 3600 计算，包含恢复时丢弃的工作，不含单独评测、独立冒烟或被弃用的整次实验。两组可能选择不同步数，也可能有不同的剩余预算。解读时同时查看 `step` 和 `remaining_gpu_hours`。每条 `paired` 按相同留出案例比较，以演示种子为单位做配对自助抽样。若资源和记录不可比，或同一初始策略在两组的逐例成功结果不一致，`points` 为空，原因见 `held_out.gpu_budgets.withheld`。

机器人记录位于 `$AREAL_ROOT/robot/<experiment_name>/<trial_name>/<worker-id>/<episode-id>/`，其中 `episode.json` 保存归一化前的奖励、场景槽、工具名和指标。试验目录中的 `run.json` 保存实验、仿真组别和部署信息，`ledger/` 保存更新记录，`policies/` 保存每个已发布的 LoRA。AReaL 单独写训练日志、模型和恢复数据。

两组留出评测都使用 Reference 的物理仿真，URA 在终止动作后退出。两组的 vLLM 都用 `--gdn-prefill-backend triton`，避免 H100 上首次启动时编译大量 FlashInfer GDN 内核。请使用支持该选项的评测环境（本次使用 vLLM 0.20.2）。评测计划在 `native_panel` 中记录这些条件。缺少相同条件记录的旧面板需重新评测。报告的 `held_out.paired` 逐步列出策略摘要是否相同、首次分歧位置及各 Agent 的一致性。若第 0 步相同策略在配对案例上的成功结果不同，报告保留曲线和训练吞吐，省略达标时间比，并在 `held_out.withheld` 中说明原因。

原生 LIBERO 训练和评测共用 `gconfig.max_new_tokens` 和 `rollout.agent.engine_max_tokens`，分别限制每次生成的 token 数和上下文总长度。代理保留客户端或剩余上下文给出的更短上限。Qwen Code 只接收任务工具，关闭会触发额外请求的自动记忆功能。URA 通过启动参数接收生成上限。评测计划中的 `native_panel.agent_generation=training_limits_v1` 标识这套规则，旧面板需要换目录重跑。

**采样停顿时，先区分会话启动和智能体执行。** AReaL 2.1.1 给每局授予一次启动名额。如果服务端已建好会话，客户端却没收到响应，原生客户端会重试。再次分配需要新的名额，可能反复收到 HTTP 429。RoboAReaL 的[本地代理](../roboareal/inference/session_start.py)复用 AReaL 的管理员鉴权和会话分配函数。智能体确认启动前，同一任务、同一参数的重试复用首次成功响应。确认、过期或清理后不会重新发放该响应。

代理建连使用 `rollout.setup_timeout`，默认 300 秒。智能体开始运行后，执行时限仍由 `episode_timeout` 控制。会话启动超时按采样失败处理，也会计入连续失败组数。若在获得名额后、实际分配前中断，上游可能留下未用名额。代理只接受正在等待的任务，额外名额不能开启其他任务。用 [CPU 回归测试](../tests/test_areal_proxy.py) 可以复现三局同时丢失首次响应、鉴权失败、启动超时和长时间执行。

**SGLang 的服务窗口要留余量。** 在 SGLang 0.5.10.post1 上，23,617 个输入令牌加 959 个预留输出令牌正好达到 24,576，服务窗口同为 24,576 时会返回 HTTP 400。该版本调度器还会为最长输入预留位置。默认配置将 `sglang.context_length` 设为 24,704，预检要求它至少比 `rollout.agent.engine_max_tokens` 大 6。训练与评测的逻辑窗口仍是 24,576，单次生成最多 1,024。确认 KV 缓存容量也能容纳完整请求。

**请求被拒绝后，检查下一次 LoRA 卸载。** SGLang 0.5.10.post1 先获取适配器引用，再校验长度。请求在进入调度器前被拒绝时，正常输出路径无法释放引用。AReaL 在稍后发布权重时会等旧适配器卸载，即使新适配器已列在 `/v1/models` 中也可能超时。恢复时以控制器的已发布版本及恢复点为准。

[单卡实测与恢复记录](evidence/2026-12-27/native-restart.md)包含两项独立检查。H100 回归测试中，服务拒绝超长文本和图像请求后，旧适配器成功卸载，新适配器的回答和首个生成位置的 12 个候选对数概率保持一致。另一次训练在第 20 步发布后连续触发 11 次控制器超时，同一时段的 657 份智能体进程记录均未报告执行超时。排查时应同时查看 `groups.jsonl`、`process.json` 和控制器日志。

Qwen3.5 多模态 LoRA 服务通过 `SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE` 加载[兼容处理](../roboareal/inference/sglang_processors/__init__.py)。只对 0.5.10.post1 生效。单请求在分词或图像处理阶段失败或被取消时，清理该请求的状态、归还它持有的引用并保留原错误。正常输出、批请求和其他版本沿用上游逻辑。已有自定义处理器包时保留原设置并记录警告，此时需自行核对旧适配器卸载行为。独占卡测试 `tests/test_native_sglang_gpu.py` 会验证边界请求完成、文本和图像超限请求返回 400、旧适配器卸载以及新适配器仍可推理。

原生 URA 关闭网关重试并检查每次模型请求是否完成。服务错误、未交付的响应、超时和中断会使该局无效，避免把故障当成任务失败或训练 Agent 没有收到的响应。正常达到回合上限时，仍按仿真器结果计分。执行终止动作或主动结束时，允许 SDK 主动关闭连接产生的 `TransportClosedError`。评测计划用 `require_complete_ura_requests` 记录此检查。

vLLM 0.20.2 的 `qwen3_coder` 解析器在同一流式增量中收到多个控制标记时可能丢失工具参数。RoboAReaL 对使用自动工具选择且没有停止字符串的对应请求拆分标记，交给原解析器处理，再合并输出。其他版本和工具解析器保持原行为。

### 采样和训练报告

原生 LIBERO 采样由控制器统一限制策略滞后。worker 保留本机并发上限，独立检查每组策略版本。控制器丢弃过期组后会归还额度。单个 worker 连续失败 8 组时，AReaL 抛出 `WorkflowContractError`，避免固定批次无限重试。可在机器人 JSON 中用 `max_failed_groups` 调整该上限。同奖励组和过期组不算运行错误。

```bash
roboareal cluster-report "$AREAL_ROOT/robot/robo_libero/local6"
roboareal cluster-report "$AREAL_ROOT/robot/robo_libero/local6" --rollout-timing
```

将 `local6` 换成实际的 `trial_name`。这个命令只读单个实验的机器人记录，不启动模型和仿真服务。报告按 worker 和 Agent 汇总局数、奖励和成功率。各主机需要校时。整体吞吐按有时间记录的局数除以首个 Agent 开始到最后一个 Agent 结束的秒数，包含期间的空闲间隔。每局时长不含排队和仿真初始化。

| 字段 | 如何解读 |
|---|---|
| `rollout_timing` | 加上 `--rollout-timing` 后，读取单机网关轨迹，按每次已发布更新的采样等待区间裁剪并合并并发事件。包含等分组以及有完整轨迹的失败组。要求控制器与 worker 共用时钟。多机、缺少部署信息或没有可信发布记录时返回 `unavailable`。|
| `rollout_timing.environment_fraction_of_wait` | 等待采样期间，至少一个环境请求活跃的时间占比。包含前缀恢复、步进（含缓存命中）、快照和恢复。`step_s` 已包含 `reuse_s`。工具、环境、模型可能重叠，各项不能相加或直接换算为提速。查看 `by_update` 定位慢批次。|
| `rollout_timing.traces` | 全部本机原生局目录中的已读、缺失和无效或未完成轨迹数。缺失和无效轨迹不计时，因此部分记录下的活跃时长是下界。|
| `rollout_timing.unscored` | 对没有 `episode.json` 的局，按启动器回执区分超时、其他已结束、缺少进程回执、回执无效。只从会话匹配的 `process.json` 确认超时，不根据退出码推断。`timeout_process_s` 累计所有超时进程的执行秒数，`timeout_in_wait_s` 只计与已发布更新的等待区间重叠的时间，并发去重。工具调用和环境步进数只覆盖有完整网关轨迹的超时局（`timeouts_with_trace`）。|
| `sampled_groups` | 每次派发使用独立标识。检查组大小、样本序号、策略版本与权重摘要。全等分数组计入完整组。只有部分记录到达时，组暂列为不完整。|
| `by_agent.<agent>.tool_calls` | 统计每局记录的工具调用数，含总数、p50、p95、p99 和最大值。只统计有明细的 `reported_episodes` 局，空列表计为零。对照各 Agent 的时长分布可定位长尾。工具调用次数和送入训练的模型请求数可能不同。 |
| `training_mix.by_agent` | 按实际启动的 Agent 统计已发布更新使用的组数与局数。对照 `by_agent` 查看采样后有多少局进入训练。全等分数组、过期样本和已回滚更新不计入。若某个训练组的局记录不完整、Agent 不一致或策略摘要不符，计入 `training_mix.unattributed_groups`。训练账本缺失或不可信时 `training_mix` 为 `null`。 |
| `overall.terminal_tail`、`by_agent.<agent>.terminal_tail` | 从终止动作到 Agent 进程退出的累计秒数及其占有终止时间记录的局总时长的比例。并发进程的时间可重叠，不能直接换算为节省的墙钟时间。|
| `overall.truncated_outcomes`、`by_agent.<agent>.truncated_outcomes` | 将达到轮数上限的 `truncated` 局按仿真结果分成成功、未成功和结果未知三类。Qwen Code 可能在机械臂完成动作后继续对话直至触顶。成功局照常计入成功率，未知结果不按奖励值推算。运行异常另计。留出评测可用 `roboareal compare <面板目录>` 查看各检查点和各 Agent 的同一统计。|
| `by_agent.<agent>.ura_stops` | 分别统计仿真终止、Agent 主动结束和达到回合上限。只有记录了停止原因的 URA 局会计入。|
| `program_activity` | 在 `overall`、各 worker、`by_agent.<agent>` 和 `training_mix.by_agent.<agent>` 下查看。只计同时报告无效程序数和决策后物理步数的局。最后一项仅包含实际发布更新所用的组。|
| `workers` | 查看本机渲染卡编号、p50 和 p95、槽位与图像复用、动作缓存命中。不同主机可以有相同卡号。|
| `imbalance` | 各 worker 局数和忙碌时长的最大值与均值之比。值为 1 表示均衡。|

**排查采样长尾时，先看动作有没有执行。** URA 的轮数上限按 SDK 计数，一轮可发出多次模型请求和工具调用。`invalid_programs` 统计解析器拒绝的动作程序，例如漏写括号的 `lift`。`invalid_without_steps` 只计至少有一次拒绝且重置后物理步数为零的局，另列有计时的局数和累计进程时长。已经执行过动作的局和只观察就结束的局都不会进入这一项。累计时长可能重叠。进程正常退出且仿真结果有效的局仍按原始任务结果打分。

缺少 `episode.json` 的目录可能正在运行，也可能已失败。旧记录缺少派发标识时计入 `ungrouped_episodes`。没有训练记录的旧实验中，`updates` 和 `accepted_groups` 为 `null`。

原生 LIBERO 训练会记录各组的采样版本、优化器执行结果和发布记录。先检查 `training.verified` 和 `training.problems`。例如 `behavior_policy_mismatch` 表示采样记录与训练使用的策略版本或已发布的权重摘要不符。核对通过只说明记录一致，实验是否完成还要查看 `training.launches`。

| 字段 | 如何解读 |
|---|---|
| `updates`、`accepted_groups` | 按成功执行优化并完成发布的更新及其训练组计数。恢复时回滚的更新单独列入 `training.superseded_updates`。 |
| `training.expired_in_queue`、`training.policy_lag` | 分别统计排队期间过期并被替换的组数，以及进入更新的组采样时落后的版本数。 |
| `training.workload` | 已发布且保留的更新中，原始模型调用数 `calls`、包含提示和回答的实际训练输入令牌数 `input_tokens`、计算损失的响应令牌数 `response_tokens`。不含填充和 FSDP 同步用的额外前向计算。按 Agent 的明细见 `training_mix.by_agent`。 |
| `training.workload.learner_rows`、`training.workload.unpacked_input_tokens` | 启用历史合并时，分别表示合并后的训练行数和独立处理各次调用所需的令牌总数。用 `1 - input_tokens / unpacked_input_tokens` 计算减少的输入比例。实际吞吐还要看训练时间、采样长尾和各进程的工作量。 |
| `training.workload.rank_peak_over_mean` | 对每步、每种计数，先算最忙训练进程的工作量除以各进程均值，再对更新取平均。即使负载最大的进程轮换，也能看到单步不平衡。单卡为 1。新旧账本混用时省略整项工作量。计数和各进程的响应令牌总量冲突时，报告标记为不可信。 |
| `training.logp_error` | `current_groups` 是以当前策略采样并完成一致性核对的训练组数。对每组的响应令牌，先算训练与采样对数概率的绝对差，再取均值和 95 分位数。`max_group_mean` 和 `max_group_p95` 分别取所有训练进程、所有保留更新中这两项的最大值，可能来自不同组。没有当前策略的训练组或有旧账本缺测时省略整项。 |
| `training.gpu_hours_per_update` | 各次启动的控制器时长乘分配卡数，求和后除以保留的更新数。强制退出时只能计到最后一条日志。 |
| `training.settled_groups` | 每次派发的结果，分为可训练、全等分、过期、失败和取消。|
| `sampling_by_policy.policies` | 按采样时的策略版本和权重摘要统计。`informative_fraction` 是有奖励差异的组占已结束组的比例，分母包括失败、过期和取消组。`trained` 只数被保留更新实际使用的组，允许跨版本消费。回滚后无法匹配到保留权重的组单列在 `sampling_by_policy.unattributed_groups`。|
| `sampling_by_policy.policies[].equal_reward` | 对照完整的同策略回执，分开统计全 1、全 0、其他等分奖励和无法核实的组（`all_one`、`all_zero`、`other_reward`、`unverified`）。这些数值描述采样奖励。判断策略能力请看留出评测。|
| `training.phases`、`training.loop_share` | 控制器等待采样、训练和发布的时间及占比。|
| `training.allocated_gpu_hours` | 所有启动占用的 GPU 小时，包括失败的启动。强制终止的启动只计到最后一条记录。|

对照前核对两个预检输出的 `preflight` 均为空且 `experiment_sha256` 一致。首次预检会读取底模权重、分词器和配置文件计算摘要。新实验请使用新目录。需要恢复时从首次启动起设置 `recover.mode=on +recover.freq_steps=1`，重启沿用相同的实验名、试验名和训练参数。控制器在 `run.json` 核对实验和仿真设置，拒绝复用不匹配的目录。

LoRA 训练将可训练参数、持久缓冲区和优化器状态写入 PyTorch Distributed Checkpoint（DCP）。冻结参数直接来自通过摘要校验的原始模型。重启时要保留完整的试验目录、AReaL 检查点目录和同一份底模。单独复制 LoRA 归档只能用于评测。学习率、数据游标和最新完整检查点的发布仍由 AReaL 管理。参见[单卡中断恢复记录](evidence/2026-12-26/native-recovery.md)。

两份原生 LIBERO 配置均启用 `stop_ura_on_terminal`。URA 在收到已终止的动作结果或确认 `finish_task` 后调用 SDK 的取消接口。单独收到成功标志不会中断，奖励仍取自仿真。SDK 关闭连接时可能报告 `TransportClosedError`，报告中的 `ura_transport_closed` 单列这类退出。旧版单机配对训练和 Qwen Code 沿用各自原来的退出行为。对比时两组应使用相同的退出设置。

[URA 工具配置](../examples/blackbox_agent/ura_tools.py)只向策略声明当前场景的 MCP 工具。移碗任务允许 `observe_robot`、`run_program` 和 `finish`。模型生成未声明的工具名时，SDK 收到本地拒绝，场景没有动作。训练响应保留模型原始输出，`ura_rejected_tool_calls` 汇总报告该字段的局数、受影响局数和拒绝次数。请求中断、传输失败和重试仍按运行异常处理。训练记录和留出评测计划都标记工具范围，旧配置不能接着新配置续跑。

在已安装 URA 和 Codex SDK 的环境中，以下测试通过本机模拟服务验证工具范围、错误处理和真实进程退出，无需 GPU。

```bash
ROBOAREAL_TEST_URA=1 python -m unittest discover -s tests -p test_ura_terminal.py -v
```

## 验证范围和扩容标准

在隔离的 Linux 环境分别检查模型、分布式通信和仿真。只有真实模型更新和跨机测量才能说明扩展效率。[732 局物理回放](evidence/2026-12-18/libero-execution.md)中，`fused` 吞吐为参考组的 3.33 倍，`integrated` 为 3.29 倍。回放没有执行在线推理和优化器更新。

在装有上游代理依赖与本地 Qwen3.5 processor 的隔离环境复现测试。

```bash
CUDA_VISIBLE_DEVICES="" ROBOAREAL_TEST_PROCESSOR="$MODEL" \
  python -m unittest discover -s tests -p 'test_cluster*.py' -v

# 原生扩展已编译且有可用的 EGL 设备时，再启用真实仿真检查
ROBOAREAL_TEST_PROCESSOR="$MODEL" ROBOAREAL_TEST_NATIVE=1 \
  ROBOAREAL_TEST_LIBERO="$LIBERO_DATA" LIBERO_GPU=0 \
  python -m unittest discover -s tests -v
```

[控制器和代理测试](../tests/test_cluster.py) 运行 128 卡配置的 PPOTrainer 初始化与数据加载，替换调度器并在 TrainController 启动 worker 前截停。三个 Agent 子进程使用实际 HTTP 代理、图像处理器、RemoteInfEngine 和 SGLang 请求构造器。测试在生成中途发布下一版本并注入一次中断，检查重试和后续交互是否仍使用同一别名。推理服务响应由测试提供。

[训练语义测试](../tests/test_cluster_semantics.py) 用旧训练器逐项对照掩码、行为 logprob、分组优势和奖励。两个 CPU Gloo 进程执行 AReaL 打包和前后向循环，用小型测试模型检查不等长分片、模态缺失及同步拒绝错误批次。Qwen3.5-4B 在 meta 设备上验证 12 个 LoRA 投影和 24 个可训练张量。真实仿真测试使用脚本化 Agent 执行重复动作，核对预取、重置图像复用和转移缓存。

[记录测试](../tests/test_training_ledger.py)、[试验标识测试](../tests/test_trial_identity.py) 和 [配对测试](../tests/test_native_study.py) 不需要 AReaL，用模拟事件覆盖中断、恢复、残缺文件和混合策略。[一键实验测试](../tests/test_native_paired_study.py) 启动真实子进程，注入崩溃、信号、强制终止、残留目录和配置漂移。训练、推理和 `nvidia-smi` 均由替身提供。[接口测试](../tests/test_cluster_contracts.py) 核对所依赖的 AReaL 2.1.1 接口。真实 SGLang 推理与显存切换在下文单卡实验中单独验证。

[双进程 FSDP 测试](../tests/test_native_update.py)在 CPU 上分别读取原始和精简 DCP，校验冻结的共享权重、持久缓冲区和下一步 AdamW 更新。两种格式恢复后的参数都与连续训练逐元素相同。下列三项仍需独立的多卡实测。

1. **两卡闭环**。用独立资源跑三步，核对首个有效梯度、LoRA v0 到 v1 加载和后续采样版本。记录实际 URA、Qwen Code 工具调用、图像及终止位置，排查全等分组和空响应。
2. **跨机 16 卡**。核对每个 rank 的主机和设备、每副本版本、共享盘发布耗时、队列等待和仿真槽利用率。单独做一次失败和恢复演练，检查数据游标、优化器及版本连续性。
3. **再扩至 128 卡**。上面的大小批次示例用于部署检查。评估扩展效率时需固定全局批次、任务与模型口径，增加训练轮数或任务数，并报告有效更新每小时、有效局数每 GPU 小时、尾部时延、丢组比例与策略滞后。验证学习收益另需独立留出集和同成功率耗时。旧版回放加速、单机结果和上游大规模论文都不能作为这个入口的实测结果。

## 在一张空闲 GPU 上验证 LoRA 和显存恢复

[单张 H100 实测](evidence/2026-12-26/native-smoke.md)使用每步 2 组、每组 3 局的小批次配置，连续发布 3 次更新。两种 Agent 共采样 30 局，其中 18 局进入训练。其余 12 局来自组内奖励完全相同的 4 个组。

后续[每步 8 组的实测](evidence/2026-12-26/native-smoke.md#eight-groups-per-update)采用正式配对实验的批次大小。三次更新合计 476 个模型请求，输入共 1,684,103 个令牌，其中 23,805 个响应令牌参与损失计算。训练记录和策略摘要能核对全部 72 局。

指定一个已完成至少一次更新的原生 LIBERO 试验目录。保留训练时的 `MODEL` 和依赖环境，显式选择一张分配给自己的空卡。这个[硬件测试](../tests/test_native_sglang_gpu.py)会校验基座和两份适配器的摘要，获取设备锁，在本地启动 SGLang。默认测试跳过这一步。

```bash
CUDA_VISIBLE_DEVICES=1 \
ROBOAREAL_TEST_SGLANG_TRIAL=/shared/robo-experiments/pair-812/areal/robot/robo_libero/smoke-1 \
python -m unittest discover -s tests -p test_native_sglang_gpu.py -v
```

测试对同一张红色图片运行初始版、第一版更新和初始版回切。两版各自释放并恢复显存后，答案和首个词元的前 12 个候选对数概率必须复现，回切后也要复现。两版间应有可检测的概率变化。若这一个提示没有区分度，需进一步检查其他输入和更新幅度。此项检查不能衡量任务成功率。

## 用 CPU 验证数值和策略发布

在已安装 AReaL 2.1.1、PyTorch、Transformers、PEFT 且能读取本地 Qwen3.5-4B 的训练环境中，从仓库根目录运行。最后一项会把完整 BF16 权重读到主存，建议单独运行。

```bash
export ROBOAREAL_TEST_PROCESSOR="$MODEL"
export CUDA_VISIBLE_DEVICES="" TORCH_COMPILE_DISABLE=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/tests${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest -v test_native_visual test_native_update
ROBOAREAL_TEST_CPU_MODEL=1 python -m unittest -v test_native_checkpoint_cpu
```

- [视觉位置](../tests/test_native_visual.py) 用小型 Qwen3.5 比较 AReaL 打包后的响应 logits 和原始多模态前向。此测试每个微批只有一次完整调用。对带图像的 Qwen3.5 请求，让模型按图像网格和模态标记计算三维位置。沿用线性文本位置会改变结果。
- [历史合并](../tests/test_native_prefixes.py) 校验响应边界、工具掩码、图像变化和版本。另用[真实 HTTP 代理](../tests/test_areal_proxy.py)和固定生成内容验证两次带图像的工具请求。双进程视觉 FSDP 测试比较合并前后每一步的梯度和权重，相对误差容限为 `1e-5`，绝对误差容限为 `1e-6`。
- [分片更新](../tests/test_native_update.py) 用两个 Gloo 进程、真实 FSDP2 和小型策略做两次 PPO 更新。各进程的调用数、令牌数不同，每步都用独立的逐局损失核对完整参数。单独重算和复用前向得到逐元素相同的权重。测试还向一个进程注入错误行为概率，核对两边的权重均未改变。
- [冻结输入](../tests/test_native_update.py) 将微型 Qwen3.5 的第一个解码层完全冻结，第二层安装 LoRA。用 AReaL 的 RPC 编解码器传递配置，两个 Gloo 进程每步分别处理 2 个和 3 个图像请求。请求少的一侧额外做一次权重为零的同步计算。复用前向并连续做两次 FSDP2 PPO 更新，启用和关闭冻结输入时的梯度与权重必须逐元素相同。
- [完整权重](../tests/test_native_checkpoint_cpu.py) 用同一张合成图像和三个单令牌回答，核对行为对数概率、优势计算、一次 LoRA 更新、梯度和策略归档摘要。单进程使用 CPU AdamW，绕过 GPU 初始化。单独重算、复用训练前向、复用前向并移除输入钩子三种模式独立加载 Qwen3.5-4B，优化器收到的梯度和导出的 LoRA 摘要必须完全相同。这个检查不涉及在线采样、学习曲线或吞吐测量。
