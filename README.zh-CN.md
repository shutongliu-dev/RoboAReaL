<h1 align="center">RoboAReaL</h1>

<p align="center">
  <strong>面向机器人智能体的分布式强化学习框架</strong><br>
  <a href="README.md">English</a> · <a href="#实测结果">实测结果</a> · <a href="#核心能力">核心能力</a> · <a href="#快速开始">快速开始</a> · <a href="#原生分布式训练">原生分布式训练</a> · <a href="#接入指南">接入指南</a>
</p>

**v0.1.0 Alpha · 研究预览版** · [体验 CPU 示例](#快速开始) · [安装与支持范围](docs/guides/alpha.md) · [更新记录](CHANGELOG.md) · [文档导航](docs/README.md) · [Apache-2.0](LICENSE)

<img align="right" src="docs/assets/roboareal.svg" alt="机械臂抓取方块" width="140">

**保留智能体原有的规划流程和工具，用仿真结果训练背后的语言模型或视觉语言模型。** RoboAReaL 记录智能体每次看到了什么、生成了哪些指令、调用了哪些工具，以及任务最终是否成功，再把轨迹送给 [AReaL](https://github.com/areal-project/AReaL) 异步训练。

比如，机械臂已经抓住碗，下一步该直接抬起、调整抓姿，还是再看一眼？如果智能体和仿真器支持保存与恢复，就能从同一个抓姿尝试多种操作，省去每次从头接近和抓取的开销。模型思考时，仿真进程还能提前准备下一组场景。

<br clear="right">

## 实测结果

| 测量项 | 结果 | 实验条件 |
| --- | --- | --- |
| **仿真回放吞吐** | **3.33×**，473.33 秒 → 142.05 秒 | [LIBERO 的 732 次回放](docs/benchmarks/libero-replay.md)，使用 Fused 控制器 |
| **在线采样吞吐** | **2.04×**，5.46 → 11.16 局/秒 | [ManiSkill 与 Qwen3.5-9B](docs/benchmarks/runtime-systems.md)，8 局并发，推理请求从单副本改为双副本分担 |
| **训练耗时** | **缩短 18.8%**，101.7 秒 → 82.5 秒 | [ManiSkill 的 8 次 LoRA 更新](docs/benchmarks/runtime-systems.md#training-and-idle-time)，与两次基线中更快的一次比较 |
| **LoRA 恢复文件** | **10.36 GB → 5.63 MB**，保存耗时中位数从 28.05 秒降至 7.68 秒 | [单张 H100，每次训练保存 3 次](docs/benchmarks/native.md#checkpoints)。两次训练均在第 1 步后中断，恢复并完成第 3 步。 |
| **留出集成功数** | **32/68 → 42/68** 和 **41/68 → 42/68** | [LIBERO 移碗任务](docs/benchmarks/libero-training.md)，Qwen3.5-4B 独立训练两次，每次更新 36 步 |

各行来自共享 H100 服务器上的不同实验。**3.33× 衡量的是仿真回放吞吐**，计时期间没有运行智能体推理或优化器。原生训练默认使用的 Integrated 配置在同批回放中达到 **3.29×**。达到同等成功率能节省多少训练时间，仍需端到端对照实验验证。

<details>
<summary><strong>仿真回放为什么变快？动作和观测还一致吗？</strong></summary>

两份训练日志分别记录了 180 局和 186 局操作，来自 Uni-Robot-Agent 和 Qwen Code。每个配置在每份日志上回放两遍，第二遍倒序测试各配置。六种配置共 24 次本地测试，各决策点的双相机图像、最终物理状态和任务结果都与基线一致。

| 代表配置 | 执行方式 | 732 次回放耗时 ↓ | 局/秒 ↑ | 相对基线 |
| --- | --- | ---: | ---: | ---: |
| Reference | 原始 Panda 步进与双相机渲染 | 473.33 秒 | 1.55 | 1.00× |
| Combined | 原生物理步进、按需渲染、状态转移复用 | 174.68 秒 | 4.19 | 2.71× |
| Fused | 进一步将执行器和 Panda 反馈控制计算放入编译后的原生代码 | **142.05 秒** | **5.15** | **3.33×** |
| Integrated | 进一步跨视角复用状态转移，合并仿真进程返回的数据 | 143.70 秒 | 5.09 | **3.29×** |

吞吐按总局数除以总耗时计算。把进程启动和预热也算进去，Fused 为 **3.08×**。第一份日志中 Fused 更快，第二份中 Integrated 更快，两者合计仅差 1.65 秒。

[回放方法与原始数据](docs/benchmarks/libero-replay.md#local-replay) · [逐步力矩校验](docs/benchmarks/libero-replay.md#panda-feedback) · [复现实验](docs/simulation/simulation-execution.md#build-and-compare)

</details>

<details>
<summary><strong>在线采样、训练耗时和成功率分别说明了什么？</strong></summary>

- **在线采样**。PushCube 和 PullCube 共计时 512 局，动作和任务结果一致。共享服务器的负载波动会影响 2.04× 这个比值。两个推理副本始终驻留显存。8 局并发时，双副本分担请求使各轮 p95 延迟的平均值从 2.06 秒降到 0.91 秒。并发升到 16 后，吞吐反而降至 10.37 局/秒，p95 升至 2.07 秒。[原始记录](docs/evidence/maniskill/systems.json)
- **故障恢复**。主动终止一个仿真进程后，替代进程从原决策点恢复并完成了同一局，含启动和回放共 **19.11 秒**。图像摘要、工具选择和结果均一致。[故障注入测试](docs/benchmarks/runtime-systems.md#qwen35-9b-and-maniskill-scaling)
- **训练耗时**。单推理服务下，两次基线分别用了 150.0 和 101.7 秒。优化组同时启用场景预取、最多四组并发、二进制传输、画面复用和处理器缓存。三次留出评测均为 4/8，计时不含服务启动和最终评测。[训练计时](docs/benchmarks/runtime-systems.md#training-and-idle-time)
- **任务成功率**。移碗任务从演示中途开始。两个智能体各在 34 个未参与训练的初始场景上尝试一次。两次训练分别多成功了 10 例和 1 例，首轮的提升幅度没有在第二轮复现。[分智能体成绩和置信区间](docs/benchmarks/libero-training.md#training-and-held-out-cases)

</details>

## 核心能力

| 机器人训练中的难点 | RoboAReaL 如何处理 |
| --- | --- |
| **状态复用** · 重复执行同一段接近、抓取动作 | [保存完整决策状态](docs/simulation/physical-state.md)，包括控制器、智能体历史、工具和随机数状态。从已验证的工具调用边界分支，训练时屏蔽共享前缀。 |
| **并行调度** · 仿真、渲染和模型推理相互等待 | [常驻仿真进程](docs/simulation/simulator-workers.md)提前准备场景，按需渲染相机画面，[跨组调度](roboareal/execution.py)让其他组在工具运行时继续推进。 |
| **策略一致性** · 一局内多次请求模型，训练侧却在更新权重 | [每组固定一个策略版本](roboareal/rollout/pinned.py)，重试也使用同一版本。只对生成的回答计算损失，排除工具反馈，并拒绝过期样本组。 |
| **故障恢复** · 进程崩溃或评测中断 | [恢复兼容的仿真状态](docs/simulation/simulator-workers.md)，从[训练检查点](docs/training/checkpoints.md)继续，评测时[复用已完成的案例](docs/training/evaluation.md#recover-an-interrupted-panel)。 |

没有检查点接口的智能体也可以从头运行一局。要从中途分支，智能体、仿真器和所有有状态的工具都需要能恢复到同一个决策点。

原生 LIBERO 训练复用 **AReaL 的资源调度、采样与训练控制器、FSDP 和 SGLang 服务**。RoboAReaL 负责机器人工作流、仿真复用、按局分配奖励，以及核对每条轨迹使用的策略权重。[原生分布式训练](docs/training/native-areal-cluster.md)

## 快速开始

用 CPython 3.11–3.13 体验 CPU 示例，无需 GPU、模型、API 密钥或仿真器。安装脚本新建 `.venv-alpha`、校验依赖哈希，再从仓库外运行已安装的命令。

```bash
git clone https://github.com/shutongliu-dev/RoboAReaL.git
cd RoboAReaL
python scripts/install_alpha.py
```

看到 `replay_matches` 为 3 即表示三条分支都与从头重放的结果一致。机械臂共享接近和抓取步骤后，执行动作从 **12 次减少到 8 次**，三条分支的奖励分别为 `[1, 0, 0]`。这是用脚本演示状态复用与奖励分配的例子，不加载模型，也不更新权重。

已有源码时，执行 `python -S -m roboareal.cli demo` 即可离线体验。Docker、离线安装与 GPU 环境见 [Alpha 指南](docs/guides/alpha.md)。

开发时，在单独激活的环境中从仓库根目录执行以下命令。核心包没有第三方运行时依赖。示例、仿真配方和实验记录随源码提供。

```bash
python -m pip install -e .
roboareal --help
python -S docs/evidence/replay/verify.py
python -S docs/evidence/native/verify.py
```

最后两条命令只用 Python 标准库即可离线核验归档数据。第一条分别输出两份日志（`recorded-60` 和 `recorded-62`）的回放吞吐。第二条核对留出诊断案例和实际参与训练的局数，并把失败那次启动的耗时计入[恢复后的训练吞吐](docs/benchmarks/native.md#recovering-a-timed-out-publication)。

<details>
<summary><strong>在本机试一下状态复用</strong></summary>

为同一个物理状态保存两份不同的智能体历史。固定其中一个分支后，清理操作会保留它和父状态，释放另一个分支。

```python
from tempfile import TemporaryDirectory
from roboareal.states import StateStore

with TemporaryDirectory() as root:
    states = StateStore(root, dedup=True)
    scene = dict(contract="demo-v1", physical={"qpos": [0.2]}, tools={}, rng={})
    start = states.save(**scene, node="ready", context=[])
    left = states.save(**scene, node="plan", context=["left"], parent=start)
    right = states.save(**scene, node="plan", context=["right"], parent=start)
    with states.pin(left):
        states.collect(retain=[])
        assert states.load(left)["parent"] == start
        assert not states.path(right).exists()
```

</details>

## 运行仿真

[LIBERO 指南](docs/simulation/simulation-execution.md)介绍如何构建原生扩展并在同一套资产上对比原始控制器。也可以先在 Linux 上用 CPU 跑 ManiSkill。将 `MANISKILL_PYTHON` 指向已配置 ManiSkill、SAPIEN、PyTorch、Pillow 和任务资产的环境。

```bash
export MANISKILL_PYTHON=/path/to/maniskill/bin/python
python -m recipes.rua.benchmark --cpu-workers 2 \
  --maniskill-python "$MANISKILL_PYTHON" --warmup --seeds 2 --branches 4 \
  --output runs/cpu-demo
python -m recipes.rua.report runs/cpu-demo
```

示例用脚本策略比较状态恢复与完整回放的结果。每次运行使用新目录，在 `summary.json` 查看耗时，在 `certification.json` 查看一致性检查。[带视觉输入的 GPU 实验](docs/benchmarks/runtime-systems.md#reproduce)

## 原生分布式训练

已有智能体可以通过 [Python 或 YAML](docs/guides/quickstart.md#use-an-existing-command) 提供启动命令、任务和奖励函数。每局获得独立工作目录和兼容 OpenAI 接口的模型地址。

- **首次训练**可从 [ManiSkill 四步示例](docs/guides/quickstart.md#run-a-real-training-job)开始。本地 `roboareal train` 使用 vLLM，支持 [LoRA 和全参数训练](docs/training/parameterization-and-weight-sync.md)。
- **LIBERO 配对实验**使用原生 `roboareal cluster`、Qwen3.5-4B、FSDP LoRA 和 SGLang，评测使用 vLLM。

先按[环境与智能体配置指南](docs/training/native-areal-cluster.md#一条命令完成配对实验)完成安装，用 `nvidia-smi` 查看分配给自己的 GPU 编号。[单卡](configs/cluster/libero-1gpu.yaml)时，AReaL 让 FSDP 训练和 SGLang 采样轮流使用同一张卡。[2 卡](configs/cluster/libero-2gpu.yaml)、[4 卡](configs/cluster/libero-4gpu.yaml)和 [6 卡](configs/cluster/libero-6gpu.yaml)配置分别为训练和采样分配独立 GPU。六卡时两张卡训练、四张卡采样。

若只分到了 1 号卡，把下面两条命令中的 `--gpus 0 1 2 3 4 5` 都改为 `--gpus 1`。更换 GPU 配置时使用新的实验目录。若评测环境独立，添加 `--eval-python /path/to/vllm/bin/python`。

```bash
# 只检查依赖、GPU 占用和实验配置
python -m recipes.libero.native_study runs/pair-812 --gpus 0 1 2 3 4 5

# 在同一组 GPU 上开始或继续实验
python -m recipes.libero.native_study runs/pair-812 --gpus 0 1 2 3 4 5 --run

# 在另一个终端查看已发布的更新和通过校验的评测案例数
python -m recipes.libero.native_study runs/pair-812 --status

# 离线复核实验结果
python -m recipes.libero.native_study runs/pair-812 --report
```

程序在启动前检查 GPU 占用。先跑三次更新，确认训练用到了新策略采集的样本。通过小规模评测后，再依次训练 Reference 和 Integrated。每组 **32 次更新，每次 24 局**，在第 **0、12、24、32 步**评测同样的 **68 个案例**。[实验报告](docs/training/native-areal-cluster.md#采样和训练报告)包含每小时更新数、每次更新消耗的 GPU 小时、策略滞后和达到同一成功率所需的时间。

**单卡实测**　在[一张 H100 上，每次更新训练 24 局](docs/benchmarks/native.md#eight-groups-per-update)。原生 AReaL 采样 147 局 LIBERO，筛出组内奖励有差异的 72 局用于训练，其中 Qwen Code 贡献 33 局，Uni-Robot-Agent 贡献 39 局。连续 3 次 LoRA 更新都使用了最新策略。Integrated 仿真器复用了 9,784 个已记录控制步中的 6,382 个。独立的[推理回归测试](tests/test_native_sglang_gpu.py)还确认了显存释放再恢复后模型输出概率保持一致。

**发布超时后的恢复**　在[另一轮 Reference 训练](docs/benchmarks/native.md#recovering-a-timed-out-publication)中，第 17 次权重发布超时。AReaL 从第 16 版恢复，重新采样、训练并成功发布。两份同编号的适配器可通过权重摘要区分。报告保留失败耗时，只统计成功发布的更新。前 17 次有效更新中的 136 组均使用最新策略。

想知道相同 GPU 预算下哪一组效果更好，可以用[固定预算对照](docs/training/native-areal-cluster.md#同一训练预算能拿到什么策略)，比较各组在预算内最后发布且有评测结果的检查点。

六卡方案已通过软件预检。CPU 测试覆盖[双进程更新](tests/test_native_update.py)。多卡训练效率和 [128 卡资源方案](docs/training/native-areal-cluster.md#部署与运行)仍待实测。

## 接入指南

| 目标 | 入口 |
| --- | --- |
| 接入已有智能体 | [最小示例](examples/blackbox_agent/minimal_agent.py) · [Qwen Code 和 Uni-Robot-Agent](examples/blackbox_agent/README.md) · [REST 和 MCP](docs/guides/integration-guide.md) |
| 接入仿真器或学习型工具 | [环境协议](roboareal/interfaces.py) · [状态迁移](docs/simulation/physical-state.md) · [OpenPI π0.5](recipes/rua/pi05.py) |
| 扩展采样后端 | [开发指南](docs/guides/developer-guide.md) · [AReaL 工作流](roboareal/backends/areal.py) · [按组采样](recipes/rua/learning.py) |
| 分析和恢复实验 | [性能分析](docs/training/profiling.md) · [检查点](docs/training/checkpoints.md) · [仿真恢复](docs/simulation/simulator-recovery.md) · [评测](docs/training/evaluation.md) |

[全部文档](docs/README.md) · [本地训练环境](docs/guides/standalone.md) · [仿真加速](docs/simulation/simulation-execution.md) · [实验复核](docs/README.md#benchmarks)
