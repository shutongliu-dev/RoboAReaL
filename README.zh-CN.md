<h1 align="center">RoboAReaL</h1>

<p align="center">
  <strong>面向机器人智能体的分布式强化学习框架</strong><br>
  <a href="README.md">English</a> · <a href="#实测结果">实测结果</a> · <a href="#核心能力">核心能力</a> · <a href="#快速开始">快速开始</a> · <a href="#原生分布式训练">原生分布式训练</a> · <a href="#接入指南">接入指南</a>
</p>

**v0.1.0 Alpha · 研究预览版** · [版本标签](https://github.com/shutongliu-dev/RoboAReaL/tags) · [文档导航](docs/quickstart.md) · [Apache-2.0](LICENSE)

<img align="right" src=".github/assets/roboareal.svg" alt="机械臂抓取方块" width="140">

**保留智能体原有的规划流程和工具，用仿真结果训练背后的语言模型或视觉语言模型。** RoboAReaL 记录智能体每次看到了什么、生成了哪些指令、调用了哪些工具，以及任务最终是否成功，再把轨迹送给 [AReaL](https://github.com/areal-project/AReaL) 异步训练。

比如，机械臂已经抓住碗，下一步该直接抬起、调整抓姿，还是再看一眼？如果智能体和仿真器支持保存与恢复，就能从同一个抓姿尝试多种操作，省去每次从头接近和抓取的开销。模型思考时，仿真进程还能提前准备下一组场景。

<br clear="right">

## 实测结果

| 测量项 | 结果 | 实验条件 |
| --- | --- | --- |
| **仿真回放吞吐** | **3.33×**，473.33 秒 → 142.05 秒 | [LIBERO 的 732 次回放](docs/benchmarks.md#libero-replay)，使用 Fused 控制器 |
| **在线采样吞吐** | **2.04×**，5.46 → 11.16 局/秒 | [ManiSkill 与 Qwen3.5-9B](docs/benchmarks.md#maniskill)，8 局并发，推理请求从单副本改为双副本分担 |
| **训练耗时** | **缩短 18.8%**，101.7 秒 → 82.5 秒 | [ManiSkill 的 8 次 LoRA 更新](docs/benchmarks.md#maniskill)，与两次基线中更快的一次比较 |
| **LoRA 恢复文件** | **10.36 GB → 5.63 MB**，保存耗时中位数从 28.05 秒降至 7.68 秒 | [单张 H100，每次训练保存 3 次](docs/benchmarks.md#native-areal)。两次训练均在第 1 步后中断，恢复并完成第 3 步。 |
| **留出集成功数** | **32/68 → 42/68** 和 **41/68 → 42/68** | [LIBERO 移碗任务](docs/benchmarks.md#held-out-success)，Qwen3.5-4B 独立训练两次，每次更新 36 步 |

各行来自共享 H100 服务器上的不同实验。**3.33× 衡量的是仿真回放吞吐**，计时期间没有运行智能体推理或优化器。原生训练默认使用的 Integrated 配置在同批回放中达到 **3.29×**。达到同等成功率能节省多少训练时间，仍需端到端对照实验验证。

ManiSkill 的训练计时覆盖 8 次优化器更新，排除启动和最终评测。两次 LIBERO 训练的最终成绩相同，分别多成功了 10 例和 1 例。[查看测量方法和结果](docs/benchmarks.md)

## 核心能力

| 机器人训练中的难点 | RoboAReaL 如何处理 |
| --- | --- |
| **状态复用** · 重复执行同一段接近、抓取动作 | [保存完整决策状态](docs/simulation.md#try-branching-in-python)，包括控制器、智能体历史、工具和随机数状态。从已验证的工具调用边界分支，训练时屏蔽共享前缀。 |
| **并行调度** · 仿真、渲染和模型推理相互等待 | [常驻仿真进程](docs/simulation.md#workers)提前准备场景，按需渲染相机画面，[跨组调度](roboareal/execution.py)让其他组在工具运行时继续推进。 |
| **策略一致性** · 一局内多次请求模型，训练侧却在更新权重 | [每组固定一个策略版本](roboareal/rollout/pinned.py)，重试也使用同一版本。只对生成的回答计算损失，排除工具反馈，并拒绝过期样本组。 |
| **故障恢复** · 进程崩溃或评测中断 | [恢复兼容的仿真状态](docs/simulation.md#recovery)，从[训练检查点继续](docs/training.md#resume-a-run)，评测时[复用已完成的案例](docs/training.md#evaluation)。 |

没有检查点接口的智能体也可以从头运行一局。要从中途分支，智能体、仿真器和所有有状态的工具都需要能恢复到同一个决策点。

原生 LIBERO 训练复用 **AReaL 的资源调度、采样与训练控制器、FSDP 和 SGLang 服务**。RoboAReaL 负责机器人工作流、仿真复用、按局分配奖励，以及核对每条轨迹使用的策略权重。[原生分布式训练](docs/training.md#native-areal)

## 快速开始

用 Python 3.11–3.13 运行 CPU 示例，只需标准库。

```bash
git clone https://github.com/shutongliu-dev/RoboAReaL.git
cd RoboAReaL
python -m roboareal demo
```

看到 `"replay_matches": 3`，表示三条分支与独立重放的结果完全一致。复用接近和抓取动作后，总动作数从 **12 次降到 8 次**，奖励为 `[1, 0, 0]`。[用 Python 试试分支](docs/simulation.md#try-branching-in-python) · [安装命令行工具](docs/quickstart.md)

在 Bash 中预览一个更新 4 次的训练任务。这里的路径和卡号仅用于检查配置，命令不会加载权重、分配 GPU 或写入输出目录。

```bash
MODEL=. OUT=runs/preview TRAIN_GPU=0 POLICY_GPU=1 MANISKILL_PYTHON=python \
  python -m roboareal train --config configs/external-cube.json --dry-run
```

## 原生分布式训练

- **接入已有智能体** · 通过 [Python 或 YAML](docs/integration.md) 提供启动命令、任务和奖励函数。智能体保留原有工具，每局使用独立的 OpenAI 兼容接口。
- **本地训练** · [ManiSkill 示例](docs/training.md#local-training)介绍 vLLM、LoRA 训练和留出评测。
- **分布式训练** · 先在 Linux 上配置[原生 LIBERO 环境](docs/training.md#native-areal)。原生资源预览也需要 AReaL。以下命令以两张已分配的 GPU 为例，依次预览、启动和查看 Reference 与 Integrated 对照实验。

```bash
export EVAL_PYTHON=/path/to/vllm/bin/python
python -m recipes.libero.native_study runs/pair --gpus 0 1 --eval-python "$EVAL_PYTHON"
python -m recipes.libero.native_study runs/pair --gpus 0 1 --eval-python "$EVAL_PYTHON" --run
python -m recipes.libero.native_study runs/pair --status
```

可选[单卡](configs/cluster/libero-1gpu.yaml)、[双卡](configs/cluster/libero-2gpu.yaml)、[四卡](configs/cluster/libero-4gpu.yaml)或[六卡](configs/cluster/libero-6gpu.yaml)。两组在第 0、12、24、32 步评测相同的 68 个案例。[单张 H100 实测](docs/benchmarks.md#native-areal)覆盖采样与中断恢复，多卡扩展效率仍待验证。

## 接入指南

| 任务 | 入口 |
| --- | --- |
| 接入工具 | [REST 和 MCP](docs/integration.md#rest-and-mcp) · [脚本智能体、Qwen Code 和 Uni-Robot-Agent](examples/blackbox_agent/README.md) |
| 运行仿真 | [CPU 上的 ManiSkill](docs/simulation.md#maniskill) · [LIBERO 回放](docs/simulation.md#libero-replay) · [Isaac Lab / RoboTwin](docs/simulation.md#isaac-lab-and-robotwin) |
| 检查训练 | [时间线](docs/training.md#profiling) · [评测](docs/training.md#evaluation) · [检查点](docs/training.md#checkpoints) |
| 扩展框架 | [开发指南](docs/development.md) · [参与贡献](.github/CONTRIBUTING.md) · [安全反馈](.github/SECURITY.md) |
