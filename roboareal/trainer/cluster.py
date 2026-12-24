"""Launch one stock AReaL controller for the entire job, outside torchrun."""

import json
import secrets
from pathlib import Path

from roboareal.cli import load_job
from roboareal.rollout.cluster import validate_robot

WORKFLOW = "roboareal.rollout.cluster.RobotAgent"


def plan(config, robot):
    from areal.api.alloc_mode import ModelAllocation
    from areal.utils.environ import is_single_controller

    if not is_single_controller():
        raise ValueError("Unset AREAL_SPMD_MODE and launch one AReaL controller")
    validate_robot(robot)
    scheduler = config.scheduler.type
    nodes, width = config.cluster.n_nodes, config.cluster.n_gpus_per_node
    if scheduler not in ("ray", "slurm", "local") or min(nodes, width) < 1:
        raise ValueError("Specify a local, ray or slurm scheduler and a positive cluster size")
    if nodes > 1 and scheduler == "local":
        raise ValueError("Use Ray or Slurm for multiple nodes")
    if not Path(config.cluster.fileroot).is_absolute():
        raise ValueError("Use an absolute cluster.fileroot shared across the job")
    if config.allocation_mode or any((config.critic, config.teacher, config.mopd, config.ref, config.valid_dataset)):
        raise ValueError("Use actor and rollout backends only for this reference-free robot GRPO entry point")
    actor, rollout = config.actor, config.rollout
    if actor.kl_ctl or actor.optimizer is None:
        raise ValueError("Robot GRPO requires kl_ctl=0 and a trainable actor")
    if actor._version != "v1" or rollout._version != "v1" or not rollout.agent or rollout.agent.mode != "inline":
        raise ValueError("RobotAgent requires the AReaL v1 inline proxy workflow")
    if rollout.agent.agent_cls_path != WORKFLOW:
        raise ValueError(f"Set rollout.agent.agent_cls_path to {WORKFLOW}")
    if rollout.max_head_offpolicyness < 0 or not config.gconfig.drop_incomplete_group:
        raise ValueError("Require a nonnegative policy lag and complete rollout groups")
    if rollout.agent.export_style != "individual" or rollout.agent.turn_discount != 1:
        raise ValueError("Use individual interaction export and turn_discount=1 for terminal robot rewards")
    if any(role.scheduling_strategy.type != "separation" for role in (actor, rollout)):
        raise ValueError("This capacity check requires separate training and rollout allocations")
    train = ModelAllocation.from_str(actor.backend, name="actor")
    serve = ModelAllocation.from_str(rollout.backend, name="rollout")
    if train.backend not in ("fsdp", "megatron"):
        raise ValueError("Expected an FSDP or Megatron actor")
    if train.backend == "megatron" and actor.use_lora:
        raise ValueError("AReaL 2.1.1 requires FSDP for LoRA with SGLang")
    # areal.experimental.openai.client._validate_multimodal_agent_backend
    if serve.backend != "sglang" or not config.sglang.enable_multimodal:
        raise ValueError("AReaL 2.1.1 trainable multimodal agents require SGLang with multimodal enabled")
    if config.sglang.model_path != actor.path:
        raise ValueError("Use the same base model on the actor and SGLang workers")
    used = train.parallel.world_size + serve.parallel.world_size
    if used > nodes * width:
        raise ValueError(f"Requested {used} GPUs but cluster capacity is {nodes * width}")
    batch, group = config.train_dataset.batch_size, config.gconfig.n_samples
    if group < 2 or batch < 1 or batch != rollout.consumer_batch_size or robot["groups_per_epoch"] < batch:
        raise ValueError("Require at least two samples per task and matching, nonempty group batches")
    if batch * group < train.parallel.dp_size:
        raise ValueError("Provide at least one sample per actor data-parallel rank")
    if actor.use_lora != rollout.use_lora or (actor.use_lora and (
        not rollout.lora_name or rollout.lora_name != config.gconfig.lora_name
    )):
        raise ValueError("Match LoRA settings and provide gconfig.lora_name")
    if actor.use_lora and (
        not config.sglang.enable_lora or (config.sglang.max_lora_rank or 0) < actor.lora_rank
    ):
        raise ValueError("Enable SGLang LoRA with enough rank for the actor")
    if actor.use_lora and actor.weight_update_mode != "disk":
        raise ValueError("Use AReaL disk publication for LoRA")
    return dict(scheduler=scheduler, nodes=nodes, gpus_per_node=width, allocated_gpus=used,
                actor=actor.backend, actor_gpus=train.parallel.world_size, rollout=rollout.backend,
                rollout_gpus=serve.parallel.world_size, groups_per_batch=batch, samples_per_group=group,
                samples_per_batch=batch * group, max_lag=rollout.max_head_offpolicyness,
                weight_update_mode=actor.weight_update_mode, workflow=WORKFLOW)


def train(config, robot):
    from areal import PPOTrainer
    from areal.infra.utils.http import DEFAULT_ADMIN_API_KEY
    from datasets import Dataset

    from .sglang import server_config

    config.sglang = server_config(config.sglang)
    # One shared credential per launch, before AReaL forks the proxy workers.
    agent = config.rollout.agent
    if not agent.admin_api_key or agent.admin_api_key == DEFAULT_ADMIN_API_KEY:
        agent.admin_api_key = secrets.token_urlsafe(32)
    dataset = Dataset.from_dict({"robot_group": range(robot["groups_per_epoch"])})
    root = Path(config.cluster.fileroot) / "robot" / config.experiment_name / config.trial_name
    kwargs = dict(robot=robot, output=str(root), model_name=config.rollout.model)
    with PPOTrainer(config, train_dataset=dataset) as trainer:
        trainer.train(workflow=WORKFLOW, workflow_kwargs=kwargs)


def launch(argv, *, dry_run=False):
    from areal.api.cli_args import GRPOConfig, load_expr_config, parse_cli_args, to_structured_cfg
    from omegaconf import OmegaConf

    if dry_run:
        raw, path = parse_cli_args(argv)
        config = OmegaConf.to_object(to_structured_cfg(raw, GRPOConfig))
    else:
        config, path = load_expr_config(argv, GRPOConfig)
    robot = load_job(Path(path).parent / config.train_dataset.path)
    resolved = plan(config, robot)
    print(json.dumps(resolved, indent=2), flush=True)
    if not dry_run:
        train(config, robot)
