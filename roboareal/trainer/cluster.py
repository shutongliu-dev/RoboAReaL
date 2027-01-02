"""Launch a single native AReaL controller for the entire job, outside torchrun."""

import json
import os
import secrets
from pathlib import Path

from roboareal.backends.journal import RunJournal
from roboareal.cli import _expand, load_job
from roboareal.rollout.cluster import validate_robot
from roboareal.rollout.ledger import Ledger, launch_name, role_path
from roboareal.rollout.trial import check_trial, claim_trial, supersede_adapters, trial_record

WORKFLOW = "roboareal.rollout.cluster.RobotAgent"
PINNED = "roboareal.rollout.pinned.PinnedRobotWorkflow"


def load_robot(path):
    """Resolve the exact simulator/caching arm used by the single-host study."""
    robot = load_job(path)
    if "libero_arm" not in robot:
        return robot
    from recipes.libero.execution_study import job_templates

    if "options" in robot:
        raise ValueError("Select a LIBERO arm or custom options, not both")
    jobs = job_templates()
    arm = robot["libero_arm"]
    if arm not in jobs:
        raise ValueError(f"Unknown LIBERO arm {arm}")
    options = jobs[arm]["options"]
    keys = (
        "adapter",
        "adapter_options",
        "workers_per_gpu",
        "resources",
        "reset_cache_bytes",
        "reset_cache_images",
        "transition_cache_bytes",
        "transition_options",
    )
    robot["options"] = _expand({k: options[k] for k in keys if k in options})
    stop = robot.pop("stop_ura_on_terminal", False)
    if type(stop) is not bool:
        raise ValueError("stop_ura_on_terminal must be a boolean")
    adapter = robot["options"]["adapter_options"]
    adapter["stop_ura_on_terminal"] = stop
    if "agents" in robot:
        agents = robot.pop("agents")
        if not isinstance(agents, list) or not agents or any(a not in ("ura", "qwen-code") for a in agents):
            raise ValueError("Select LIBERO agents from ura and qwen-code")
        adapter["agents"] = agents
    return robot


def libero_settings(config, robot):
    from recipes.libero.execution_study import job_templates
    from roboareal.inference.areal_proxy import check_robot_sampling

    template = job_templates()[robot["libero_arm"]]
    lora = template["parameterization"]["lora"]
    actor, serving = config.actor, config.sglang
    check_robot_sampling(config.gconfig)
    context = config.rollout.agent.engine_max_tokens
    if (
        actor.temperature != 1
        or actor.max_new_tokens != config.gconfig.max_new_tokens
        or not context
        or not 0 < config.gconfig.max_new_tokens < context
    ):
        raise ValueError("Match actor and rollout generation limits within the logical context window")
    # SGLang 0.5.10 rejects prompt + completion >= context_length. Its TP
    # worker also caps the request at context_length - 1 and rejects prompts
    # at or above that cap minus five. The longest legal prompt has one
    # token left to generate. Keep all of it, even when generation resumes.
    if serving.context_length is None or serving.context_length < context + 6:
        raise ValueError("Set sglang.context_length at least 6 tokens above rollout.agent.engine_max_tokens")
    if (
        not actor.use_lora
        or actor.lora_rank != lora["rank"]
        or actor.lora_alpha != lora["alpha"]
        or list(actor.target_modules) != lora["target_modules"]
    ):
        raise ValueError("Match the LIBERO LoRA rank, alpha and projection suffixes")
    if (
        actor.loss_aggregation != "token_mean"
        or actor.ppo_n_minibatches != 1
        or actor.reward_norm
        or actor.adv_norm
        or config.gconfig.reward_normalization
        or not actor.recompute_logprob
        or not actor.use_decoupled_loss
    ):
        raise ValueError("RobotActor needs raw group rewards, token_mean and one decoupled PPO minibatch")
    if not actor.should_compute_prox_logp() and not actor.disable_dropout:
        raise ValueError("Checking probabilities in the training forward requires actor.disable_dropout=true")
    if getattr(actor, "frozen_inputs", False) and (
        not actor.gradient_checkpointing or actor.peft_type != "lora"
    ):
        raise ValueError("Frozen inputs require LoRA and actor.gradient_checkpointing=true")
    if config.dynamic_bs:
        raise ValueError(
            "Use fixed batches of robot groups so that every update sees the same number of episodes"
        )
    if config.rollout.agent.chat_template_type != "hf":
        raise ValueError("Use independent HF responses to exclude post-terminal calls")
    pack_prefix_calls = getattr(actor, "pack_prefix_calls", False)
    # AReaL ranks M2PO errors within each microbatch. Combining responses
    # would change which tokens receive a gradient.
    if pack_prefix_calls and actor.m2_threshold is not None:
        raise ValueError(
            "Prefix packing requires actor.m2_threshold=null because M2PO filters per microbatch"
        )
    if pack_prefix_calls and (
        not actor.disable_dropout
        or actor.importance_sampling_level != "token"
        or (actor.rejection_sampling is not None and actor.rejection_sampling.level != "token")
    ):
        raise ValueError("Prefix packing requires disabled dropout and token-level weighting and rejection")
    if actor.enable_tree_training or actor.mb_spec.granularity != 1 or actor.mb_spec.n_mbs_divisor != 1:
        raise ValueError("Use one independent call per microbatch with response projection")
    if config.rollout.max_head_offpolicyness + 2 > serving.max_loaded_loras:
        raise ValueError("Insufficient SGLang LoRA slots for the publication window")
    opts = robot["options"]
    return dict(
        arm=robot["libero_arm"],
        execution=opts["adapter_options"].get("execution", {}),
        stop_ura_on_terminal=opts["adapter_options"].get("stop_ura_on_terminal", False),
        reset_images=opts.get("reset_cache_images", False),
        prefetch=robot.get("prefetch", False),
        transition_cache_bytes=opts.get("transition_cache_bytes", 0),
        lora_layers=lora["layers"],
        response_logits=True,
        pinned=True,
        frozen_inputs=getattr(actor, "frozen_inputs", False),
        prox_logp_method=actor.prox_logp_method,
        pack_prefix_calls=pack_prefix_calls,
        cuda_graph=not serving.disable_cuda_graph,
        engine_max_tokens=context,
        sglang_context_length=serving.context_length,
    )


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
    if config.allocation_mode or any(
        (config.critic, config.teacher, config.mopd, config.ref, config.valid_dataset)
    ):
        raise ValueError("Use actor and rollout backends only for this reference-free robot GRPO entry point")
    actor, rollout = config.actor, config.rollout
    if getattr(actor, "frozen_inputs", False) and "libero_arm" not in robot:
        raise ValueError("Frozen inputs require the pinned LIBERO RobotActor")
    if getattr(actor, "pack_prefix_calls", False) and "libero_arm" not in robot:
        raise ValueError("Prefix packing requires the pinned LIBERO RobotActor")
    if actor.kl_ctl or actor.optimizer is None:
        raise ValueError("Robot GRPO requires kl_ctl=0 and a trainable actor")
    if (
        actor._version != "v1"
        or rollout._version != "v1"
        or not rollout.agent
        or rollout.agent.mode != "inline"
    ):
        raise ValueError("RobotAgent requires the AReaL v1 inline proxy workflow")
    if rollout.agent.agent_cls_path != WORKFLOW:
        raise ValueError(f"Set rollout.agent.agent_cls_path to {WORKFLOW}")
    if rollout.max_head_offpolicyness < 0 or not config.gconfig.drop_incomplete_group:
        raise ValueError("Require a nonnegative policy lag and complete rollout groups")
    if rollout.agent.export_style != "individual" or rollout.agent.turn_discount != 1:
        raise ValueError("Use individual interaction export and turn_discount=1 for terminal robot rewards")
    if rollout.agent.prm is not None and rollout.agent.prm.enabled:
        raise ValueError("Robot GRPO uses terminal rewards only. Set rollout.agent.prm.enabled=false")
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
    placement = rollout.scheduling_strategy
    if actor.scheduling_strategy.type != "separation" or placement.type != "separation":
        if not (
            scheduler == "local"
            and nodes == width == 1
            and used == 2
            and "libero_arm" in robot
            and train.backend == "fsdp"
            and actor.scheduling_strategy.type == "separation"
            and placement.type == "colocation"
            and placement.target == "actor"
            and placement.fork
        ):
            raise ValueError(
                "Use separate allocations or the one-GPU LIBERO profile with a forked rollout worker"
            )
        if not (
            config.enable_offload
            and config.sglang.enable_memory_saver
            and rollout.max_head_offpolicyness == 0
        ):
            raise ValueError("One-GPU LIBERO requires actor offload, SGLang memory saver and zero policy lag")
        used = 1
    if used > nodes * width:
        raise ValueError(f"Requested {used} GPUs but cluster capacity is {nodes * width}")
    batch, group = config.train_dataset.batch_size, config.gconfig.n_samples
    if group < 2 or batch < 1 or batch != rollout.consumer_batch_size or robot["groups_per_epoch"] < batch:
        raise ValueError("Require at least two samples per task and matching, nonempty group batches")
    # AReaL dispatches whole prompt groups, not individual samples, to DP heads.
    if batch < train.parallel.dp_size:
        raise ValueError("Provide at least one group per actor data-parallel rank")
    if actor.use_lora != rollout.use_lora or (
        actor.use_lora and (not rollout.lora_name or rollout.lora_name != config.gconfig.lora_name)
    ):
        raise ValueError("Match LoRA settings and provide gconfig.lora_name")
    if actor.use_lora and (
        not config.sglang.enable_lora or (config.sglang.max_lora_rank or 0) < actor.lora_rank
    ):
        raise ValueError("Enable SGLang LoRA with enough rank for the actor")
    if actor.use_lora and actor.weight_update_mode != "disk":
        raise ValueError("Use AReaL disk publication for LoRA")
    if recovering(config) and not any(
        (config.recover.freq_steps, config.recover.freq_epochs, config.recover.freq_secs)
    ):
        raise ValueError("Recovery has no checkpoint schedule. Set recover.freq_steps, for example to 1")
    settings = {}
    if "libero_arm" in robot:
        if train.parallel.world_size != train.parallel.dp_size:
            raise ValueError("Response-only projection requires pure FSDP data parallelism")
        settings = libero_settings(config, robot)
    return dict(
        scheduler=scheduler,
        nodes=nodes,
        gpus_per_node=width,
        allocated_gpus=used,
        actor=actor.backend,
        actor_gpus=train.parallel.world_size,
        rollout=rollout.backend,
        rollout_gpus=serve.parallel.world_size,
        groups_per_batch=batch,
        samples_per_group=group,
        samples_per_batch=batch * group,
        max_lag=rollout.max_head_offpolicyness,
        weight_update_mode=actor.weight_update_mode,
        workflow=PINNED if settings else WORKFLOW,
        optimizations=settings,
    )


def check_local_devices(required):
    """Prevent LocalScheduler from wrapping around onto an already assigned GPU."""
    import torch

    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if mask is not None:
        ids = [item.strip() for item in mask.split(",")]
        if not all(item.isdecimal() for item in ids) or len(set(map(int, ids))) != len(ids):
            raise ValueError("Local AReaL requires unique numeric GPU IDs in CUDA_VISIBLE_DEVICES")
    visible = torch.cuda.device_count()
    if visible < required:
        raise ValueError(f"Local job requires {required} GPUs but CUDA sees {visible}")


def trial_root(config):
    return Path(config.cluster.fileroot) / "robot" / config.experiment_name / config.trial_name


def recovering(config):
    return config.recover.mode not in ("disabled", "off")


def preflight(config, robot):
    """Problems on this host only. Remote workers can have a different filesystem."""
    if "libero_arm" not in robot:
        return []
    from recipes.libero.preflight import inspect_host

    problems = inspect_host(robot["options"]["adapter_options"])
    if config.enable_offload:
        from recipes.libero.native_runtime import check_offload

        try:
            check_offload()
        except (ImportError, RuntimeError) as exc:
            problems.append(f"Training offload needs torch_memory_saver and its preload library: {exc}")
    return problems


def train(config, robot):
    """Own the trial for one controller launch and leave a terminal event if possible."""
    root = trial_root(config)
    # server_config and the LoRA layer selection below rewrite the parsed config.
    resolved = plan(config, robot)
    record = trial_record(config, robot, resolved)
    root.mkdir(parents=True, exist_ok=True)
    with RunJournal(root).lock():
        restarted = claim_trial(root, record, resume=recovering(config))
        name = launch_name()
        ledger = Ledger(
            role_path(root, "controller", name),
            "controller",
            durable=True,
            accounting="libero_arm" in robot,
            restarted=restarted,
            **record["deployment"],
            groups_per_batch=resolved["groups_per_batch"],
            samples_per_group=resolved["samples_per_group"],
            max_lag=resolved["max_lag"],
            source_sha256=record["source_sha256"],
        )
        try:
            _train(config, robot, root, ledger, role_path(root, "learner", name))
        except BaseException as error:
            ledger.append("finished", status="failed", error=type(error).__name__)
            raise
        else:
            ledger.append("finished", status="completed")
        finally:
            ledger.close()


def _configure_ray_workers(config):
    if config.scheduler.type != "ray":
        return
    # Under srun, every child of a Ray node inherits the same Slurm task ID.
    # AReaL 2.1.1 would use it instead of Ray's explicit --worker-index.
    for role in (config.actor, config.rollout):
        for spec in role.scheduling_spec:
            if spec.cmd in ("python3 -m areal.infra.rpc.rpc_server", "python -m areal.infra.rpc.rpc_server"):
                spec.cmd = f"env -u SLURM_PROCID {spec.cmd}"


def _train(config, robot, root, ledger, learner_path):
    from areal import PPOTrainer
    from areal.infra.utils.http import DEFAULT_ADMIN_API_KEY
    from datasets import Dataset

    from .sglang import configure_server

    _configure_ray_workers(config)
    configure_server(config)
    # One shared credential per launch, before AReaL forks the proxy workers.
    agent = config.rollout.agent
    if not agent.admin_api_key or agent.admin_api_key == DEFAULT_ADMIN_API_KEY:
        agent.admin_api_key = secrets.token_urlsafe(32)
    dataset = Dataset.from_dict({"robot_group": range(robot["groups_per_epoch"])})
    kwargs = dict(robot=robot, output=str(root), model_name=config.rollout.model)
    trainer_cls, workflow, extra, owned = PPOTrainer, WORKFLOW, {}, {}
    if "libero_arm" in robot:
        from .robot_actor import RobotTrainer

        settings = libero_settings(config, robot)
        config.actor.target_modules = [
            f"layers.{layer}.self_attn.{suffix}"
            for layer in settings["lora_layers"]
            for suffix in config.actor.target_modules
        ]
        trainer_cls, workflow = RobotTrainer, PINNED
        extra["dynamic_filter_fn"] = "roboareal.rollout.pinned.informative_group"
        owned = dict(ledger=ledger, learner_path=learner_path)
    with trainer_cls(config, train_dataset=dataset, **owned) as trainer:
        if workflow == PINNED:
            kwargs["update_path"] = trainer.weight_update_meta.path
            kwargs["controller_managed"] = True
            kwargs["pack_prefix_calls"] = settings["pack_prefix_calls"]
            kwargs["generation"] = dict(
                max_new_tokens=config.gconfig.max_new_tokens,
                context_window=config.rollout.agent.engine_max_tokens,
            )
            if recovering(config):
                info = trainer.recover_info
                revision = info.last_step_info.global_step + 1 if info else 0
                dropped = supersede_adapters(Path(kwargs["update_path"]).parent, revision)
                ledger.append("recovered", revision=revision, superseded=dropped)
        trainer.train(workflow=workflow, workflow_kwargs=kwargs, **extra)


def launch(argv, *, dry_run=False):
    from areal.api.cli_args import load_expr_config, parse_cli_args, to_structured_cfg
    from omegaconf import OmegaConf

    from .robot_config import RobotGRPOConfig

    if dry_run:
        raw, path = parse_cli_args(argv)
        config = OmegaConf.to_object(to_structured_cfg(raw, RobotGRPOConfig))
    else:
        config, path = load_expr_config(argv, RobotGRPOConfig)
    robot = load_robot(Path(path).parent / config.train_dataset.path)
    resolved = plan(config, robot)
    record = trial_record(config, robot, resolved)
    problems = preflight(config, robot)
    print(
        json.dumps(
            dict(
                resolved,
                trial=str(trial_root(config)),
                experiment_sha256=record["experiment_sha256"],
                preflight=problems,
            ),
            indent=2,
        ),
        flush=True,
    )
    check_trial(trial_root(config), record, resume=recovering(config))
    if not dry_run:
        if resolved["scheduler"] == "local":
            if problems:
                raise ValueError("Fix this host before allocating GPUs:\n- " + "\n- ".join(problems))
            check_local_devices(resolved["allocated_gpus"])
        train(config, robot)
