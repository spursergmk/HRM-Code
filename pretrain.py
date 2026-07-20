from typing import Optional
from dataclasses import dataclass
from pathlib import Path
from glob import glob
import json
import math
import os
import yaml
import shutil
import time

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict, set_optimizer_state_dict
from torch.distributed.fsdp import fully_shard, FSDPModule, MixedPrecisionPolicy
from torch import Tensor, nn
from torch.utils.data import DataLoader

import tqdm
import wandb
import coolname
import hydra
import pydantic
from omegaconf import DictConfig, OmegaConf

from models.layers import Carry
from models.common import wrap_tensor
from models.transformer import TransformerBlock
from models.adam_atan2 import AdamATan2
from models.trainable_scope import TrainableScope, TrainableScopeReport, apply_trainable_scope
from utils.functions import load_model_class, get_model_source_path
from dataset_new import V1Dataset, V1DatasetConfig, V1DatasetMeta


class ArchConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra='allow')

    name: str
    head: str


class DataConfig(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra='allow')

    path: str
    target_only: bool = True  # Only supervise Answer.


class PretrainConfig(pydantic.BaseModel):
    # Config
    arch: ArchConfig
    data: DataConfig

    # Hyperparams
    global_batch_size: int
    epochs: int

    lr: float
    lr_min_ratio: float
    lr_warmup_steps: int

    weight_decay: float
    beta1: float
    beta2: float
    ema: Optional[float] = None
    fwd_bwd_dtype: str = "bfloat16"

    # Names
    project_name: Optional[str] = None
    run_name: Optional[str] = None
    checkpoint_path: Optional[str] = None

    # Resume / fine-tune from checkpoint
    resume_from: Optional[str] = None
    resume_epoch: Optional[int] = None
    weights_only_resume_from_ema: bool = False  # Swap EMA into model + reset optim
    hf_weights_from: Optional[str] = None  # Transformers model.safetensors directory/file
    weights_from: Optional[str] = None  # DCP weights-only checkpoint directory

    # Extras
    seed: int = 0
    checkpoint_interval: int = 1
    save_checkpoint: bool = True
    save_optimizer_state: bool = True  # False stores reloadable model-only final checkpoints.
    log_interval: int = 5
    micro_batch_size: Optional[int] = None  # Tokens per rank and forward/backward
    max_steps: Optional[int] = None  # Optimizer steps; useful for smoke tests
    eval_only: bool = False
    eval_steps: Optional[int] = None  # Fixed number of packed validation batches
    metrics_output: Optional[str] = None
    milestone_tokens: list[int] = pydantic.Field(default_factory=list)  # Save at first step crossing each token count
    initial_step: int = 0  # Global optimizer step represented by a weights-only recovery snapshot
    skip_data_steps: int = 0  # Deterministically consume this many optimizer steps of the epoch without training
    optimizer_reset_warmup_steps: int = 0  # Warm up a reset optimizer after weights-only recovery
    trainable_scope: TrainableScope = "all"  # all, low-level only, or high-level only


@dataclass
class TrainState:
    model: nn.Module
    carry: Optional[Carry]
    
    optim: AdamATan2

    step: int
    total_steps: int
    stop_steps: int
    grad_accum_steps: int
    trainable_report: TrainableScopeReport


def _native_key_from_hf(key: str) -> str:
    """Map the public Transformers checkpoint back to this repository's keys."""
    key = key.replace("model.H_module.layers.", "model.H_level.core.layers.")
    key = key.replace("model.L_module.layers.", "model.L_level.core.layers.")
    key = key.replace("model.z_L_init", "model.zL_init")
    return "embed_tokens.embedding_weight" if key == "model.embed_tokens.weight" else key


def load_hf_weights_before_fsdp(model: nn.Module, source: str):
    """Load the official HF safetensors checkpoint before FSDP wrapping."""
    from safetensors.torch import load_file

    source_path = Path(source)
    weights_path = source_path / "model.safetensors" if source_path.is_dir() else source_path
    if not weights_path.is_file():
        raise FileNotFoundError(f"HF weights not found: {weights_path}")
    print(f"[HF weights] Loading {weights_path}")
    hf_state = load_file(str(weights_path), device="cuda")
    native_state = {_native_key_from_hf(key): value for key, value in hf_state.items()}
    missing, unexpected = model.load_state_dict(native_state, strict=False)
    # RoPE caches are non-persistent and therefore are not expected in either state dict.
    if missing or unexpected:
        raise RuntimeError(
            "HF checkpoint does not exactly match the native model. "
            f"Missing keys: {missing}; unexpected keys: {unexpected}"
        )
    print(f"[HF weights] Loaded {len(native_state)} tensors")


def create_dataloader(config: PretrainConfig, local_batch_size: int, drop_last_batch: bool, rank: int, world_size: int):
    dataset = V1Dataset(V1DatasetConfig(
        seed=config.seed,

        dataset_path=config.data.path,
        drop_last_batch=drop_last_batch,

        target_only=config.data.target_only,

        batch_max_length=local_batch_size,
        rank=rank,
        num_replicas=world_size,
    ))
    dataloader = DataLoader(
        dataset,
        batch_size=None,

        num_workers=1,
        prefetch_factor=8,

        pin_memory=True,
        persistent_workers=True  # NOTE: Required for correct epoch handling
    )
    return dataloader, dataset.metadata


def apply_fsdp(module: nn.Module, param_dtype: torch.dtype):
    fully_shard(module,
                mp_policy=MixedPrecisionPolicy(param_dtype=param_dtype,
                                               reduce_dtype=torch.get_default_dtype()),  # Use master dtype for reduction
                reshard_after_forward=False)  # Trade off VRAM for less comms
    
    assert isinstance(module, FSDPModule)
    # Disable gradient division. Adams is scale invariant.
    module.set_gradient_divide_factor(1.0)
    module.set_force_sum_reduction_for_comms(True)


def create_model_and_carry(config: PretrainConfig, train_metadata: V1DatasetMeta, local_batch_size: int):
    model_cfg = config.arch.model_dump() | train_metadata.model_dump() | config.data.model_dump()
    fwd_bwd_dtype = getattr(torch, config.fwd_bwd_dtype)

    # Instantiate model with head
    model_cls = load_model_class(config.arch.name)
    head_cls = load_model_class(config.arch.head)

    with torch.device("cuda"):
        model: nn.Module = model_cls(model_cfg)
        carry = model.initial_carry(local_batch_size, dtype=fwd_bwd_dtype)  # pyright: ignore[reportCallIssue]
        # Attach loss head
        model = head_cls(model, model_cfg)

        if config.hf_weights_from is not None:
            load_hf_weights_before_fsdp(model, config.hf_weights_from)

        trainable_report = apply_trainable_scope(model, config.trainable_scope)

    if not dist.is_initialized() or dist.get_rank() == 0:
        rendered_report = json.dumps(trainable_report.to_dict(), indent=2, sort_keys=True)
        print(f"[Trainable scope]\n{rendered_report}")
        if config.checkpoint_path is not None:
            scope_output = Path(config.checkpoint_path, "trainable_scope.json")
            scope_output.parent.mkdir(parents=True, exist_ok=True)
            scope_output.write_text(rendered_report + "\n")

    # ----FSDP----
    # Broadcast buffers
    for buffer in model.buffers():
        dist.broadcast(buffer, src=0)

    # Detect TransformerBlock recursively and apply FSDP
    for module in model.modules():
        if isinstance(module, TransformerBlock):
            apply_fsdp(module, fwd_bwd_dtype)

    apply_fsdp(model, fwd_bwd_dtype)

    # ----Create optimizer----
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optim = AdamATan2(trainable_parameters,
                      lr=torch.tensor(0.0, dtype=torch.get_default_dtype(), device="cpu"),
                      betas=(config.beta1, config.beta2),
                      weight_decay=config.weight_decay,
                      ema=config.ema)

    return model, carry, optim, trainable_report


def init_train(config: PretrainConfig, rank: int, world_size: int):
    assert config.global_batch_size % world_size == 0, f"Global batch size {config.global_batch_size} must be divisible by world size {world_size}."
    initialization_sources = [config.resume_from, config.hf_weights_from, config.weights_from]
    if sum(source is not None for source in initialization_sources) > 1:
        raise ValueError("Set only one of resume_from, hf_weights_from, and weights_from")
    local_batch_size = config.micro_batch_size or (config.global_batch_size // world_size)
    tokens_per_micro_step = local_batch_size * world_size
    if config.global_batch_size % tokens_per_micro_step != 0:
        raise ValueError(
            f"global_batch_size={config.global_batch_size} must be divisible by "
            f"micro_batch_size*world_size={tokens_per_micro_step}"
        )
    grad_accum_steps = config.global_batch_size // tokens_per_micro_step

    # Dataset
    train_loader, train_metadata = create_dataloader(config, local_batch_size, drop_last_batch=True,  rank=rank, world_size=world_size)

    # Model
    model, carry, optim, trainable_report = create_model_and_carry(config, train_metadata, local_batch_size)

    # Train state
    # Estimated total training steps
    total_steps = int(config.epochs * train_metadata.total_length // config.global_batch_size)
    if config.initial_step < 0 or config.initial_step > total_steps:
        raise ValueError(f"initial_step must be in [0, {total_steps}]")
    if config.skip_data_steps < 0 or config.skip_data_steps > total_steps:
        raise ValueError(f"skip_data_steps must be in [0, {total_steps}]")
    if config.optimizer_reset_warmup_steps < 0:
        raise ValueError("optimizer_reset_warmup_steps must be non-negative")
    stop_steps = (
        min(total_steps, config.initial_step + config.max_steps)
        if config.max_steps is not None else total_steps
    )
    train_state = TrainState(
        model=model,
        carry=carry,
        optim=optim,
        step=config.initial_step,
        total_steps=total_steps,
        stop_steps=stop_steps,
        grad_accum_steps=grad_accum_steps,
        trainable_report=trainable_report,
    )
    return train_state, train_loader, train_metadata


def update_lr(config: PretrainConfig, train_state: TrainState) -> float:
    # Linear warmup cosine schedule
    if train_state.step < config.lr_warmup_steps:
        lr = config.lr * min(1.0, train_state.step / config.lr_warmup_steps)
    else:
        schedule_span = max(1, train_state.total_steps - config.lr_warmup_steps)
        progress = (train_state.step - config.lr_warmup_steps) / schedule_span
        lr = config.lr * (config.lr_min_ratio + max(0.0, (1 - config.lr_min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))))

    # A weights-only recovery has no Adam moments. Ramp the original global
    # schedule back in rather than applying its mid-run LR on the first update.
    recovery_step = train_state.step - config.initial_step
    if config.initial_step > 0 and config.optimizer_reset_warmup_steps > 0:
        lr *= min(1.0, recovery_step / config.optimizer_reset_warmup_steps)

    tensor_lr = torch.tensor(lr, dtype=torch.get_default_dtype(), device="cpu")
    for param_group in train_state.optim.param_groups:
        param_group["lr"] = tensor_lr

    return lr


def train_micro_batch(train_state: TrainState, batch: dict[str, Tensor], loss_scale: float, **kwargs):
    train_state.carry, loss, metrics = train_state.model(batch=batch, carry=train_state.carry, **kwargs)
    (loss * loss_scale).backward()

    return metrics


def train_optimizer_step(train_state: TrainState):
    train_state.optim.step()
    train_state.optim.zero_grad()


@torch.inference_mode()
def reduce_metrics(local_metrics: dict[str, Tensor], prefix: str):
    metric_keys = list(sorted(local_metrics.keys()))  # Sort keys to guarantee all processes use the same order.
    # Reduce and reconstruct
    metric_values = torch.stack([local_metrics[k][0] for k in metric_keys] + [local_metrics[k][1] for k in metric_keys])
    dist.reduce(metric_values, dst=0)
    # Split and normalize
    metrics, metrics_div = metric_values.chunk(2, dim=-1)
    metrics = (metrics / metrics_div).cpu().numpy().tolist()
    return {prefix + name: metrics[idx] for idx, name in enumerate(metric_keys)}


@torch.inference_mode()
def evaluate_fixed_batches(
    config: PretrainConfig,
    train_state: TrainState,
    data_loader: DataLoader,
    rank: int,
):
    """Evaluate a deterministic prefix of a prepared held-out dataset."""
    train_state.model.eval()
    accumulated_metrics = None
    evaluated_batches = 0
    for batch, batch_info in data_loader:
        if config.eval_steps is not None and evaluated_batches >= config.eval_steps:
            break
        train_state.carry, _, metrics = train_state.model(
            batch=batch | {k: wrap_tensor(torch.tensor(v, device="cpu")) for k, v in batch_info.items()},
            carry=train_state.carry,
            **train_state.model.compute_train_extra_args(train_state),  # pyright: ignore[reportCallIssue]
        )
        if accumulated_metrics is None:
            accumulated_metrics = metrics
        else:
            accumulated_metrics = {
                key: (accumulated_metrics[key][0] + value[0], accumulated_metrics[key][1] + value[1])
                for key, value in metrics.items()
            }
        evaluated_batches += 1

    if accumulated_metrics is None:
        raise RuntimeError("Validation dataset yielded no complete packed batches")
    reduced = reduce_metrics(accumulated_metrics, prefix="eval/")
    if rank == 0:
        result = {"evaluated_batches": evaluated_batches, **reduced}
        rendered = json.dumps(result, indent=2, sort_keys=True)
        print(rendered)
        if config.metrics_output is not None:
            output = Path(config.metrics_output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered + "\n")


def load_checkpoint(config: PretrainConfig, train_state: TrainState):
    """Resume from a saved checkpoint.

    Loads both model weights and optimizer state (which carries EMA in
    AdamATan2). When weights_only_resume_from_ema=True, swaps the EMA buffer
    into the model and resets the optimizer state — typical for fine-tuning
    off a pretrain run with EMA-smoothed weights.
    """
    if config.weights_from is not None:
        print(f"[Weights] Loading model from {config.weights_from}")
        dcp.load(
            {"model": train_state.model.state_dict()},
            checkpoint_id=config.weights_from,
        )
        print("[Weights] Done.")
        return

    if config.resume_from is None:
        return

    epoch = config.resume_epoch
    if epoch is None:
        ckpt_files = glob(os.path.join(config.resume_from, "fsdp2_epoch_*"))
        if not ckpt_files:
            raise FileNotFoundError(f"No checkpoint found in {config.resume_from}")
        epoch = max(int(Path(f).stem.split("_")[-1]) for f in ckpt_files)

    checkpoint_id = os.path.join(config.resume_from, f"fsdp2_epoch_{epoch}")
    print(f"[Resume] Loading model + optimizer from {checkpoint_id}")
    optim_state = get_optimizer_state_dict(train_state.model, train_state.optim)
    dcp.load(
        {"model": train_state.model.state_dict(), "optim": optim_state},
        checkpoint_id=checkpoint_id,
    )
    set_optimizer_state_dict(train_state.model, train_state.optim, optim_state)

    # set_optimizer_state_dict silently overwrites param_groups with the pretrain hyperparams
    # (lr, betas, weight_decay, ema). Restore the SFT cfg values so that overrides take effect.
    # (lr is also restored every step by update_lr() — these three are not.)
    for param_group in train_state.optim.param_groups:
        param_group["betas"] = (config.beta1, config.beta2)
        param_group["weight_decay"] = config.weight_decay
        param_group["ema"] = config.ema

    if config.weights_only_resume_from_ema:
        print("[Resume] Swapping EMA into model and resetting optimizer state")
        train_state.optim.swap_ema()
        train_state.optim._init_state()

    print(f"[Resume] Done.")


def save_milestone_weights(
    config: PretrainConfig,
    train_state: TrainState,
    milestone_tokens: int,
    rank: int,
) -> None:
    """Save a model-only DCP snapshot after crossing a consumed-token milestone."""
    if config.checkpoint_path is None:
        return
    checkpoint_name = f"fsdp2_tokens_{milestone_tokens}_step_{train_state.step}"
    checkpoint_id = os.path.join(config.checkpoint_path, checkpoint_name)
    if os.path.exists(checkpoint_id):
        if rank == 0:
            print(f"[Checkpoint] Milestone already exists, skipping: {checkpoint_id}")
        return
    if rank == 0:
        print(
            f"[Checkpoint] Saving weights at requested milestone {milestone_tokens:,} "
            f"tokens (step {train_state.step}, approximately "
            f"{train_state.step * config.global_batch_size:,} consumed tokens)"
        )
    dcp.save(
        {"model": train_state.model.state_dict()},
        checkpoint_id=checkpoint_id,
    )
    if rank == 0:
        metadata = {
            "kind": "weights_only",
            "requested_milestone_tokens": milestone_tokens,
            "optimizer_step": train_state.step,
            "approximate_consumed_tokens": train_state.step * config.global_batch_size,
            "global_batch_size": config.global_batch_size,
        }
        Path(checkpoint_id, "hrm_code_checkpoint.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n"
        )


def save_code_and_config(config: PretrainConfig, train_metadata: V1DatasetMeta):
    if config.checkpoint_path is None or wandb.run is None:
        return

    os.makedirs(config.checkpoint_path, exist_ok=True)

    # Copy code
    code_list = [
        get_model_source_path(config.arch.name)
    ]
    for code_file in code_list:
        if code_file is not None:
            code_name = os.path.basename(code_file)

            shutil.copy(code_file, os.path.join(config.checkpoint_path, code_name))

    # Dump config as yaml
    with open(os.path.join(config.checkpoint_path, "all_config.yaml"), "wt") as f:
        yaml.dump(config.model_dump(), f)
    with open(os.path.join(config.checkpoint_path, "train_metadata.yaml"), "wt") as f:
        yaml.dump(train_metadata.model_dump(), f)

    # Log code
    wandb.run.log_code(config.checkpoint_path)


def load_synced_config(hydra_config: DictConfig, rank: int) -> PretrainConfig:
    objects = [None]
    if rank == 0:
        config = PretrainConfig(**OmegaConf.to_container(hydra_config, resolve=True))  # type: ignore

        # Naming
        if config.project_name is None:
            config.project_name = f"{Path(config.data.path).stem.capitalize()} HLM-torch"
        if config.run_name is None:
            config.run_name = os.environ.get("MLP_TASK_NAME", f"{config.arch.name.split('@')[-1]} {coolname.generate_slug(2)}")  # pyright: ignore[reportPrivateImportUsage]
        if config.checkpoint_path is None:
            config.checkpoint_path = os.path.join("checkpoints", config.project_name, config.run_name)

        objects = [config]

    dist.broadcast_object_list(objects, src=0)
    return objects[0]  # type: ignore


@hydra.main(config_path="config", config_name="cfg_pretrain", version_base=None)
def launch(hydra_config: DictConfig):
    WORLD_SIZE = 1
    RANK = 0
    DEVICE_ID = 0

    # Initialize distributed training if in distributed environment (e.g. torchrun)
    if "LOCAL_RANK" in os.environ:
        # Initialize distributed, default device and dtype
        dist.init_process_group(backend="nccl")

        WORLD_SIZE = dist.get_world_size()
        RANK = dist.get_rank()
        DEVICE_ID = int(os.environ["LOCAL_RANK"])

        torch.cuda.set_device(DEVICE_ID)

    # Load sync'ed config
    config = load_synced_config(hydra_config, rank=RANK)
    run_started_at = time.time()

    # Seed RNGs to ensure consistency
    torch.random.manual_seed(config.seed + RANK)

    # --- Training
    train_state, train_loader, train_metadata = init_train(config, rank=RANK, world_size=WORLD_SIZE)
    load_checkpoint(config, train_state)

    if config.eval_only:
        evaluate_fixed_batches(config, train_state, train_loader, rank=RANK)
        if dist.is_initialized():
            dist.destroy_process_group()
        return

    # Progress bar and logger
    progress_bar = None
    if RANK == 0:
        progress_bar = tqdm.tqdm(total=train_state.stop_steps, initial=train_state.step)

        wandb.init(project=config.project_name, name=config.run_name, config=config.model_dump() | {"train_metadata": train_metadata.model_dump()},
                   settings=wandb.Settings(_disable_stats=True))  # type: ignore
        wandb.log({
            "num_params": train_state.trainable_report.total_parameters,
            "num_trainable_params": train_state.trainable_report.trainable_parameters,
            "trainable_fraction": train_state.trainable_report.trainable_fraction,
        }, step=train_state.step)
        save_code_and_config(config, train_metadata)

    # Training Loop
    stop_training = False
    processed_examples = 0
    processed_supervised_tokens = 0
    completed_optimizer_steps = 0
    accumulated_examples = 0
    requested_milestones = sorted(set(config.milestone_tokens))
    if any(value <= 0 for value in requested_milestones):
        raise ValueError("milestone_tokens entries must all be positive")
    saved_milestones: set[int] = {
        milestone for milestone in requested_milestones
        if milestone <= config.initial_step * config.global_batch_size
    }
    skip_micro_batches = config.skip_data_steps * train_state.grad_accum_steps
    skipped_micro_batches = 0
    if RANK == 0 and skip_micro_batches:
        print(
            f"[Recovery] Skipping {config.skip_data_steps} optimizer steps "
            f"({skip_micro_batches} packed micro-batches) to restore the data cursor"
        )
    for epoch in range(1, config.epochs + 1):
        print (f"[Rank {RANK}, World Size {WORLD_SIZE}]: Epoch {epoch}")

        # ############ Train Iter
        train_state.model.train()
        accumulated_metrics = None
        accumulation_index = 0
        lr = 0.0
        train_extra_args = {}
        for batch, batch_info in train_loader:
            if skipped_micro_batches < skip_micro_batches:
                skipped_micro_batches += 1
                if RANK == 0:
                    report_interval = max(1, skip_micro_batches // 10)
                    if skipped_micro_batches % report_interval == 0:
                        print(
                            f"[Recovery] Data skip {skipped_micro_batches}/"
                            f"{skip_micro_batches} micro-batches"
                        )
                    if skipped_micro_batches == skip_micro_batches:
                        print("[Recovery] Data cursor restored; optimizer updates resume now")
                continue
            if accumulation_index == 0:
                if train_state.step >= train_state.stop_steps:
                    stop_training = True
                    break
                train_state.step += 1
                lr = update_lr(config, train_state)
                train_extra_args = train_state.model.compute_train_extra_args(train_state)  # pyright: ignore[reportCallIssue]

            metrics = train_micro_batch(
                train_state,
                batch | {k: wrap_tensor(torch.tensor(v, device="cpu")) for k, v in batch_info.items()},
                loss_scale=1.0 / train_state.grad_accum_steps,
                **train_extra_args,
            )
            accumulated_examples += int(batch_info["numseqs"])
            if accumulated_metrics is None:
                accumulated_metrics = metrics
            else:
                accumulated_metrics = {
                    key: (accumulated_metrics[key][0] + value[0], accumulated_metrics[key][1] + value[1])
                    for key, value in metrics.items()
                }
            accumulation_index += 1

            if accumulation_index == train_state.grad_accum_steps:
                train_optimizer_step(train_state)
                assert accumulated_metrics is not None
                completed_optimizer_steps += 1
                processed_examples += accumulated_examples * WORLD_SIZE
                processed_supervised_tokens += int(
                    accumulated_metrics["loss"][1].detach().item()
                ) * WORLD_SIZE
                consumed_tokens = train_state.step * config.global_batch_size
                if config.save_checkpoint:
                    for milestone in requested_milestones:
                        if milestone <= consumed_tokens and milestone not in saved_milestones:
                            save_milestone_weights(config, train_state, milestone, rank=RANK)
                            saved_milestones.add(milestone)
                if train_state.step % config.log_interval == 0:
                    assert accumulated_metrics is not None
                    reduced_metrics = reduce_metrics(accumulated_metrics, prefix="train/")
                    if RANK == 0:
                        progress_bar.update(train_state.step - progress_bar.n)  # type: ignore
                        wandb.log(reduced_metrics | train_extra_args | {"train/lr": lr}, step=train_state.step)
                accumulated_metrics = None
                accumulation_index = 0
                accumulated_examples = 0

            if train_state.step >= train_state.stop_steps and accumulation_index == 0:
                stop_training = True
                break

        # Do not carry a partial accumulation across epoch boundaries.
        if accumulation_index:
            train_state.optim.zero_grad()
            train_state.step -= 1
            accumulated_examples = 0
            if RANK == 0:
                print(f"[Train] Dropped {accumulation_index} incomplete accumulation micro-batches at epoch end")

        if stop_training:
            print(f"[Rank {RANK}] Reached optimizer step limit {train_state.stop_steps}")

        ############ EVAL STACK: TBD TODO

        ############ Checkpointing
        if config.save_checkpoint and ((epoch % config.checkpoint_interval == 0) or (epoch == config.epochs)):
            if config.checkpoint_path is not None:
                # Save checkpoint
                checkpoint_state = {"model": train_state.model.state_dict()}
                if config.save_optimizer_state:
                    checkpoint_state["optim"] = get_optimizer_state_dict(  # pyright: ignore[reportPrivateImportUsage]
                        train_state.model, train_state.optim
                    )
                dcp.save(
                    checkpoint_state,
                    checkpoint_id=os.path.join(config.checkpoint_path, f"fsdp2_epoch_{epoch}"),
                )
                # Save carry on all ranks
                torch.save(train_state.carry, os.path.join(config.checkpoint_path, f"carry_epoch_{epoch}.{RANK}.pt"))

        if stop_training:
            break

    # finalize
    if RANK == 0 and config.checkpoint_path is not None:
        run_summary = {
            "optimizer_step": train_state.step,
            "optimizer_steps_this_invocation": completed_optimizer_steps,
            "packed_tokens_processed_this_invocation": (
                completed_optimizer_steps * config.global_batch_size
            ),
            "supervised_response_tokens_processed_this_invocation": processed_supervised_tokens,
            "examples_processed_this_invocation": processed_examples,
            "wall_time_seconds": time.time() - run_started_at,
            "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated(DEVICE_ID) / 1024**3,
            "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved(DEVICE_ID) / 1024**3,
            "trainable_scope": config.trainable_scope,
            "trainable_parameters": train_state.trainable_report.trainable_parameters,
        }
        Path(config.checkpoint_path, "run_summary.json").write_text(
            json.dumps(run_summary, indent=2, sort_keys=True) + "\n"
        )
    if dist.is_initialized():
        dist.destroy_process_group()
    wandb.finish()


if __name__ == "__main__":
    launch()
