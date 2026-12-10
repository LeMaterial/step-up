"""TMCgen's scripts/run/score.py, with training that survives a requeue.

Their train() saves only weights (last_model.pt), and every launch writes to a new
run directory (a fresh wandb id goes into run_name), so a preempted or requeued job
starts over. train() below is their loop, plus: after each epoch rank 0 writes the
whole training state (weights, EMA, optimizer, LR scheduler, best so far, and each
rank's RNG state and run directory) to resume.pt in the experiment directory, and
a launch that finds that file skips the initial validation and continues from the
next epoch in the original run directories. Everything else is their score.py,
run unchanged. scripts/tmcgen/run.sh uses it for training:

    torchrun --nproc_per_node=2 scripts/tmcgen/score_resumable.py --config config.yml
"""

import importlib.util
import math
import os
import random
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
import wandb
from tmcgen.training.epoch_fns import inference_epoch, train_epoch, validation_epoch
from tmcgen.training.losses import loss_fn_from_args

SCORE_PY = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "../../external/TMCgen/scripts/run/score.py"
)
_spec = importlib.util.spec_from_file_location("tmcgen_score", SCORE_PY)
score = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score)  # also installs their flush-only print
upstream_train, save_model = score.train, score.save_model


def _unwrap(model):
    return model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model


def _rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }


def _set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])


def _save_atomic(obj, path):
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def _snapshot(model, ema_weights):
    """CPU copy of what save_model writes to best_model.pt."""
    snap = {"model": {k: v.detach().cpu().clone() for k, v in _unwrap(model).state_dict().items()}}
    if ema_weights:
        ema = ema_weights.state_dict()
        snap["ema_weights"] = {
            **ema,
            "shadow_params": [p.detach().cpu().clone() for p in ema["shadow_params"]],
        }
    return snap


def train(  # noqa: C901 (their loop, kept whole so it diffs against score.py)
    args, train_loader, val_loader, model, optimizer, scheduler, ema_weights=None, log_dir=None
):
    if not args.n_epochs or not log_dir:  # inference, or nowhere to keep state
        return upstream_train(
            args, train_loader, val_loader, model, optimizer, scheduler, ema_weights, log_dir
        )

    best_val_loss = math.inf
    best_val_inference_value = math.inf if args.inference_goal == "min" else 0
    best_epoch = 0
    best_val_inference_epoch = 0
    logs = {}

    loss_fn = loss_fn_from_args(args)
    print("loss_fn", loss_fn)
    val_losses, inference_metrics = None, None

    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    resume_path = os.path.join(os.path.dirname(log_dir), "resume.pt")
    best_snapshot = None
    start_epoch = 0

    if os.path.exists(resume_path):
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        if state["n_epochs"] != args.n_epochs or len(state["ranks"]) != world_size:
            raise RuntimeError(
                f"{resume_path} is from a run with different n_epochs or GPU count; "
                "move it away to start over"
            )
        # This launch made a new, empty run directory; carry on in the original one.
        old_dir = state["ranks"][rank]["log_dir"]
        if log_dir != old_dir:
            if set(os.listdir(log_dir)) <= {"config_train.yml"}:
                shutil.rmtree(log_dir)
            log_dir = old_dir
        _unwrap(model).load_state_dict(state["model"])
        if ema_weights:
            ema_weights.load_state_dict(
                state["ema_weights"], device=next(model.parameters()).device
            )
        optimizer.load_state_dict(state["optimizer"])
        if scheduler:
            scheduler.load_state_dict(state["scheduler"])
        best_val_loss, best_epoch = state["best_val_loss"], state["best_epoch"]
        val_losses, inference_metrics = state["val_losses"], state["inference_metrics"]
        best_snapshot = state["best"]
        if best_snapshot is not None:
            # best_model.pt may be newer than resume.pt if the job died between the two.
            _save_atomic(best_snapshot, os.path.join(log_dir, "best_model.pt"))
        _set_rng_state(state["ranks"][rank]["rng"])
        start_epoch = state["epoch"]
        print(
            f"Resuming from {resume_path}: {start_epoch}/{args.n_epochs} epochs done, "
            f"run directory {log_dir}",
            flush=True,
        )
    else:
        if not args.no_val_before_training:
            val_losses = validation_epoch(
                model=model,
                loader=val_loader,
                loss_fn=loss_fn,
                make_outputs=False,
                model_name=args.model,
                n_gpus=args.n_gpus,
                t_to_sigma_fn=train_loader.dataset.transform.t_to_sigma
                if args.model != "confidence"
                else None,
            )
            print(f"Initial Validation Metrics: {val_losses}")

        if args.inference_every is not None and args.model != "confidence":
            inference_metrics = inference_epoch(
                model=model, dataset_orig=val_loader.dataset, args=args
            )
            print(f"Initial Inference Metrics: {inference_metrics}")

        # Initial WandB logging
        if args.wandb_mode == "online":
            log_init = {}
            if val_losses:
                log_init.update({"val_" + k: v for k, v in val_losses.items()})
            if inference_metrics:
                log_init.update({"val_inference_" + k: v for k, v in inference_metrics.items()})
            log_init["current_lr"] = optimizer.param_groups[0]["lr"]
            log_init["step"] = 0
            wandb.log(log_init)

    print("==============================================")
    print(f"Starting training for {args.n_epochs} epochs.")
    print("==============================================")

    for epoch in range(start_epoch, args.n_epochs):
        if args.n_gpus > 1:
            train_loader.sampler.set_epoch(epoch)

        log_dict = {}
        # Train for one epoch
        start_time = time.time()
        train_losses = train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            ema_weights=ema_weights,
            grad_clip_value=args.grad_clip_value,
            model_name=args.model,
            step_every=args.step_every,
            n_gpus=args.n_gpus,
            t_to_sigma_fn=train_loader.dataset.transform.t_to_sigma
            if args.model != "confidence"
            else None,
        )
        train_time = time.time() - start_time
        print(f"Epoch {epoch + 1}: Train Loss: {train_losses}, Time: {train_time:.2f}s", flush=True)

        # Validation (if applicable)
        if args.eval_every and (epoch + 1) % args.eval_every == 0:
            val_losses = validation_epoch(
                model=model,
                loader=val_loader,
                loss_fn=loss_fn,
                make_outputs=False,
                model_name=args.model,
                n_gpus=args.n_gpus,
                t_to_sigma_fn=train_loader.dataset.transform.t_to_sigma
                if args.model != "confidence"
                else None,
            )
            print(f"Epoch {epoch + 1}: Validation Metrics: {val_losses}")

        # Inference (if applicable)
        if args.inference_every and (epoch + 1) % args.inference_every == 0:
            if args.model != "confidence":
                inference_metrics = inference_epoch(
                    model=model, dataset_orig=val_loader.dataset, args=args
                )
                print(f"Epoch {epoch + 1}: Inference Metrics: {inference_metrics}")

        # Update best validation loss and inference metric
        if val_losses and val_losses["loss"] < best_val_loss:
            best_val_loss = val_losses["loss"]
            best_epoch = epoch + 1
            if log_dir:
                save_model(model, log_dir, "best_model.pt", ema_weights)
                best_snapshot = _snapshot(model, ema_weights)

        if args.wandb_mode == "online":
            # Logging metrics and losses
            log_dict.update({"train_" + k: v for k, v in train_losses.items()})
            try:
                log_dict.update({"val_" + k: v for k, v in val_losses.items()})
            except Exception:
                print("not updated")
            if args.inference_every is not None and args.model != "confidence":
                if args.inference_every > 0 and (epoch + 1) % args.inference_every == 0:
                    log_dict.update({"val_inference_" + k: v for k, v in inference_metrics.items()})
            log_dict["current_lr"] = optimizer.param_groups[0]["lr"]
            log_dict["step"] = epoch + 1
            wandb.log(log_dict)

        # Scheduler step
        if scheduler:
            metric = logs.get(args.lr_sched_metric, logs.get("val_loss", best_val_loss))
            scheduler.step(metric)

        # Save the model state
        if log_dir:
            save_model(model, log_dir, "last_model.pt", ema_weights, epoch)

        # Resume state: one file, written by rank 0 with every rank's RNG and run dir,
        # so the ranks can never resume from different epochs.
        own = {"log_dir": log_dir, "rng": _rng_state()}
        ranks = [own]
        if dist.is_initialized():
            ranks = [None] * world_size
            dist.all_gather_object(ranks, own)
        if rank == 0:
            _save_atomic(
                {
                    "epoch": epoch + 1,
                    "n_epochs": args.n_epochs,
                    "model": _unwrap(model).state_dict(),
                    "ema_weights": ema_weights.state_dict() if ema_weights else None,
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler else None,
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                    "best": best_snapshot,
                    "val_losses": val_losses,
                    "inference_metrics": inference_metrics,
                    "ranks": ranks,
                },
                resume_path,
            )

        if dist.is_initialized():
            dist.barrier()

        print(f"Epoch {epoch + 1} complete. Time taken: {train_time:.2f}s")

    print(f"Best Validation Loss: {best_val_loss:.4f} (Epoch {best_epoch})")
    if args.inference_every:
        print(
            f"Best Inference Metric: {best_val_inference_value:.4f} "
            f"(Epoch {best_val_inference_epoch})"
        )


score.train = train  # their main() looks train up by name when it runs

if __name__ == "__main__":
    score.main()
