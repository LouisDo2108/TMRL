from __future__ import annotations

import logging
import os
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import nullcontext
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import safetensors.torch
import torch
import torch.distributed as dist
import torch.nn.functional as F
from datasets import Dataset
from tevatron.retriever.trainer import TevatronTrainer
from transformers.trainer import TRAINING_ARGS_NAME
from transformers.trainer_pt_utils import find_batch_size
from transformers.trainer_utils import SaveStrategy, has_length

logger = logging.getLogger(__name__)

# Tensor metrics collected by MRL hidden grad hooks (skip high-dim tensors).
TEMPORAL_GRAD_SCALAR_METRICS = {
    "per_token_temporal_norm",
    "per_token_non_temporal_norm",
    "relative_temporal_magnitude",
    "pooled_cosine_alignment",
    "raw_temporal_l2",
    "raw_non_temporal_l2",
}


class TemporalGradEmaTracker:
    """Exponential moving average of length-invariant temporal grad diagnostics."""

    def __init__(
        self,
        output_dir: str,
        alpha: float = 0.05,
        filename: str = "temporal_grad_ema.txt",
        history_filename: str = "temporal_grad_ema_history.tsv",
    ):
        self.output_dir = output_dir
        self.alpha = alpha
        self.filename = filename
        self.history_filename = history_filename
        self.ema: Dict[str, float] = {}
        self.updates = 0

    def update(self, grad_buffers: Dict[str, Dict[str, Any]]) -> None:
        if not grad_buffers:
            return

        for side, metrics in grad_buffers.items():
            for name, value in metrics.items():
                if name not in TEMPORAL_GRAD_SCALAR_METRICS:
                    continue
                if isinstance(value, torch.Tensor):
                    batch_mean = value.detach().float().mean().item()
                elif isinstance(value, (int, float)):
                    batch_mean = float(value)
                else:
                    continue

                key = f"{side}/{name}"
                if key not in self.ema:
                    self.ema[key] = batch_mean
                else:
                    self.ema[key] = (
                        self.alpha * batch_mean + (1.0 - self.alpha) * self.ema[key]
                    )

        self.updates += 1

    def save(self, global_step: int) -> None:
        if not self.ema:
            return

        os.makedirs(self.output_dir, exist_ok=True)
        snapshot_path = os.path.join(self.output_dir, self.filename)
        history_path = os.path.join(self.output_dir, self.history_filename)
        timestamp = datetime.now(timezone.utc).isoformat()

        lines = [
            "# Temporal vs non-temporal hidden-state gradient EMA",
            f"# alpha={self.alpha}",
            f"# global_step={global_step}",
            f"# ema_updates={self.updates}",
            f"# saved_at={timestamp}",
            "",
        ]
        for key in sorted(self.ema.keys()):
            lines.append(f"{key}={self.ema[key]:.8e}")
        lines.append("")

        with open(snapshot_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        header_needed = not os.path.exists(history_path)
        with open(history_path, "a", encoding="utf-8") as f:
            if header_needed:
                cols = ["global_step", "ema_updates", "saved_at"] + sorted(self.ema.keys())
                f.write("\t".join(cols) + "\n")
            row = [str(global_step), str(self.updates), timestamp]
            row += [f"{self.ema[k]:.8e}" for k in sorted(self.ema.keys())]
            f.write("\t".join(row) + "\n")

        logger.info("Wrote temporal grad EMA to %s", snapshot_path)


class MAdaptorTrainer(TevatronTrainer):

    def __init__(self, *args, **kwargs):
        super(MAdaptorTrainer, self).__init__(*args, **kwargs)
        self.is_ddp = dist.is_initialized()
        self._dist_loss_scale_factor = dist.get_world_size() if self.is_ddp else 1
        self.other_losses = defaultdict(lambda: torch.tensor(0.0).to(self.args.device))
        self.tempretriever = False
        self.madaptor = False
        ema_alpha = getattr(self.args, "temporal_grad_ema_alpha", 0.05)
        self._temporal_grad_ema = TemporalGradEmaTracker(
            output_dir=self.args.output_dir,
            alpha=ema_alpha,
        )

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        # If we are executing this function, we are the process zero, so we don't check for that.
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Saving model checkpoint to {output_dir}")

        if state_dict is None:
            state_dict = self.model.state_dict()


            if self.tempretriever:

                self.model.encoder.save_pretrained(output_dir,state_dict=state_dict,safe_serialization=self.args.save_safetensors)
            else:
                # Remove the base_model which is only used for KL loss
                model_state_dict = {
                    k: v for k, v in state_dict.items() if k.startswith("base_model.")
                }

                # Remove the encoder of Tevatron's DenseModel wrapper.
                prefix = "encoder."
                model_state_dict = {k[len(prefix) :]: v for k, v in state_dict.items() if k.startswith(prefix)}

                if self.madaptor:
                    ### Enable this if use madaptor ###
                    adapter_state_dict = {k[8:]:v for k, v in state_dict.items() if k.startswith("adaptor.")}
                    safetensors.torch.save_file(
                        adapter_state_dict, os.path.join(output_dir, "adaptor.safetensors")
                    )
                else:
                    self.model.encoder.save_pretrained(
                        output_dir,
                        state_dict=model_state_dict,
                        safe_serialization=self.args.save_safetensors,
                    )

        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(output_dir)
        elif (
            self.data_collator is not None
            and hasattr(self.data_collator, "tokenizer")
            and self.data_collator.tokenizer is not None
        ):
            self.data_collator.tokenizer.save_pretrained(output_dir)

        # Good practice: save your training arguments together with the trained model
        torch.save(self.args, os.path.join(output_dir, TRAINING_ARGS_NAME))

    def _load_best_model(self):
        """Load LoRA adapter from best checkpoint (DenseModel wraps PeftModel on .encoder)."""
        if self.state.best_model_checkpoint is None:
            return

        best_ckpt = self.state.best_model_checkpoint
        logger.info(
            "Loading best model from %s (score: %s).",
            best_ckpt,
            self.state.best_metric,
        )

        adapter_files = (
            "adapter_model.safetensors",
            "adapter_model.bin",
        )
        has_adapter = any(
            os.path.exists(os.path.join(best_ckpt, name)) for name in adapter_files
        )
        encoder = getattr(self.model, "encoder", None)
        if has_adapter and encoder is not None and hasattr(encoder, "load_adapter"):
            if hasattr(encoder, "active_adapters"):
                active_adapter = encoder.active_adapters[0]
                if len(encoder.active_adapters) > 1:
                    logger.warning(
                        "Detected multiple active adapters, using the first one."
                    )
            else:
                active_adapter = encoder.active_adapter
            encoder.load_adapter(best_ckpt, active_adapter)
            return

        super()._load_best_model()

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        query, doc = inputs  # query is a dummy list, doc contains (docid, doc)
        outputs = model(query=query, passage=doc)

        loss = outputs.pop("loss")

        for loss_name, some_loss in outputs.items():
            self.other_losses[loss_name] += some_loss / self.args.gradient_accumulation_steps

        return (loss, outputs) if return_outputs else loss

    def recall_at_k(self, scores, target, k=5):
        # scores: [num_queries, num_passages]
        # target: [num_queries] → index of positive passage per query
        topk = scores.topk(k, dim=1).indices  # [num_queries, k]
        correct = (topk == target.unsqueeze(1)).any(dim=1)
        return correct.float()

    def cosine_diagnostics(self, scores, target):
        pos_scores = scores[torch.arange(scores.size(0)), target]
        neg_mask = torch.ones_like(scores, dtype=torch.bool)
        neg_mask[torch.arange(scores.size(0)), target] = False
        neg_scores = scores[neg_mask].view(scores.size(0), -1).mean(dim=-1)

        return pos_scores, neg_scores

    def eval_step(self, model, inputs):
        query, passage = inputs

        if isinstance(model.adaptor, torch.nn.Module):
            _, q_reps = model.encode_query(query) if query else None
            _, p_reps = model.encode_passage(passage) if passage else None
        else:
            q_reps = model.encode_query(query) if query else None
            p_reps = model.encode_passage(passage) if passage else None

        metrics = {}
        for m in self.model.matryoshka_dim_list:

            scores_semantic = self.model.compute_similarity(q_reps[:, :m], p_reps[:, :m])

            num_neg = p_reps.size(0) // q_reps.size(0)
            target = torch.arange(
                scores_semantic.size(0),
                device=scores_semantic.device,
                dtype=torch.long,
            )
            target = target * num_neg

            # ---- Add diagnostics ----
            with torch.no_grad():
                recall1 = self.recall_at_k(scores_semantic, target, k=1)
                recall5 = self.recall_at_k(scores_semantic, target, k=5)
                pos_sim, neg_sim = self.cosine_diagnostics(scores_semantic, target)

                metrics.update({
                    f"loss_{m}": F.cross_entropy(scores_semantic / self.model.temperature, target, reduction="none"),
                    f"recall@1_{m}": recall1,
                    f"recall@5_{m}": recall5,
                    f"pos_sim_{m}": pos_sim,
                    f"neg_sim_{m}": neg_sim,
                })
        return metrics

    def _unwrap_model(self, model):
        return model.module if hasattr(model, "module") else model

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super(TevatronTrainer, self).training_step(
            model, inputs, num_items_in_batch=num_items_in_batch
        )
        loss = loss / self._dist_loss_scale_factor

        # Temporal grad hooks run during backward (after forward). Read them here.
        unwrapped = self._unwrap_model(model)
        if hasattr(unwrapped, "pop_temporal_grad_buffers"):
            grad_buffers = unwrapped.pop_temporal_grad_buffers()
            unwrapped.model_grads = grad_buffers
            if grad_buffers:
                self._temporal_grad_ema.update(grad_buffers)

        return loss

    def on_train_end(self, args, state, control, **kwargs):
        super().on_train_end(args, state, control, **kwargs)
        if self.is_world_process_zero() and self._temporal_grad_ema.ema:
            self._temporal_grad_ema.save(state.global_step)

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        pass

    def _maybe_log_save_evaluate(
        self,
        tr_loss,
        grad_norm,
        model,
        trial,
        epoch,
        ignore_keys_for_eval,
        start_time,
        learning_rate=None,
    ):
        if (
            self.control.should_log
            and self.state.global_step > self._globalstep_last_logged
        ):

            logs: dict[str, float] = {}

            # all_gather + mean() to get average loss over all processes
            tr_loss_scalar = self._nested_gather(tr_loss).mean().item()

            # reset tr_loss to zero
            tr_loss -= tr_loss

            logs["loss"] = round(
                tr_loss_scalar
                / (self.state.global_step - self._globalstep_last_logged),
                2,
            )
            for loss_name, some_loss in self.other_losses.items():
                some_loss_scalar = self._nested_gather(some_loss).mean().item()
                self.other_losses[loss_name] -= some_loss
                logs[loss_name] = round(
                    some_loss_scalar
                    / (self.state.global_step - self._globalstep_last_logged),
                    2,
                )
            if grad_norm is not None:
                logs["grad_norm"] = (
                    grad_norm.item()
                    if isinstance(grad_norm, torch.Tensor)
                    else grad_norm
                )
                logs["grad_norm"] = round(logs["grad_norm"], 2)

            if learning_rate is not None:
                logs["lr"] = learning_rate
            else:
                logs["lr"] = self._get_learning_rate()
            logs["lr"] = f"{logs['lr']:.2e}"

            self._total_loss_scalar += tr_loss_scalar
            self._globalstep_last_logged = self.state.global_step
            self.store_flos()

            self.log(logs, start_time)

            if self.is_world_process_zero() and self._temporal_grad_ema.ema:
                self._temporal_grad_ema.save(self.state.global_step)

        metrics = None
        if self.control.should_evaluate:
            metrics = self._evaluate(trial, ignore_keys_for_eval)
            is_new_best_metric = self._determine_best_metric(
                metrics=metrics, trial=trial
            )

            if self.args.save_strategy == SaveStrategy.BEST:
                self.control.should_save = is_new_best_metric

        if self.control.should_save:
            self._save_checkpoint(model, trial)
            self.control = self.callback_handler.on_save(
                self.args, self.state, self.control
            )

    def evaluate(
        self,
        eval_dataset: Optional[Union[Dataset, dict[str, Dataset]]] = None,
        ignore_keys: Optional[list[str]] = None,
        metric_key_prefix: str = "eval",
    ) -> dict[str, float]:
        """
        Run evaluation and returns metrics.

        The calling script will be responsible for providing a method to compute metrics, as they are task-dependent
        (pass it to the init `compute_metrics` argument).

        You can also subclass and override this method to inject custom behavior.

        Args:
            eval_dataset (Union[`Dataset`, dict[str, `Dataset`]), *optional*):
                Pass a dataset if you wish to override `self.eval_dataset`. If it is a [`~datasets.Dataset`], columns
                not accepted by the `model.forward()` method are automatically removed. If it is a dictionary, it will
                evaluate on each dataset, prepending the dictionary key to the metric name. Datasets must implement the
                `__len__` method.

                <Tip>

                If you pass a dictionary with names of datasets as keys and datasets as values, evaluate will run
                separate evaluations on each dataset. This can be useful to monitor how training affects other
                datasets or simply to get a more fine-grained evaluation.
                When used with `load_best_model_at_end`, make sure `metric_for_best_model` references exactly one
                of the datasets. If you, for example, pass in `{"data1": data1, "data2": data2}` for two datasets
                `data1` and `data2`, you could specify `metric_for_best_model="eval_data1_loss"` for using the
                loss on `data1` and `metric_for_best_model="eval_data2_loss"` for the loss on `data2`.

                </Tip>

            ignore_keys (`list[str]`, *optional*):
                A list of keys in the output of your model (if it is a dictionary) that should be ignored when
                gathering predictions.
            metric_key_prefix (`str`, *optional*, defaults to `"eval"`):
                An optional prefix to be used as the metrics key prefix. For example the metrics "bleu" will be named
                "eval_bleu" if the prefix is "eval" (default)

        Returns:
            A dictionary containing the evaluation loss and the potential metrics computed from the predictions. The
            dictionary also contains the epoch number which comes from the training state.
        """
        # handle multiple eval datasets
        override = eval_dataset is not None
        eval_dataset = eval_dataset if override else self.eval_dataset

        # memory metrics - must set up as early as possible
        self._memory_tracker.start()

        eval_dataloader = self.get_eval_dataloader(eval_dataset)

        start_time = time.time()

        args = self.args

        model = self._wrap_model(self.model, training=False, dataloader=eval_dataloader)

        if len(self.accelerator._models) == 0 and model is self.model:
            start_time = time.time()
            model = (
                self.accelerator.prepare(model)
                if self.is_deepspeed_enabled
                or (
                    self.is_fsdp_enabled
                    and self.accelerator.mixed_precision != "fp8"
                    and not self.args.torch_compile
                )
                else self.accelerator.prepare_model(model, evaluation_mode=True)
            )
            self.model_preparation_time = round(time.time() - start_time, 2)

            if self.is_fsdp_enabled:
                self.model = model

            # for the rest of this function `model` is the outside model, whether it was wrapped or not
            if model is not self.model:
                self.model_wrapped = model

            # backward compatibility
            if self.is_deepspeed_enabled:
                self.deepspeed = self.model_wrapped

        if not self.is_in_train:
            if args.fp16_full_eval:
                model = model.to(dtype=torch.float16, device=args.device)
            elif args.bf16_full_eval:
                model = model.to(dtype=torch.bfloat16, device=args.device)

        batch_size = self.args.eval_batch_size

        if has_length(eval_dataloader):
            logger.info(f"  Num examples = {self.num_examples(eval_dataloader)}")
        else:
            logger.info("  Num examples: Unknown")
        logger.info(f"  Batch size = {batch_size}")

        model.eval()
        if hasattr(self.optimizer, "eval") and callable(self.optimizer.eval):
            self.optimizer.eval()

        self.callback_handler.eval_dataloader = eval_dataloader
        # Do this before wrapping.
        eval_dataset = getattr(eval_dataloader, "dataset", None)

        metrics = {}
        eval_set_kwargs = {}

        # Will be useful when we have an iterable dataset so don't know its length.
        observed_num_examples = 0

        # Main evaluation loop
        total_correct1 = {m: [] for m in self.model.matryoshka_dim_list}
        total_correct5 = {m: [] for m in self.model.matryoshka_dim_list}
        total_loss = {m: [] for m in self.model.matryoshka_dim_list}
        pos_sims = {m: [] for m in self.model.matryoshka_dim_list}
        neg_sims = {m: [] for m in self.model.matryoshka_dim_list}

        total_queries = 0
        observed_num_examples = 0

        with (
            torch.autocast(
                "cuda", dtype=torch.float16 if self.args.fp16 else torch.bfloat16
            )
            if self.args.fp16 or self.args.bf16
            else nullcontext()
        ):
            with torch.no_grad():
                for step, inputs in enumerate(eval_dataloader):
                    # Update observed examples
                    observed_batch_size = find_batch_size(inputs)
                    if observed_batch_size is not None:
                        observed_num_examples += observed_batch_size
                        if batch_size is None:
                            batch_size = observed_batch_size

                    with self.compute_loss_context_manager():
                        metrics = self.eval_step(model, inputs)

                    # Accumulate per-dimension metrics
                    for m in self.model.matryoshka_dim_list:
                        total_loss[m].append(metrics.get(f"loss_{m}", torch.tensor(0.0)))
                        total_correct1[m].append(metrics.get(f"recall@1_{m}", torch.tensor(0.0)))
                        total_correct5[m].append(metrics.get(f"recall@5_{m}", torch.tensor(0.0)))
                        pos_sims[m].append(metrics.get(f"pos_sim_{m}", torch.tensor(0.0)))
                        neg_sims[m].append(metrics.get(f"neg_sim_{m}", torch.tensor(0.0)))

                    total_queries += observed_batch_size

        # Aggregate
        eval_loss = {}
        for m in self.model.matryoshka_dim_list:
            eval_loss[f"eval_loss_{m}"] = round(torch.cat(total_loss[m]).mean().item(), 2)
            eval_loss[f"eval_recall@1_{m}"] = round(torch.cat(total_correct1[m]).mean().item(), 4)
            eval_loss[f"eval_recall@5_{m}"] = round(torch.cat(total_correct5[m]).mean().item(), 4)
            eval_loss[f"eval_pos_sim_{m}"] = round(torch.cat(pos_sims[m]).mean().item(), 4)
            eval_loss[f"eval_neg_sim_{m}"] = round(torch.cat(neg_sims[m]).mean().item(), 4)
            eval_loss[f"eval_margin_{m}"] = round(
                eval_loss[f"eval_pos_sim_{m}"] - eval_loss[f"eval_neg_sim_{m}"], 4
            )

        metric_recall_dims = [
            m
            for m in getattr(self.args, "metric_recall_dims", [64, 128, 256, 512, 768])
            if m in self.model.matryoshka_dim_list
        ]
        if metric_recall_dims:
            eval_loss["eval_recall@1_mean"] = round(
                sum(eval_loss[f"eval_recall@1_{m}"] for m in metric_recall_dims)
                / len(metric_recall_dims),
                4,
            )

        self.log(eval_loss)

        self.control = self.callback_handler.on_evaluate(
            self.args, self.state, self.control, eval_loss
        )

        self._memory_tracker.stop_and_update_metrics(eval_loss)

        return eval_loss
