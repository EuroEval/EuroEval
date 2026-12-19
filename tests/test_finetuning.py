"""Tests for the `finetuning` module."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from accelerate.state import AcceleratorState
from datasets import Dataset
from transformers import Trainer, default_data_collator
from transformers.trainer_callback import TrainerCallback, TrainerControl, TrainerState
from transformers.trainer_utils import IntervalStrategy, SaveStrategy
from transformers.training_args import OptimizerNames, TrainingArguments

from euroeval.data_models import BenchmarkConfig, DatasetConfig, ModelConfig
from euroeval.enums import DataType
from euroeval.exceptions import InvalidBenchmark, NaNValueInModelOutput
from euroeval.finetuning import (
    finetune,
    get_training_args,
    remove_extra_tensors_from_logits,
)
from euroeval.metrics import HuggingFaceMetric


class TestFinetune:
    """Test that the `finetune` function works as expected."""

    @patch("euroeval.finetuning.load_model")
    @patch("euroeval.finetuning.get_training_args")
    @patch("euroeval.finetuning.get_pbar")
    @patch("euroeval.finetuning.clear_memory")
    def test_finetune_batch_size_reduction_exhausted(
        self,
        mock_clear_memory: MagicMock,
        mock_get_pbar: MagicMock,
        mock_get_training_args: MagicMock,
        mock_load_model: MagicMock,
        benchmark_config: BenchmarkConfig,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        metric: HuggingFaceMetric,
    ) -> None:
        """Test InvalidBenchmark when batch size reduction fails.

        Args:
            mock_clear_memory:
                Mock clear memory supplied to the test.
            mock_get_pbar:
                Mock get pbar supplied to the test.
            mock_get_training_args:
                Mock get training args supplied to the test.
            mock_load_model:
                Mock load model supplied to the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
            model_config:
                Model configuration exercised by the test.
            dataset_config:
                Dataset configuration exercised by the test.
            metric:
                Metric supplied to the test.
        """
        mock_dataset = {
            "train": MagicMock(),
            "val": MagicMock(),
            "test": MagicMock(),
            "original_test": MagicMock(),
        }
        mock_datasets = [mock_dataset]
        mock_get_pbar.return_value = range(1)
        mock_get_training_args.return_value = TrainingArguments(output_dir="test")

        mock_model = MagicMock()
        mock_model.trainer_class.return_value.evaluate.side_effect = RuntimeError(
            "CUDA out of memory"
        )
        mock_load_model.return_value = mock_model

        benchmark_config.finetuning_batch_size = 1

        with pytest.raises(
            InvalidBenchmark,
            match="Could not benchmark the model, even with a batch size of 1!",
        ):
            finetune(
                model=mock_model,
                datasets=mock_datasets,  # ty: ignore[invalid-argument-type]
                model_config=model_config,
                dataset_config=dataset_config,
                benchmark_config=benchmark_config,
            )

    @patch("euroeval.finetuning.load_model")
    @patch("euroeval.finetuning.get_training_args")
    @patch("euroeval.finetuning.get_pbar")
    @patch("euroeval.finetuning.clear_memory")
    def test_finetune_batch_size_reduction_on_cuda_oom(
        self,
        mock_clear_memory: MagicMock,
        mock_get_pbar: MagicMock,
        mock_get_training_args: MagicMock,
        mock_load_model: MagicMock,
        benchmark_config: BenchmarkConfig,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
    ) -> None:
        """Test batch size reduction when CUDA OOM occurs.

        Args:
            mock_clear_memory:
                Mock clear memory supplied to the test.
            mock_get_pbar:
                Mock get pbar supplied to the test.
            mock_get_training_args:
                Mock get training args supplied to the test.
            mock_load_model:
                Mock load model supplied to the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
            model_config:
                Model configuration exercised by the test.
            dataset_config:
                Dataset configuration exercised by the test.
        """
        mock_dataset = {
            "train": MagicMock(),
            "val": MagicMock(),
            "test": MagicMock(),
            "original_test": MagicMock(),
        }
        mock_datasets = [mock_dataset]
        mock_get_pbar.return_value = range(1)

        mock_training_args = TrainingArguments(output_dir="test")
        mock_get_training_args.side_effect = [mock_training_args, mock_training_args]

        mock_model = MagicMock()
        mock_trainer = MagicMock()
        mock_trainer.evaluate.side_effect = [
            RuntimeError("CUDA out of memory"),
            {"test/accuracy": 0.9},
        ]
        mock_model.trainer_class.return_value = mock_trainer
        mock_load_model.return_value = mock_model

        benchmark_config.finetuning_batch_size = 2

        scores = finetune(
            model=None,
            datasets=mock_datasets,  # ty: ignore[invalid-argument-type]
            model_config=model_config,
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
        )

        assert isinstance(scores, list)
        assert len(scores) == 1
        assert mock_clear_memory.call_count > 0

    @patch("euroeval.finetuning.load_model")
    @patch("euroeval.finetuning.get_training_args")
    @patch("euroeval.finetuning.get_pbar")
    def test_finetune_single_iteration_nan_error(
        self,
        mock_get_pbar: MagicMock,
        mock_get_training_args: MagicMock,
        mock_load_model: MagicMock,
        benchmark_config: BenchmarkConfig,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        metric: HuggingFaceMetric,
    ) -> None:
        """Test NaNValueInModelOutput exception handling.

        Args:
            mock_get_pbar:
                Mock get pbar supplied to the test.
            mock_get_training_args:
                Mock get training args supplied to the test.
            mock_load_model:
                Mock load model supplied to the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
            model_config:
                Model configuration exercised by the test.
            dataset_config:
                Dataset configuration exercised by the test.
            metric:
                Metric supplied to the test.
        """
        mock_dataset = {
            "train": MagicMock(),
            "val": MagicMock(),
            "test": MagicMock(),
            "original_test": MagicMock(),
        }
        mock_datasets = [mock_dataset]
        mock_get_pbar.return_value = range(1)
        mock_get_training_args.return_value = TrainingArguments(output_dir="test")

        mock_model = MagicMock()
        mock_model.trainer_class.return_value.evaluate.side_effect = (
            NaNValueInModelOutput("NaN detected")
        )
        mock_load_model.return_value = mock_model

        with pytest.raises(
            InvalidBenchmark,
            match="NaN value detected in model outputs, even with mixed precision",
        ):
            finetune(
                model=mock_model,
                datasets=mock_datasets,  # ty: ignore[invalid-argument-type]
                model_config=model_config,
                dataset_config=dataset_config,
                benchmark_config=benchmark_config,
            )


class TestGetTrainingArgs:
    """Test that the `get_training_args` function works as expected."""

    def test_batch_size_default_value(
        self, benchmark_config: BenchmarkConfig, model_config: ModelConfig
    ) -> None:
        """Test that the default value for the batch size is correct.

        Args:
            benchmark_config:
                Benchmark configuration exercised by the test.
            model_config:
                Model configuration exercised by the test.
        """
        args = get_training_args(
            benchmark_config=benchmark_config,
            model_config=model_config,
            iteration_idx=0,
            dtype=DataType.FP32,
            batch_size=None,
        )
        assert (
            args.per_device_train_batch_size == benchmark_config.finetuning_batch_size
        )

    @pytest.mark.parametrize(argnames=["batch_size"], argvalues=[(8,), (16,), (32,)])
    def test_both_batch_sizes_are_set(
        self,
        benchmark_config: BenchmarkConfig,
        model_config: ModelConfig,
        batch_size: int,
    ) -> None:
        """Test that both training and eval batch sizes are set.

        Args:
            benchmark_config:
                Benchmark configuration exercised by the test.
            model_config:
                Model configuration exercised by the test.
            batch_size:
                Batch size supplied to the test.
        """
        args = get_training_args(
            benchmark_config=benchmark_config,
            model_config=model_config,
            iteration_idx=0,
            dtype=DataType.FP32,
            batch_size=batch_size,
        )
        assert args.per_device_train_batch_size == batch_size
        assert args.per_device_eval_batch_size == batch_size

    @pytest.mark.parametrize(
        argnames=["progress_bar", "expected_disable_tqdm"],
        argvalues=[(True, False), (False, True)],
    )
    def test_disable_tqdm(
        self,
        benchmark_config: BenchmarkConfig,
        model_config: ModelConfig,
        progress_bar: bool,
        expected_disable_tqdm: bool,
    ) -> None:
        """Test that the disable tqdm option is correct.

        Args:
            benchmark_config:
                Benchmark configuration exercised by the test.
            model_config:
                Model configuration exercised by the test.
            progress_bar:
                Progress bar supplied to the test.
            expected_disable_tqdm:
                Expected disable tqdm for this case.
        """
        old_progress_bar = benchmark_config.progress_bar
        benchmark_config.progress_bar = progress_bar
        args = get_training_args(
            benchmark_config=benchmark_config,
            model_config=model_config,
            iteration_idx=0,
            dtype=DataType.FP32,
            batch_size=None,
        )
        assert args.disable_tqdm == expected_disable_tqdm
        benchmark_config.progress_bar = old_progress_bar

    @pytest.mark.parametrize(
        argnames=["datatype", "expected_fp16", "expected_bf16"],
        argvalues=[
            (DataType.FP32, False, False),
            (DataType.FP16, True, False),
            (DataType.BF16, False, True),
        ],
    )
    def test_dtype(
        self,
        benchmark_config: BenchmarkConfig,
        model_config: ModelConfig,
        datatype: DataType,
        expected_fp16: bool,
        expected_bf16: bool,
    ) -> None:
        """Test that the fp16 and bf16 arguments have been correctly set.

        Args:
            benchmark_config:
                Benchmark configuration exercised by the test.
            model_config:
                Model configuration exercised by the test.
            datatype:
                Datatype supplied to the test.
            expected_fp16:
                Expected fp16 for this case.
            expected_bf16:
                Expected bf16 for this case.
        """
        args = get_training_args(
            benchmark_config=benchmark_config,
            model_config=model_config,
            iteration_idx=0,
            dtype=datatype,
            batch_size=None,
        )
        assert args.fp16 == expected_fp16
        assert args.bf16 == expected_bf16

    @pytest.mark.parametrize(
        argnames=["batch_size", "expected_gradient_accumulation_steps"],
        argvalues=[(1, 32), (2, 16), (4, 8), (8, 4), (16, 2), (32, 1)],
    )
    def test_gradient_accumulation(
        self,
        benchmark_config: BenchmarkConfig,
        model_config: ModelConfig,
        batch_size: int,
        expected_gradient_accumulation_steps: int,
    ) -> None:
        """Test that the gradient accumulation is correct.

        Args:
            benchmark_config:
                Benchmark configuration exercised by the test.
            model_config:
                Model configuration exercised by the test.
            batch_size:
                Batch size supplied to the test.
            expected_gradient_accumulation_steps:
                Expected gradient accumulation steps for this case.
        """
        args = get_training_args(
            benchmark_config=benchmark_config,
            model_config=model_config,
            iteration_idx=0,
            dtype=DataType.FP32,
            batch_size=batch_size,
        )
        assert args.gradient_accumulation_steps == expected_gradient_accumulation_steps

    @pytest.mark.parametrize(
        argnames=["verbose", "expected_logging_strategy"],
        argvalues=[(True, IntervalStrategy.STEPS), (False, IntervalStrategy.NO)],
    )
    def test_logging_strategy(
        self,
        benchmark_config: BenchmarkConfig,
        model_config: ModelConfig,
        verbose: bool,
        expected_logging_strategy: IntervalStrategy,
    ) -> None:
        """Test that the logging strategy is correct.

        Args:
            benchmark_config:
                Benchmark configuration exercised by the test.
            model_config:
                Model configuration exercised by the test.
            verbose:
                Verbose supplied to the test.
            expected_logging_strategy:
                Expected logging strategy for this case.
        """
        old_verbose = benchmark_config.verbose
        benchmark_config.verbose = verbose
        args = get_training_args(
            benchmark_config=benchmark_config,
            model_config=model_config,
            iteration_idx=0,
            dtype=DataType.FP32,
            batch_size=None,
        )
        assert args.logging_strategy == expected_logging_strategy
        benchmark_config.verbose = old_verbose

    @pytest.mark.parametrize(
        argnames=["device_name", "expected_optim"],
        argvalues=[
            ("cuda", OptimizerNames.ADAMW_TORCH_FUSED),
            ("cuda:0", OptimizerNames.ADAMW_TORCH_FUSED),
            ("mps", OptimizerNames.ADAMW_TORCH_FUSED),
            ("mps:0", OptimizerNames.ADAMW_TORCH_FUSED),
            ("cpu", OptimizerNames.ADAMW_TORCH),
        ],
    )
    def test_optim(
        self,
        benchmark_config: BenchmarkConfig,
        model_config: ModelConfig,
        device_name: str,
        expected_optim: OptimizerNames,
    ) -> None:
        """Test that the optimizer is selected based on the target device.

        Args:
            benchmark_config:
                Benchmark configuration exercised by the test.
            model_config:
                Model configuration exercised by the test.
            device_name:
                Device name supplied to the test.
            expected_optim:
                Expected optimizer for this device.
        """
        old_device = benchmark_config.device
        benchmark_config.device = torch.device(device_name)
        try:
            args = get_training_args(
                benchmark_config=benchmark_config,
                model_config=model_config,
                iteration_idx=0,
                dtype=DataType.FP32,
                batch_size=None,
            )
            assert args.optim == expected_optim
        finally:
            benchmark_config.device = old_device

    def test_return_type(
        self, benchmark_config: BenchmarkConfig, model_config: ModelConfig
    ) -> None:
        """Test that the return type is correct.

        Args:
            benchmark_config:
                Benchmark configuration exercised by the test.
            model_config:
                Model configuration exercised by the test.
        """
        args = get_training_args(
            benchmark_config=benchmark_config,
            model_config=model_config,
            iteration_idx=0,
            dtype=DataType.FP32,
            batch_size=None,
        )
        assert isinstance(args, TrainingArguments)

    def test_save_and_logging_defaults(
        self,
        monkeypatch: pytest.MonkeyPatch,
        benchmark_config: BenchmarkConfig,
        model_config: ModelConfig,
    ) -> None:
        """Save only the best model weights and disable NaN/Inf log filtering.

        Args:
            monkeypatch:
                Pytest fixture for isolating environment variables.
            benchmark_config:
                Benchmark configuration exercised by the test.
            model_config:
                Model configuration exercised by the test.
        """
        monkeypatch.delenv("ACCELERATE_USE_FSDP", raising=False)
        monkeypatch.delenv("ACCELERATE_USE_DEEPSPEED", raising=False)
        args = get_training_args(
            benchmark_config=benchmark_config,
            model_config=model_config,
            iteration_idx=0,
            dtype=DataType.FP32,
            batch_size=None,
        )
        assert args.save_strategy == SaveStrategy.BEST
        assert args.save_only_model is True
        assert args.logging_nan_inf_filter is False
        assert args.load_best_model_at_end is True

    @pytest.mark.parametrize(
        argnames=["env_var", "value"],
        argvalues=[
            ("ACCELERATE_USE_FSDP", "true"),
            ("ACCELERATE_USE_FSDP", "1"),
            ("ACCELERATE_USE_FSDP", "yes"),
            ("ACCELERATE_USE_FSDP", "on"),
            ("ACCELERATE_USE_DEEPSPEED", "true"),
            ("ACCELERATE_USE_DEEPSPEED", "1"),
            ("ACCELERATE_USE_DEEPSPEED", "yes"),
            ("ACCELERATE_USE_DEEPSPEED", "on"),
        ],
    )
    def test_save_only_model_disabled_for_distributed_env_vars(
        self,
        monkeypatch: pytest.MonkeyPatch,
        benchmark_config: BenchmarkConfig,
        model_config: ModelConfig,
        env_var: str,
        value: str,
    ) -> None:
        """Disable `save_only_model` when FSDP or DeepSpeed env vars are truthy.

        Args:
            monkeypatch:
                Pytest fixture for setting environment variables.
            benchmark_config:
                Benchmark configuration exercised by the test.
            model_config:
                Model configuration exercised by the test.
            env_var:
                Name of the Accelerate distributed backend environment variable.
            value:
                Truthy string value to assign to the environment variable.
        """
        monkeypatch.delenv("ACCELERATE_USE_FSDP", raising=False)
        monkeypatch.delenv("ACCELERATE_USE_DEEPSPEED", raising=False)
        monkeypatch.setenv(env_var, value)
        if env_var == "ACCELERATE_USE_DEEPSPEED":
            monkeypatch.setattr(
                "accelerate.utils.DeepSpeedPlugin",
                lambda **kwargs: SimpleNamespace(
                    set_mixed_precision=lambda *args: None,
                    set_deepspeed_weakref=lambda: None,
                ),
            )
        args = get_training_args(
            benchmark_config=benchmark_config,
            model_config=model_config,
            iteration_idx=0,
            dtype=DataType.FP32,
            batch_size=None,
        )
        assert args.save_only_model is False

    @pytest.mark.parametrize(
        argnames=["mode"],
        argvalues=[
            ("shared_deepspeed_plugin",),
            ("shared_fsdp_plugin",),
            ("resolved_deepspeed_plugin",),
            ("resolved_fsdp_plugin_args",),
        ],
    )
    def test_save_only_model_disabled_for_resolved_plugins(
        self,
        monkeypatch: pytest.MonkeyPatch,
        benchmark_config: BenchmarkConfig,
        model_config: ModelConfig,
        mode: str,
    ) -> None:
        """Disable `save_only_model` when FSDP or DeepSpeed plugins are resolved.

        Args:
            monkeypatch:
                Pytest fixture for simulating resolved distributed plugins.
            benchmark_config:
                Benchmark configuration exercised by the test.
            model_config:
                Model configuration exercised by the test.
            mode:
                Which plugin resolution path to exercise.
        """
        monkeypatch.delenv("ACCELERATE_USE_FSDP", raising=False)
        monkeypatch.delenv("ACCELERATE_USE_DEEPSPEED", raising=False)
        if mode == "shared_deepspeed_plugin":
            monkeypatch.setitem(
                AcceleratorState._shared_state, "deepspeed_plugin", object()
            )
        elif mode == "shared_fsdp_plugin":
            monkeypatch.setitem(AcceleratorState._shared_state, "fsdp_plugin", object())
        elif mode == "resolved_fsdp_plugin_args":
            monkeypatch.setattr(
                TrainingArguments,
                "_process_fsdp_args",
                lambda self: {"fsdp_version": 2},
            )
        else:
            original_post_init = TrainingArguments.__post_init__

            def post_init_with_deepspeed_plugin(self: TrainingArguments) -> None:
                """Attach a resolved `deepspeed_plugin` during `__post_init__`.

                Args:
                    self:
                        The `TrainingArguments` instance being initialised.
                """
                original_post_init(self)
                self.deepspeed_plugin = object()  # ty: ignore[invalid-assignment]

            monkeypatch.setattr(
                TrainingArguments, "__post_init__", post_init_with_deepspeed_plugin
            )

        args = get_training_args(
            benchmark_config=benchmark_config,
            model_config=model_config,
            iteration_idx=0,
            dtype=DataType.FP32,
            batch_size=None,
        )
        assert args.save_only_model is False

    def test_trainer_reloads_best_checkpoint_without_optimizer_state(
        self,
        monkeypatch: pytest.MonkeyPatch,
        benchmark_config: BenchmarkConfig,
        model_config: ModelConfig,
        tmp_path: Path,
    ) -> None:
        """Reload best step-1 weights at end of training without writing `optimizer.pt`.

        Args:
            monkeypatch:
                Pytest fixture for isolating distributed environment variables.
            benchmark_config:
                Benchmark configuration exercised by the test.
            model_config:
                Model configuration exercised by the test.
            tmp_path:
                Temporary directory for trainer checkpoints.
        """
        monkeypatch.delenv("ACCELERATE_USE_FSDP", raising=False)
        monkeypatch.delenv("ACCELERATE_USE_DEEPSPEED", raising=False)

        class ToyScalarModel(torch.nn.Module):
            """Single-parameter quadratic regression model for checkpoint tests."""

            def __init__(self) -> None:
                """Initialise the single scalar weight to zero."""
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor([0.0]))

            def forward(
                self, x: torch.Tensor, labels: torch.Tensor | None = None
            ) -> dict[str, torch.Tensor]:
                """Compute scalar prediction and optional MSE loss.

                Args:
                    x:
                        Input tensor of shape `(batch_size,)`.
                    labels (optional):
                        Target tensor of shape `(batch_size,)`. Defaults to None.

                Returns:
                    Dictionary with `"logits"` and, when labels are provided, `"loss"`.
                """
                logits = self.weight * x
                output: dict[str, torch.Tensor] = {"logits": logits}
                if labels is not None:
                    output["loss"] = ((logits - labels) ** 2).mean()
                return output

        step_weights: dict[int, float] = {}

        class RecordWeightsCallback(TrainerCallback):
            """Record the model scalar weight after each evaluation step."""

            def on_evaluate(
                self,
                args: TrainingArguments,
                state: TrainerState,
                control: TrainerControl,
                **kwargs: object,
            ) -> None:
                """Snapshot the model's weight at the current global step.

                Args:
                    args:
                        Trainer arguments.
                    state:
                        Current trainer state.
                    control:
                        Trainer control object.
                    **kwargs:
                        Callback keyword arguments including `model`.
                """
                model_obj = kwargs["model"]
                assert isinstance(model_obj, ToyScalarModel)
                step_weights[state.global_step] = float(
                    model_obj.weight.detach().item()
                )

        cpu_config = replace(
            benchmark_config, device=torch.device("cpu"), progress_bar=False
        )
        local_model_config = replace(
            model_config, model_cache_dir=str(tmp_path / "checkpoints")
        )
        args = get_training_args(
            benchmark_config=cpu_config,
            model_config=local_model_config,
            iteration_idx=0,
            dtype=DataType.FP32,
            batch_size=1,
        )
        args.max_steps = 2
        args.eval_steps = 1
        args.save_steps = 1
        args.gradient_accumulation_steps = 1
        args.learning_rate = 1.0
        args.warmup_steps = 0

        # Train pushes weight upward toward 10.0 (+1.0 per AdamW step); validation
        # targets 1.0 so step 1 achieves near-zero eval loss and step 2 overshoots.
        train_dataset = Dataset.from_dict({"x": [1.0, 1.0], "labels": [10.0, 10.0]})
        eval_dataset = Dataset.from_dict({"x": [1.0], "labels": [1.0]})

        model = ToyScalarModel()
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=default_data_collator,
            callbacks=[RecordWeightsCallback()],
        )
        trainer.train()

        assert 1 in step_weights
        assert 2 in step_weights
        assert step_weights[2] > step_weights[1]
        assert trainer.state.best_model_checkpoint is not None
        assert Path(trainer.state.best_model_checkpoint).name == "checkpoint-1"

        checkpoint_dirs = sorted(
            path.name for path in (tmp_path / "checkpoints").glob("checkpoint-*")
        )
        assert checkpoint_dirs == ["checkpoint-1"]
        assert list((tmp_path / "checkpoints").rglob("optimizer.pt")) == []
        assert float(model.weight.detach().item()) == pytest.approx(step_weights[1])
        assert float(model.weight.detach().item()) != pytest.approx(step_weights[2])

    @pytest.mark.parametrize(
        argnames=["device_name", "expected_use_cpu"],
        argvalues=[("cuda", False), ("mps", False), ("cpu", True)],
    )
    def test_use_cpu(
        self,
        benchmark_config: BenchmarkConfig,
        model_config: ModelConfig,
        device_name: str,
        expected_use_cpu: bool,
    ) -> None:
        """Test that the use_cpu argument is correct.

        Args:
            benchmark_config:
                Benchmark configuration exercised by the test.
            model_config:
                Model configuration exercised by the test.
            device_name:
                Device name supplied to the test.
            expected_use_cpu:
                Expected use cpu for this case.
        """
        old_device = benchmark_config.device
        benchmark_config.device = torch.device(device_name)
        args = get_training_args(
            benchmark_config=benchmark_config,
            model_config=model_config,
            iteration_idx=0,
            dtype=DataType.FP32,
            batch_size=None,
        )
        assert args.use_cpu == expected_use_cpu
        benchmark_config.device = old_device


class TestRemoveExtraTensorsFromLogits:
    """Test that the `remove_extra_tensors_from_logits` function works as expected."""

    def test_remove_extra_tensors_from_logits_single_tensor(self) -> None:
        """Test that single tensor logits are returned unchanged."""
        logits = torch.randn(2, 3)
        labels = torch.randint(0, 3, (2,))

        result = remove_extra_tensors_from_logits(logits=logits, labels=labels)

        assert torch.equal(result, logits)  # ty: ignore[invalid-argument-type]

    def test_remove_extra_tensors_from_logits_tuple(self) -> None:
        """Test removal of extra tensors from tuple logits."""
        logits = (torch.randn(2, 3), (torch.randn(2, 3), torch.randn(2, 3)))
        labels = torch.randint(0, 3, (2,))

        result = remove_extra_tensors_from_logits(
            logits=logits,  # ty: ignore[invalid-argument-type]
            labels=labels,
        )

        assert torch.equal(result, logits[0])  # ty: ignore[invalid-argument-type]
