"""Public encoder benchmark regressions for weight ownership and result metadata."""

import collections.abc as c
import gc
import typing as t
import weakref
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
import torch
from datasets import Dataset, DatasetDict
from sklearn.metrics import f1_score, matthews_corrcoef
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    EvalPrediction,
    PreTrainedTokenizerFast,
    Trainer,
    default_data_collator,
)
from transformers.trainer_utils import TrainOutput

from euroeval.benchmark_modules import BenchmarkModule
from euroeval.benchmarker import Benchmarker
from euroeval.data_models import BenchmarkConfig, DatasetConfig, ModelConfig
from euroeval.enums import DataType, Device, InferenceBackend, ModelType
from euroeval.finetuning import finetune_single_iteration, get_training_args
from euroeval.tasks import SPEED


@pytest.mark.parametrize(
    ("supported", "checkpointing_kwargs"),
    [(True, None), (True, {"debug": True}), (False, None)],
)
def test_finetuning_checkpointing_preserves_training(
    benchmark_config: BenchmarkConfig,
    dataset_config: DatasetConfig,
    model_config: ModelConfig,
    tmp_path: Path,
    supported: bool,
    checkpointing_kwargs: dict[str, object] | None,
) -> None:
    """Recompute activations without changing dropout training or unsupported models.

    Args:
        benchmark_config: Benchmark settings to specialise for CPU training.
        dataset_config: Classification metric configuration.
        model_config: Model cache configuration.
        tmp_path: Isolated training outputs.
        supported: Whether the model advertises checkpointing support.
        checkpointing_kwargs: Optional caller-provided checkpointing options.
    """
    baseline = TinyEncoder(trainer_class=Trainer)
    candidate = TinyEncoder(trainer_class=Trainer)
    candidate.module.load_state_dict(state_dict=baseline.module.state_dict())
    baseline.module.supports_gradient_checkpointing = False
    candidate.module.supports_gradient_checkpointing = supported
    initial = {
        name: parameter.detach().clone()
        for name, parameter in baseline.module.named_parameters()
    }
    dataset = Dataset.from_dict(
        {
            "input_ids": [[2, 1, 0, 0], [1, 2, 0, 0]],
            "attention_mask": [[1, 1, 0, 0], [1, 1, 0, 0]],
            "labels": [0, 1],
        }
    )
    splits = DatasetDict(
        {name: dataset for name in ["train", "val", "test", "original_test"]}
    )
    config = replace(benchmark_config, device=torch.device("cpu"), progress_bar=False)
    forward_counts = []
    rng_states = []
    losses = []
    for index, encoder in enumerate([baseline, candidate]):
        calls = []

        def observe_forward(module: torch.nn.Module, args: tuple[object, ...]) -> None:
            """Observe train-time feed-forward work through a public torch hook.

            Args:
                module: The observed intermediate feed-forward projection.
                args: Inputs that are deliberately not retained.
            """
            if module.training:
                calls.append(None)

        layer = next(
            module
            for module in encoder.module.modules()
            if isinstance(module, torch.nn.Linear)
            and module.out_features == encoder.module.config.intermediate_size
        )
        handle = layer.register_forward_pre_hook(hook=observe_forward)
        training_config = replace(
            model_config, model_cache_dir=str(tmp_path / str(index))
        )
        arguments = get_training_args(
            benchmark_config=config,
            model_config=training_config,
            iteration_idx=0,
            dtype=DataType.FP32,
            batch_size=2,
        )
        arguments.gradient_checkpointing_kwargs = checkpointing_kwargs
        arguments.warmup_steps = 0
        scores = finetune_single_iteration(
            model=t.cast(BenchmarkModule, encoder),
            dataset=splits,
            training_args=arguments,
            model_config=training_config,
            dataset_config=dataset_config,
            benchmark_config=config,
        )
        handle.remove()
        forward_counts.append(len(calls))
        rng_states.append(torch.get_rng_state())
        losses.append(scores["test_loss"])

    assert forward_counts[0] > 0
    if supported:
        assert forward_counts[1] > forward_counts[0]
    else:
        assert forward_counts[1] == forward_counts[0]
    assert any(
        not torch.equal(initial[name], parameter)
        for name, parameter in baseline.module.named_parameters()
    )
    for actual, expected in zip(
        candidate.module.parameters(), baseline.module.parameters(), strict=True
    ):
        torch.testing.assert_close(actual=actual, expected=expected)
    torch.testing.assert_close(actual=rng_states[1], expected=rng_states[0])
    assert losses[1] == pytest.approx(losses[0])


class TinyEncoder:
    """Supply the encoder contract with real local model and tokeniser resources."""

    data_collator = staticmethod(default_data_collator)
    generative_type = None

    def __init__(self, trainer_class: type[Trainer]) -> None:
        """Create a CPU encoder without accessing the Hub.

        Args:
            trainer_class: Trainer implementation used for real optimisation.
        """
        config = BertConfig(
            vocab_size=101,
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            max_position_embeddings=8,
        )
        config.num_labels = 2
        self.module = BertForSequenceClassification(config=config)
        self.tokeniser = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(
                WordLevel(vocab={"[PAD]": 0, "[UNK]": 1, "good": 2}, unk_token="[UNK]")
            ),
            pad_token="[PAD]",
            unk_token="[UNK]",
            model_max_length=self.module.config.max_position_embeddings,
        )
        self.trainer_class = trainer_class
        self.num_params = sum(
            parameter.numel() for parameter in self.module.parameters()
        )
        self.vocab_size = self.tokeniser.vocab_size
        self.model_max_length = self.tokeniser.model_max_length

    def compute_metrics(
        self, prediction: EvalPrediction, dataset: Dataset | None = None
    ) -> dict[str, float]:
        """Compute genuine classification metrics from model predictions.

        Args:
            prediction: Predictions and reference labels from Trainer.
            dataset: Optional original dataset, not needed for classification.

        Returns:
            Matthews correlation and macro F1 scores.
        """
        labels = prediction.label_ids
        predicted = np.argmax(prediction.predictions, axis=-1)
        return {
            "mcc": float(matthews_corrcoef(y_true=labels, y_pred=predicted)),
            "macro_f1": float(
                f1_score(y_true=labels, y_pred=predicted, average="macro")
            ),
        }

    def get_pytorch_module(self) -> BertForSequenceClassification:
        """Return the owned trainable model.

        Returns:
            The real CPU BERT classifier.
        """
        return self.module

    def get_tokeniser(self) -> PreTrainedTokenizerFast:
        """Return the real fast tokeniser.

        Returns:
            The local tokeniser.
        """
        return self.tokeniser

    def prepare_datasets(
        self, datasets: c.Sequence[DatasetDict], **kwargs: object
    ) -> c.Sequence[DatasetDict]:
        """Return already tokenised training and evaluation datasets.

        Args:
            datasets: Real datasets containing the model input columns.
            **kwargs: Task information, unused for already tokenised inputs.

        Returns:
            The tokenised datasets.
        """
        return datasets


@pytest.mark.parametrize("fail_first_train", [False, True])
def test_public_benchmark_releases_encoder_weights(
    dataset_config: DatasetConfig,
    model_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fail_first_train: bool,
) -> None:
    """Release earlier real weights across repetitions and an optional OOM retry.

    Args:
        dataset_config: Classification dataset configuration.
        model_config: Model configuration fixture.
        monkeypatch: Dependency replacement fixture.
        tmp_path: Isolated cache and result directory.
        fail_first_train: Whether to exercise batch-size reduction after OOM.
    """
    factory = EncoderFactory(fail_first_train=fail_first_train)
    dataset = Dataset.from_dict(
        {
            "input_ids": [[2, 1, 0, 0], [1, 2, 0, 0]],
            "attention_mask": [[1, 1, 0, 0], [1, 1, 0, 0]],
            "labels": [0, 1],
        }
    )
    splits = DatasetDict(
        {name: dataset for name in ["train", "val", "test", "original_test"]}
    )
    monkeypatch.setattr("euroeval.benchmarker.load_model", factory)
    monkeypatch.setattr("euroeval.finetuning.load_model", factory)
    monkeypatch.setattr("euroeval.benchmarker.load_data", lambda **kwargs: [splits] * 2)
    benchmarker = local_benchmarker(
        dataset_config=dataset_config,
        model_config=model_config,
        monkeypatch=monkeypatch,
        tmp_path=tmp_path,
    )

    results = benchmarker.benchmark(model=model_config.model_id)

    assert len(results) == 1
    result = results[0]
    assert (
        result.num_model_parameters,
        result.max_sequence_length,
        result.vocabulary_size,
    ) == factory.metadata
    assert result.generative_type is None
    assert not result.generative
    raw_scores = result.results["raw"]
    assert isinstance(raw_scores, list)
    assert len(raw_scores) == 2
    for scores in raw_scores:
        mcc = scores["test_mcc"]
        macro_f1 = scores["test_macro_f1"]
        assert isinstance(mcc, float)
        assert isinstance(macro_f1, float)
        assert -1 <= mcc <= 1
        assert 0 <= macro_f1 <= 1
    assert len(factory.training_weights) == len(factory.initial_weights)
    for initial, trained in zip(
        factory.initial_weights, factory.training_weights, strict=True
    ):
        torch.testing.assert_close(actual=trained, expected=initial)


class EncoderFactory:
    """Load fresh encoders only after prior weights have become collectible."""

    def __init__(self, fail_first_train: bool) -> None:
        """Set up weak ownership observations and optional OOM injection.

        Args:
            fail_first_train: Whether the first training attempt raises an OOM.
        """
        self.fail_first_train = fail_first_train
        self.parameters: list[weakref.ReferenceType[torch.nn.Parameter]] = []
        self.modules: list[weakref.ReferenceType[BertForSequenceClassification]] = []
        self.initial_weights: list[torch.Tensor] = []
        self.training_weights: list[torch.Tensor] = []
        self.metadata: tuple[int, int, int] | None = None

    def __call__(self, **kwargs: object) -> TinyEncoder:
        """Check released resources before allocating replacement weights.

        Args:
            **kwargs: Model-loading configuration supplied by the benchmark.

        Returns:
            A fresh encoder backed by a real torch module.
        """
        gc.collect()
        assert all(parameter() is None for parameter in self.parameters), (
            "Previous encoder weights are still live before replacement allocation"
        )
        assert all(module() is None for module in self.modules), (
            "Previous encoder module is still live before replacement allocation"
        )
        factory = self

        class ObservedTrainer(Trainer):
            """Observe initial weights and otherwise perform real CPU training."""

            def train(
                self,
                resume_from_checkpoint: str | bool | None = None,
                trial: object = None,
                ignore_keys_for_eval: list[str] | None = None,
                **kwargs: object,
            ) -> TrainOutput:
                """Record numerical starting weights and optionally fail once.

                Args:
                    resume_from_checkpoint: Optional checkpoint to resume.
                    trial: Optional hyperparameter search trial.
                    ignore_keys_for_eval: Outputs to exclude from evaluation.
                    **kwargs: Additional Trainer training arguments.

                Returns:
                    The real Trainer optimisation result.

                Raises:
                    torch.OutOfMemoryError: If the first attempt should fail.
                """
                factory.training_weights.append(
                    next(self.model.parameters()).detach().clone()
                )
                if factory.fail_first_train:
                    factory.fail_first_train = False
                    raise torch.OutOfMemoryError("CUDA out of memory")
                return super().train(
                    resume_from_checkpoint=resume_from_checkpoint,
                    trial=trial,
                    ignore_keys_for_eval=ignore_keys_for_eval,
                    **kwargs,
                )

        encoder = TinyEncoder(trainer_class=ObservedTrainer)
        parameter = next(encoder.module.parameters())
        with torch.no_grad():
            parameter.fill_(0.01 * (len(self.initial_weights) + 1))
        self.parameters.append(weakref.ref(parameter))
        self.modules.append(weakref.ref(encoder.module))
        self.initial_weights.append(parameter.detach().clone())
        if self.metadata is None:
            self.metadata = (
                encoder.num_params,
                encoder.module.config.max_position_embeddings,
                encoder.tokeniser.vocab_size,
            )
        return encoder


def local_benchmarker(
    dataset_config: DatasetConfig,
    model_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Benchmarker:
    """Configure a public CPU benchmark with local model-discovery dependencies.

    Args:
        dataset_config: Dataset to evaluate.
        model_config: Model discovery configuration.
        monkeypatch: Dependency replacement fixture.
        tmp_path: Isolated cache and result directory.

    Returns:
        A benchmarker retaining actual planning, scoring and finetuning paths.
    """
    config = replace(
        model_config,
        model_type=ModelType.ENCODER,
        inference_backend=InferenceBackend.TRANSFORMERS,
        model_cache_dir=str(tmp_path / "model"),
    )
    monkeypatch.setattr(
        "euroeval.benchmarker.internet_connection_available", lambda: False
    )
    benchmarker = Benchmarker(
        dataset=dataset_config,
        device=Device.CPU,
        num_iterations=2,
        finetuning_batch_size=2,
        save_results=False,
        force=True,
        raise_errors=True,
        progress_bar=False,
        clear_model_cache=False,
        cache_dir=str(tmp_path),
    )
    benchmark_config = replace(benchmarker.benchmark_config, num_iterations=2)
    monkeypatch.setattr(
        benchmarker, "_build_benchmark_config", lambda **kwargs: benchmark_config
    )
    monkeypatch.setattr(benchmarker, "results_path", tmp_path / "results.jsonl")
    monkeypatch.setattr(benchmarker, "_fetch_model_configs", lambda *args: [config])
    monkeypatch.setattr(
        benchmarker,
        "_create_model_dataset_mapping",
        lambda *args: {config: [dataset_config]},
    )
    return benchmarker


def test_public_encoder_speed_uses_post_inference_metadata(
    dataset_config: DatasetConfig,
    model_config: ModelConfig,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Preserve metadata changes made while speed inference prepares an encoder.

    Args:
        dataset_config: Dataset configuration fixture.
        model_config: Model configuration fixture.
        monkeypatch: Dependency replacement fixture.
        tmp_path: Isolated cache and result directory.
    """
    encoder = TinyEncoder(trainer_class=Trainer)
    speed_dataset = DatasetConfig(
        name="encoder-speed",
        pretty_name="Encoder speed",
        source="local-speed",
        task=SPEED,
        languages=dataset_config.languages,
    )

    def measure_speed(
        model: TinyEncoder, benchmark_config: BenchmarkConfig
    ) -> list[dict[str, float]]:
        """Exercise real inference with an adjusted effective context length.

        Args:
            model: Encoder whose metadata may change during inference preparation.
            benchmark_config: Benchmark repetition configuration.

        Returns:
            Throughput records for each iteration.
        """
        model.model_max_length = model.module.config.max_position_embeddings // 2
        inputs = torch.ones((1, model.model_max_length), dtype=torch.long)
        scores = []
        for _ in range(benchmark_config.num_iterations):
            start = perf_counter()
            with torch.inference_mode():
                model.module(input_ids=inputs)
            speed = inputs.numel() / (perf_counter() - start)
            start = perf_counter()
            with torch.inference_mode():
                model.module(input_ids=inputs[:, :1])
            short_speed = 1 / (perf_counter() - start)
            scores.append({"test_speed": speed, "test_speed_short": short_speed})
        return scores

    monkeypatch.setattr("euroeval.benchmarker.load_model", lambda **kwargs: encoder)
    monkeypatch.setattr("euroeval.benchmarker.benchmark_speed", measure_speed)
    benchmarker = local_benchmarker(
        dataset_config=speed_dataset,
        model_config=model_config,
        monkeypatch=monkeypatch,
        tmp_path=tmp_path,
    )

    results = benchmarker.benchmark(model=model_config.model_id)

    assert len(results) == 1
    assert results[0].max_sequence_length == encoder.model_max_length
    assert results[0].num_model_parameters == encoder.num_params
    assert results[0].vocabulary_size == encoder.tokeniser.vocab_size
    assert results[0].generative_type is None
