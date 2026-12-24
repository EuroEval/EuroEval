"""Unit tests for the `hf` module."""

import collections.abc as c
import dataclasses
import datetime
import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from datasets import Dataset, DatasetDict
from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError
from huggingface_hub.hf_api import HfApi
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BigBirdConfig,
    BigBirdForSequenceClassification,
    FNetConfig,
    FNetForQuestionAnswering,
    FNetForSequenceClassification,
    MPNetConfig,
    MPNetForSequenceClassification,
    NystromformerConfig,
    NystromformerForSequenceClassification,
    ReformerConfig,
    ReformerForSequenceClassification,
    RobertaConfig,
    RobertaForTokenClassification,
)
from transformers.models.xlm_roberta import (
    XLMRobertaConfig,
    XLMRobertaForQuestionAnswering,
)
from transformers.tokenization_utils_fast import PreTrainedTokenizerFast

from euroeval.benchmark_modules.hf import (
    HuggingFaceEncoderModel,
    _load_model_from_pretrained,
    align_model_and_tokeniser,
    get_dtype,
    get_model_release_date,
    get_model_repo_info,
    setup_model_for_question_answering,
)
from euroeval.constants import PADDING_INVARIANT_ENCODER_MODEL_TYPES
from euroeval.data_models import BenchmarkConfig, DatasetConfig, ModelConfig, Task
from euroeval.enums import TaskGroup
from euroeval.exceptions import InvalidModel
from euroeval.model_loading import load_model
from euroeval.tasks import NER, RC, SENT, SUMM


class TestBPCGating:
    """Tests that BPC scoring is rejected for non-vLLM backends.

    BPC validation happens in load_model() before backend initialization.
    """

    def test_bpc_rejected_for_hf_encoder(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
    ) -> None:
        """BPC scoring raises InvalidModel for HF encoder backend.

        Args:
            model_config:
                Model configuration exercised by the test.
            dataset_config:
                Dataset configuration exercised by the test.
            benchmark_config:
                Benchmark configuration exercised by the test.
        """
        bpc_config = dataclasses.replace(benchmark_config, use_bits_per_character=True)
        with pytest.raises(InvalidModel, match="vLLM backend"):
            load_model(
                model_config=model_config,
                dataset_config=dataset_config,
                benchmark_config=bpc_config,
            )


def test_aligned_collator_never_exceeds_probed_context_limit(
    dataset_config: DatasetConfig, benchmark_config: BenchmarkConfig
) -> None:
    """Collator padding stays within the probed context limit even with an override.

    Regression test: setting `max_context_length=136` on a 130-position model aligns
    the tokeniser to 130; rounding batches to a multiple of 8/32 would pad to 136 and
    raise an `IndexError` in the model's positional embeddings.

    Args:
        dataset_config:
            Dataset configuration fixture.
        benchmark_config:
            Benchmark configuration fixture.
    """
    config = MPNetConfig(
        vocab_size=128,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=132,
        pad_token_id=1,
    )
    config.num_labels = 2
    model = MPNetForSequenceClassification(config=config)
    tokeniser = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(
                vocab={"<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3, "word": 4},
                unk_token="<unk>",
            )
        ),
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        model_max_length=136,
    )
    model, tokeniser = align_model_and_tokeniser(
        model=model,
        tokeniser=tokeniser,  # ty: ignore[invalid-argument-type]
        model_max_length=136,
    )
    assert tokeniser.model_max_length == 130

    encoder = object.__new__(HuggingFaceEncoderModel)
    encoder._model = model
    encoder._tokeniser = tokeniser
    encoder.dataset_config = dataset_config
    encoder.benchmark_config = dataclasses.replace(
        benchmark_config, device=torch.device("mps"), max_context_length=136
    )

    collator = encoder.data_collator
    assert getattr(collator, "pad_to_multiple_of", None) is None

    batch = collator(
        [{"input_ids": [4] * 130, "attention_mask": [1] * 130, "label": 0}]
    )
    assert batch["input_ids"].shape == (1, 130)
    with torch.inference_mode():
        outputs = model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        )
    assert outputs.logits.shape == (1, 2)


@pytest.mark.parametrize(
    argnames=["forward_fn"],
    argvalues=[
        (lambda input_ids=None, attention_mask=None: None,),
        (lambda **kwargs: None,),
    ],
    ids=["explicit_attention_mask", "var_keyword_forward"],
)
def test_allowlisted_encoder_uses_dynamic_padding_across_tasks(
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
    forward_fn: c.Callable[..., None],
) -> None:
    """Allowlisted models with `attention_mask` or `**kwargs` use dynamic padding.

    Args:
        dataset_config:
            Dataset configuration fixture.
        benchmark_config:
            Benchmark configuration fixture.
        forward_fn:
            Callable assigned as the model's `forward` method.
    """
    pickle_attempts = 0

    class UnpicklableAllowlistedModel:
        """Record any attempt by `datasets.map` to pickle `self._model`."""

        config = SimpleNamespace(
            label2id={"negative": 0, "positive": 1, "o": 0, "b-per": 1},
            model_type="bert",
            max_position_embeddings=128,
        )
        forward = staticmethod(forward_fn)

        def __reduce__(self) -> tuple:
            """Count serialisation attempts during dataset fingerprinting.

            Raises:
                RuntimeError:
                    Always raised after recording the attempt.
            """
            nonlocal pickle_attempts
            pickle_attempts += 1
            raise RuntimeError("Model should not be pickled during dataset.map")

    tokeniser = _build_wordlevel_tokeniser(model_max_length=128)
    encoder = object.__new__(HuggingFaceEncoderModel)
    encoder._model = UnpicklableAllowlistedModel()  # ty: ignore[invalid-assignment]
    encoder._tokeniser = tokeniser
    encoder.dataset_config = dataset_config
    encoder.benchmark_config = dataclasses.replace(
        benchmark_config, device=torch.device("mps")
    )

    seq_raw = DatasetDict(
        {
            "train": Dataset.from_dict(
                {
                    "text": ["good", "very bad movie today"],
                    "label": ["positive", "negative"],
                }
            )
        }
    )
    seq_prepared = encoder.prepare_dataset(dataset=seq_raw, task=SENT, itr_idx=0)
    assert pickle_attempts == 0
    assert [len(ids) for ids in seq_prepared["train"]["input_ids"]] == [1, 4]
    assert seq_prepared["train"]["label"] == [1, 0]
    assert getattr(encoder.data_collator, "pad_to_multiple_of", None) == 32

    t2t_raw = DatasetDict(
        {"train": Dataset.from_dict({"text": ["good", "very bad movie today"]})}
    )
    encoder.dataset_config = SimpleNamespace(task=SUMM)  # ty: ignore[invalid-assignment]
    t2t_prepared = encoder.prepare_dataset(dataset=t2t_raw, task=SUMM, itr_idx=0)
    assert [len(ids) for ids in t2t_prepared["train"]["input_ids"]] == [1, 4]
    assert getattr(encoder.data_collator, "pad_to_multiple_of", None) == 32

    ner_raw = DatasetDict(
        {
            "train": Dataset.from_dict(
                {
                    "tokens": [["John"], ["John", "visited", "New", "York"]],
                    "labels": [["b-per"], ["b-per", "o", "o", "o"]],
                }
            )
        }
    )
    encoder.dataset_config = SimpleNamespace(task=NER)  # ty: ignore[invalid-assignment]
    ner_prepared = encoder.prepare_dataset(dataset=ner_raw, task=NER, itr_idx=0)
    assert [len(ids) for ids in ner_prepared["train"]["input_ids"]] == [1, 4]
    assert getattr(encoder.data_collator, "pad_to_multiple_of", None) == 32


def _build_wordlevel_tokeniser(
    model_max_length: int = 128,
    pad_token: str = "[PAD]",
    model_input_names: list[str] | None = None,
) -> PreTrainedTokenizerFast:
    """Create a minimal WordLevel fast tokeniser for unit tests.

    Args:
        model_max_length (optional):
            Maximum sequence length configured on the tokeniser. Defaults to 128.
        pad_token (optional):
            Padding token string. Defaults to ``"[PAD]"``.
        model_input_names (optional):
            Optional override for ``tokeniser.model_input_names``. Defaults to None.

    Returns:
        A configured fast tokeniser instance.
    """
    vocab = {
        "[UNK]": 0,
        pad_token: 1,
        "good": 2,
        "very": 3,
        "bad": 4,
        "movie": 5,
        "today": 6,
        "John": 7,
        "visited": 8,
        "New": 9,
        "York": 10,
        "yesterday": 11,
    }
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    kwargs: dict[str, object] = dict(
        tokenizer_object=backend,
        pad_token=pad_token,
        unk_token="[UNK]",
        model_max_length=model_max_length,
    )
    if model_input_names is not None:
        kwargs["model_input_names"] = model_input_names
    return PreTrainedTokenizerFast(**kwargs)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    argnames=["model_type"],
    argvalues=[("bert",), ("modernbert",)],
    ids=["bert", "modernbert"],
)
def test_allowlisted_qa_encoder_uses_dynamic_padding_and_aligned_collator(
    benchmark_config: BenchmarkConfig, model_type: str
) -> None:
    """Allowlisted QA encoders emit unpadded features and aligned collation.

    Args:
        benchmark_config:
            Benchmark configuration fixture.
        model_type:
            Allowlisted encoder `model_type` string to test.
    """
    qa_dataset_config = SimpleNamespace(task=RC)
    tokeniser = _build_qa_wordlevel_tokeniser(model_max_length=128)
    encoder = object.__new__(HuggingFaceEncoderModel)
    encoder._tokeniser = tokeniser
    encoder.dataset_config = qa_dataset_config  # ty: ignore[invalid-assignment]
    encoder.benchmark_config = dataclasses.replace(
        benchmark_config, device=torch.device("mps")
    )
    encoder._model = SimpleNamespace(  # ty: ignore[invalid-assignment]
        config=SimpleNamespace(max_position_embeddings=128, model_type=model_type),
        forward=lambda input_ids=None, attention_mask=None: None,
    )

    prepared = encoder.prepare_dataset(
        dataset=_build_sample_qa_dataset(), task=RC, itr_idx=0
    )

    train_lengths = [len(ids) for ids in prepared["train"]["input_ids"]]
    test_lengths = [len(ids) for ids in prepared["test"]["input_ids"]]
    offset_lengths = [len(offsets) for offsets in prepared["test"]["offset_mapping"]]

    assert train_lengths[0] < train_lengths[1] < 96
    assert test_lengths[0] < test_lengths[1] < 96
    assert offset_lengths == test_lengths
    assert getattr(encoder.data_collator, "pad_to_multiple_of", None) == 32


def _build_qa_wordlevel_tokeniser(
    model_max_length: int = 128,
    model_input_names: list[str] | None = None,
    padding_side: str = "right",
) -> PreTrainedTokenizerFast:
    """Create a minimal fast WordLevel tokeniser with CLS/SEP for QA tests.

    Args:
        model_max_length (optional):
            Maximum sequence length configured on the tokeniser. Defaults to 128.
        model_input_names (optional):
            Optional override for `tokeniser.model_input_names`. Defaults to None.
        padding_side (optional):
            Padding side configured on the tokeniser. Defaults to ``"right"``.

    Returns:
        A configured fast WordLevel tokeniser supporting question/context pairs.
    """
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "what": 4,
        "capital": 5,
        "is": 6,
        "paris": 7,
        "amsterdam": 8,
        "good": 9,
        "movie": 10,
        "today": 11,
        "yesterday": 12,
    }
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    kwargs: dict[str, object] = dict(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_max_length=model_max_length,
        padding_side=padding_side,
    )
    if model_input_names is not None:
        kwargs["model_input_names"] = model_input_names
    return PreTrainedTokenizerFast(**kwargs)  # ty: ignore[invalid-argument-type]


def _build_sample_qa_dataset() -> DatasetDict:
    """Create a minimal QA `DatasetDict` with short and longer examples.

    Returns:
        A `DatasetDict` with `train` and `test` splits containing varying-length
        QA examples.
    """
    train_rows = {
        "id": ["q1", "q2"],
        "question": ["what", "what is capital"],
        "context": ["paris", "paris is good movie today yesterday amsterdam"],
        "answers": [
            {"text": ["paris"], "answer_start": [0]},
            {"text": ["amsterdam"], "answer_start": [36]},
        ],
    }
    test_rows = {
        "id": ["t1", "t2"],
        "question": ["what", "what is capital"],
        "context": ["paris", "paris is good movie today yesterday amsterdam"],
        "answers": [
            {"text": ["paris"], "answer_start": [0]},
            {"text": ["amsterdam"], "answer_start": [36]},
        ],
    }
    return DatasetDict(
        {"train": Dataset.from_dict(train_rows), "test": Dataset.from_dict(test_rows)}
    )


@pytest.mark.parametrize(
    argnames=["model_type", "model_input_names", "forward_fn"],
    argvalues=[
        (
            "unknown_custom_encoder",
            ["input_ids", "attention_mask"],
            lambda input_ids=None, attention_mask=None: None,
        ),
        ("bert", ["input_ids"], lambda input_ids=None, attention_mask=None: None),
        ("bert", "attention_mask", lambda input_ids=None, attention_mask=None: None),
        ("bert", ["input_ids", "attention_mask"], None),
        ("bert", ["input_ids", "attention_mask"], lambda input_ids=None: None),
    ],
    ids=[
        "unknown_model_type",
        "tokenizer_omits_attention_mask",
        "tokenizer_model_input_names_is_str",
        "missing_forward",
        "forward_omits_attention_mask",
    ],
)
def test_dynamic_padding_fails_closed_on_unsupported_models_or_tokenisers(
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
    model_type: str,
    model_input_names: object,
    forward_fn: object,
) -> None:
    """Incompatible models or tokenisers retain static padding and unrounded collation.

    Args:
        dataset_config:
            Dataset configuration fixture.
        benchmark_config:
            Benchmark configuration fixture.
        model_type:
            Configured `model_type` string on the mock model config.
        model_input_names:
            Value assigned to `tokeniser.model_input_names`.
        forward_fn:
            Callable or None assigned as `model.forward`.
    """
    tokeniser = _build_wordlevel_tokeniser(model_max_length=128)
    tokeniser.model_input_names = model_input_names  # ty: ignore[invalid-assignment]
    encoder = object.__new__(HuggingFaceEncoderModel)
    encoder._model = SimpleNamespace(  # ty: ignore[invalid-assignment]
        config=SimpleNamespace(
            max_position_embeddings=128,
            model_type=model_type,
            label2id={"negative": 0, "positive": 1},
        ),
        forward=forward_fn,
    )
    encoder._tokeniser = tokeniser
    encoder.dataset_config = dataset_config
    encoder.benchmark_config = dataclasses.replace(
        benchmark_config, device=torch.device("mps")
    )

    raw = DatasetDict(
        {
            "train": Dataset.from_dict(
                {
                    "text": ["good", "very bad movie today"],
                    "label": ["positive", "negative"],
                }
            )
        }
    )
    prepared = encoder.prepare_dataset(dataset=raw, task=SENT, itr_idx=0)
    assert [len(ids) for ids in prepared["train"]["input_ids"]] == [4, 4]
    assert getattr(encoder.data_collator, "pad_to_multiple_of", None) is None


def test_dynamic_padding_fails_closed_when_forward_signature_uninspectable(
    monkeypatch: pytest.MonkeyPatch,
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
) -> None:
    """Uninspectable `model.forward` signatures fall back to static padding.

    Args:
        monkeypatch:
            Pytest fixture for replacing `inspect.signature`.
        dataset_config:
            Dataset configuration fixture.
        benchmark_config:
            Benchmark configuration fixture.
    """
    real_signature = inspect.signature
    uninspectable_forward = lambda input_ids=None, attention_mask=None: None  # noqa: E731

    def _raise_uninspectable(obj: object) -> inspect.Signature:
        """Raise ValueError only for the target uninspectable `forward` callable.

        Args:
            obj:
                Callable object passed to `inspect.signature`.

        Returns:
            The real signature for any callable other than `uninspectable_forward`.

        Raises:
            ValueError:
                Raised when `obj` is `uninspectable_forward`.
        """
        if obj is uninspectable_forward:
            raise ValueError(f"no signature found for {obj!r}")
        return real_signature(obj)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(
        "euroeval.benchmark_modules.hf.inspect.signature", _raise_uninspectable
    )
    tokeniser = _build_wordlevel_tokeniser(model_max_length=128)
    encoder = object.__new__(HuggingFaceEncoderModel)
    encoder._model = SimpleNamespace(  # ty: ignore[invalid-assignment]
        config=SimpleNamespace(
            max_position_embeddings=128,
            model_type="bert",
            label2id={"negative": 0, "positive": 1},
        ),
        forward=uninspectable_forward,
    )
    encoder._tokeniser = tokeniser
    encoder.dataset_config = dataset_config
    encoder.benchmark_config = dataclasses.replace(
        benchmark_config, device=torch.device("mps")
    )

    raw = DatasetDict(
        {
            "train": Dataset.from_dict(
                {
                    "text": ["good", "very bad movie today"],
                    "label": ["positive", "negative"],
                }
            )
        }
    )
    prepared = encoder.prepare_dataset(dataset=raw, task=SENT, itr_idx=0)
    assert [len(ids) for ids in prepared["train"]["input_ids"]] == [4, 4]
    assert getattr(encoder.data_collator, "pad_to_multiple_of", None) is None


@pytest.mark.parametrize(
    argnames=[
        "device_name",
        "tokeniser_max_length",
        "config_max_length",
        "expected_multiple",
    ],
    argvalues=[
        ("mps", 512, 512, 32),
        ("mps", 2048, 2048, 32),
        ("mps", 144, 144, 16),
        ("mps", 136, 136, 8),
        ("mps", 130, 136, None),
        ("mps", 500, 500, None),
        ("mps", 64, 64, 32),
        ("cuda", 512, 512, 8),
        ("cpu", 512, 512, 8),
        ("cpu", 500, 500, None),
    ],
)
def test_encoder_data_collator_pad_to_multiple_of(
    dataset_config: DatasetConfig,
    benchmark_config: BenchmarkConfig,
    device_name: str,
    tokeniser_max_length: int,
    config_max_length: int,
    expected_multiple: int | None,
) -> None:
    """`data_collator` chooses a safe `pad_to_multiple_of` dividing the aligned limit.

    Args:
        dataset_config:
            Dataset configuration fixture.
        benchmark_config:
            Benchmark configuration fixture.
        device_name:
            Target device name for this case.
        tokeniser_max_length:
            Aligned maximum length on the tokeniser.
        config_max_length:
            Maximum position length reported by the model config.
        expected_multiple:
            Expected `pad_to_multiple_of` value on the returned collator.
    """
    tokeniser = _build_wordlevel_tokeniser(model_max_length=tokeniser_max_length)
    encoder = object.__new__(HuggingFaceEncoderModel)
    encoder._tokeniser = tokeniser
    encoder.dataset_config = dataset_config
    encoder.benchmark_config = dataclasses.replace(
        benchmark_config, device=torch.device(device_name)
    )
    encoder._model = SimpleNamespace(  # ty: ignore[invalid-assignment]
        config=SimpleNamespace(
            max_position_embeddings=config_max_length, model_type="bert"
        ),
        forward=lambda input_ids=None, attention_mask=None: None,
    )

    collator = encoder.data_collator
    assert getattr(collator, "pad_to_multiple_of", None) == expected_multiple


def test_encoder_model_exists_propagates_exhausted_rate_limit(
    monkeypatch: pytest.MonkeyPatch, benchmark_config: BenchmarkConfig
) -> None:
    """An exhausted transient Hub failure remains actionable.

    Args:
        monkeypatch:
            Pytest fixture for replacing dependencies during the test.
        benchmark_config:
            Benchmark configuration exercised by the test.
    """
    monkeypatch.setattr(
        "euroeval.benchmark_modules.hf.internet_connection_available", lambda: True
    )
    monkeypatch.setattr("euroeval.benchmark_modules.hf.sleep", lambda _: None)
    error = HfHubHTTPError("rate limited", response=MagicMock(status_code=429))
    with (
        patch.object(HfApi, "list_repo_commits") as mock_list_commits,
        patch.object(HfApi, "model_info", side_effect=error) as mock_model_info,
        pytest.raises(HfHubHTTPError, match="rate limited"),
    ):
        mock_list_commits.return_value = [MagicMock(commit_id="weights")]
        HuggingFaceEncoderModel.model_exists(
            model_id="rate-limit-exhausted-model", benchmark_config=benchmark_config
        )
    assert mock_model_info.call_count == 3


@pytest.mark.parametrize(
    argnames=["repo_files", "expected"],
    argvalues=[
        (["config.json", "model.safetensors"], True),
        (["model.safetensors"], False),
    ],
    ids=["root config.json", "config.json only in a subfolder"],
)
def test_encoder_model_exists_requires_root_config(
    monkeypatch: pytest.MonkeyPatch,
    repo_files: list[str],
    expected: bool,
    benchmark_config: BenchmarkConfig,
) -> None:
    """`HuggingFaceEncoderModel.model_exists` requires a root `config.json`.

    Regression test: this is what keeps it from claiming a repo like Laya's, which
    only ships its config in a subfolder (e.g. `encoder/config.json`).

    Args:
        monkeypatch:
            Pytest fixture for replacing dependencies during the test.
        repo_files:
            Repo files supplied to the test.
        expected:
            Expected value for this test case.
        benchmark_config:
            Benchmark configuration exercised by the test.
    """
    monkeypatch.setattr(
        "euroeval.benchmark_modules.hf.internet_connection_available", lambda: True
    )
    with (
        patch.object(HfApi, "list_repo_commits") as mock_list_commits,
        patch.object(HfApi, "model_info") as mock_model_info,
    ):
        mock_list_commits.return_value = [
            MagicMock(
                commit_id="weights",
                created_at=datetime.datetime(2024, 2, 3, tzinfo=datetime.timezone.utc),
            )
        ]
        mock_model_info.return_value = MagicMock(
            id="test-model",
            tags=["test"],
            pipeline_tag="fill-mask",
            siblings=[MagicMock(rfilename=f) for f in repo_files],
        )
        result = HuggingFaceEncoderModel.model_exists(
            model_id="some-model", benchmark_config=benchmark_config
        )
        assert result == expected


@pytest.mark.parametrize(
    argnames=["status_code", "retry_after", "expected_delay"],
    argvalues=[(429, "17", 17), (503, None, 1)],
    ids=["rate limit", "server error"],
)
def test_encoder_model_exists_retries_transient_hub_error(
    monkeypatch: pytest.MonkeyPatch,
    benchmark_config: BenchmarkConfig,
    status_code: int,
    retry_after: str | None,
    expected_delay: int,
) -> None:
    """Transient Hub failures are retried before model recognition.

    Args:
        monkeypatch:
            Pytest fixture for replacing dependencies during the test.
        benchmark_config:
            Benchmark configuration exercised by the test.
        status_code:
            HTTP status code returned by the Hub.
        retry_after:
            Optional Hub-requested delay.
        expected_delay:
            Delay expected before retrying.
    """
    monkeypatch.setattr(
        "euroeval.benchmark_modules.hf.internet_connection_available", lambda: True
    )
    sleeps: list[int] = []
    monkeypatch.setattr("euroeval.benchmark_modules.hf.sleep", sleeps.append)
    response = MagicMock(
        status_code=status_code,
        headers={"Retry-After": retry_after} if retry_after else {},
    )
    rate_limit = HfHubHTTPError("rate limited", response=response)
    with (
        patch.object(HfApi, "list_repo_commits") as mock_list_commits,
        patch.object(HfApi, "list_repo_files", return_value=["config.json"]),
        patch.object(HfApi, "model_info") as mock_model_info,
    ):
        mock_list_commits.return_value = [MagicMock(commit_id="weights")]
        mock_model_info.side_effect = [
            rate_limit,
            MagicMock(
                pipeline_tag="fill-mask", siblings=[MagicMock(rfilename="config.json")]
            ),
        ]
        assert (
            HuggingFaceEncoderModel.model_exists(
                model_id="rate-limit-success-model", benchmark_config=benchmark_config
            )
            is True
        )
        assert mock_model_info.call_count == 2
    assert sleeps == [expected_delay]


def test_encoder_model_exists_returns_false_for_missing_repository(
    monkeypatch: pytest.MonkeyPatch, benchmark_config: BenchmarkConfig
) -> None:
    """A genuinely missing Hub repository is still recognised as absent.

    Args:
        monkeypatch:
            Pytest fixture for replacing dependencies during the test.
        benchmark_config:
            Benchmark configuration exercised by the test.
    """
    monkeypatch.setattr(
        "euroeval.benchmark_modules.hf.internet_connection_available", lambda: True
    )
    with (
        patch.object(HfApi, "list_repo_commits") as mock_list_commits,
        patch.object(
            HfApi,
            "model_info",
            side_effect=RepositoryNotFoundError("missing", response=MagicMock()),
        ),
    ):
        mock_list_commits.return_value = [MagicMock(commit_id="weights")]
        assert (
            HuggingFaceEncoderModel.model_exists(
                model_id="missing-model", benchmark_config=benchmark_config
            )
            is False
        )


def test_frozen_bert_sequence_classification_dynamic_padding_parity(
    dataset_config: DatasetConfig, benchmark_config: BenchmarkConfig
) -> None:
    """Frozen BERT seq-cls logits and loss match between static and dynamic padding.

    Args:
        dataset_config:
            Dataset configuration fixture.
        benchmark_config:
            Benchmark configuration fixture.
    """
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=128,
        pad_token_id=1,
    )
    config.num_labels = 2
    config.label2id = {"negative": 0, "positive": 1}
    model = BertForSequenceClassification(config=config)
    model.eval()

    tokeniser = _build_wordlevel_tokeniser(model_max_length=128)
    encoder = object.__new__(HuggingFaceEncoderModel)
    encoder._model = model
    encoder._tokeniser = tokeniser
    encoder.dataset_config = dataset_config
    encoder.benchmark_config = dataclasses.replace(
        benchmark_config, device=torch.device("mps")
    )

    texts = ["good", "very bad movie today", " ".join(["movie"] * 70)]
    labels = ["positive", "negative", "positive"]
    raw = DatasetDict({"train": Dataset.from_dict({"text": texts, "label": labels})})

    prepared = encoder.prepare_dataset(dataset=raw, task=SENT, itr_idx=0)
    assert [len(ids) for ids in prepared["train"]["input_ids"]] == [1, 4, 70]

    collator = encoder.data_collator
    assert getattr(collator, "pad_to_multiple_of", None) == 32

    dynamic_rows = [
        {
            key: value
            for key, value in prepared["train"][idx].items()
            if key in {"input_ids", "attention_mask", "token_type_ids", "label"}
        }
        for idx in (0, 1)
    ]
    dynamic_batch = collator(dynamic_rows)
    assert dynamic_batch["input_ids"].shape == (2, 32)

    static_encoded = tokeniser(text=texts, truncation=True, padding=True)
    static_batch = {
        "input_ids": torch.tensor(static_encoded["input_ids"][:2]),
        "attention_mask": torch.tensor(static_encoded["attention_mask"][:2]),
        "labels": torch.tensor([1, 0]),
    }
    assert static_batch["input_ids"].shape == (2, 70)

    with torch.inference_mode():
        dynamic_out = model(
            input_ids=dynamic_batch["input_ids"],
            attention_mask=dynamic_batch["attention_mask"],
            labels=dynamic_batch["labels"],
        )
        static_out = model(
            input_ids=static_batch["input_ids"],
            attention_mask=static_batch["attention_mask"],
            labels=static_batch["labels"],
        )

    assert torch.allclose(dynamic_out.logits, static_out.logits, atol=1e-5)
    assert abs(dynamic_out.loss.item() - static_out.loss.item()) < 1e-5


def test_frozen_roberta_token_classification_dynamic_padding_parity(
    benchmark_config: BenchmarkConfig,
) -> None:
    """Frozen RoBERTa NER logits and loss match between static and dynamic padding.

    Args:
        benchmark_config:
            Benchmark configuration fixture.
    """
    torch.manual_seed(0)
    config = RobertaConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=130,
        pad_token_id=1,
    )
    config.num_labels = 4
    config.label2id = {"o": 0, "b-per": 1, "b-loc": 2, "i-loc": 3}
    model = RobertaForTokenClassification(config=config)
    model.eval()

    tokeniser = _build_wordlevel_tokeniser(model_max_length=128)
    ner_dataset_config = SimpleNamespace(task=NER)

    encoder = object.__new__(HuggingFaceEncoderModel)
    encoder._model = model
    encoder._tokeniser = tokeniser
    encoder.dataset_config = ner_dataset_config  # ty: ignore[invalid-assignment]
    encoder.benchmark_config = dataclasses.replace(
        benchmark_config, device=torch.device("mps")
    )

    tokens = [["John"], ["John", "visited", "New", "York", "yesterday"], ["movie"] * 70]
    labels = [["b-per"], ["b-per", "o", "b-loc", "i-loc", "o"], ["o"] * 70]
    raw = DatasetDict(
        {"train": Dataset.from_dict({"tokens": tokens, "labels": labels})}
    )

    prepared = encoder.prepare_dataset(dataset=raw, task=NER, itr_idx=0)
    assert [len(ids) for ids in prepared["train"]["input_ids"]] == [1, 5, 70]

    collator = encoder.data_collator
    assert getattr(collator, "pad_to_multiple_of", None) == 32

    dynamic_rows = [
        {
            key: value
            for key, value in prepared["train"][idx].items()
            if key in {"input_ids", "attention_mask", "labels"}
        }
        for idx in (0, 1)
    ]
    dynamic_batch = collator(dynamic_rows)
    assert dynamic_batch["input_ids"].shape == (2, 32)
    assert dynamic_batch["labels"].shape == (2, 32)

    static_encoded = tokeniser(
        tokens, is_split_into_words=True, truncation=True, padding=True
    )
    static_labels = [[1] + [-100] * 69, [1, 0, 2, 3, 0] + [-100] * 65]
    static_batch = {
        "input_ids": torch.tensor(static_encoded["input_ids"][:2]),
        "attention_mask": torch.tensor(static_encoded["attention_mask"][:2]),
        "labels": torch.tensor(static_labels),
    }
    assert static_batch["input_ids"].shape == (2, 70)

    with torch.inference_mode():
        dynamic_out = model(
            input_ids=dynamic_batch["input_ids"],
            attention_mask=dynamic_batch["attention_mask"],
            labels=dynamic_batch["labels"],
        )
        static_out = model(
            input_ids=static_batch["input_ids"],
            attention_mask=static_batch["attention_mask"],
            labels=static_batch["labels"],
        )

    dynamic_len = dynamic_batch["input_ids"].shape[1]
    valid_mask = dynamic_batch["attention_mask"].bool()
    assert torch.allclose(
        dynamic_out.logits[valid_mask],
        static_out.logits[:, :dynamic_len][valid_mask],
        atol=1e-5,
    )
    assert abs(dynamic_out.loss.item() - static_out.loss.item()) < 1e-5


def test_generative_model_exists_does_not_require_root_config(
    benchmark_config: BenchmarkConfig,
) -> None:
    """`VLLMModel.model_exists` doesn't require a root `config.json`.

    Regression test: a generative repo without one (e.g. GGUF-only, or using
    Mistral's `params.json` format) must still resolve, since the root-config
    requirement only applies to `HuggingFaceEncoderModel`.

    Args:
        benchmark_config:
            Benchmark configuration exercised by the test.
    """
    from euroeval.benchmark_modules.vllm import VLLMModel  # noqa: PLC0415

    with (
        patch.object(HfApi, "list_repo_commits") as mock_list_commits,
        patch.object(HfApi, "model_info") as mock_model_info,
    ):
        mock_list_commits.return_value = [
            MagicMock(
                commit_id="weights",
                created_at=datetime.datetime(2024, 2, 3, tzinfo=datetime.timezone.utc),
            )
        ]
        mock_model_info.return_value = MagicMock(
            id="test-model", tags=["test"], pipeline_tag="text-generation", siblings=[]
        )
        assert (
            VLLMModel.model_exists(
                model_id="some-generative-model", benchmark_config=benchmark_config
            )
            is True
        )


@pytest.mark.parametrize(
    argnames=["test_device", "dtype_is_set", "bf16_available", "expected"],
    argvalues=[
        ("cpu", True, True, torch.float32),
        ("cpu", True, False, torch.float32),
        ("cpu", False, True, torch.float32),
        ("cpu", False, False, torch.float32),
        ("mps", True, True, torch.float32),
        ("mps", True, False, torch.float32),
        ("mps", False, True, torch.float32),
        ("mps", False, False, torch.float32),
        ("cuda", True, True, "auto"),
        ("cuda", True, False, "auto"),
        ("cuda", False, True, torch.bfloat16),
        ("cuda", False, False, torch.float16),
    ],
)
def test_get_dtype(
    test_device: str, dtype_is_set: bool, bf16_available: bool, expected: torch.dtype
) -> None:
    """Test that the dtype is set correctly.

    Args:
        test_device:
            Test device supplied to the test.
        dtype_is_set:
            Dtype is set supplied to the test.
        bf16_available:
            Bf16 available supplied to the test.
        expected:
            Expected value for this test case.
    """
    assert (
        get_dtype(
            device=torch.device(test_device),
            dtype_is_set=dtype_is_set,
            bf16_available=bf16_available,
        )
        == expected
    )


def test_get_model_release_date_avoids_scanning_every_commit() -> None:
    """A long history is searched, not walked one request per commit.

    Repositories with thousands of commits would otherwise spend the entire
    Hub request budget on the first few models.
    """
    commits = [
        MagicMock(
            commit_id=f"c{i}",
            created_at=datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc)
            + datetime.timedelta(days=i),
        )
        for i in range(60)
    ]
    api = MagicMock()
    api.list_repo_commits.return_value = list(reversed(commits))
    api.list_repo_files.side_effect = lambda repo_id, revision, **kw: (
        ["model.safetensors"] if int(revision[1:]) >= 30 else ["README.md"]
    )

    assert (
        get_model_release_date(api, "org/model", "main", None)
        == commits[30].created_at.date().isoformat()
    )
    assert api.list_repo_files.call_count <= 8


def test_get_model_release_date_does_not_retry_missing_repos() -> None:
    """A repository that does not exist is answered once, not retried."""
    api = MagicMock()
    api.list_repo_commits.side_effect = RepositoryNotFoundError(
        "404", response=MagicMock()
    )

    with patch("euroeval.benchmark_modules.hf.sleep") as mock_sleep:
        assert get_model_release_date(api, "org/model", "main", None) is None

    mock_sleep.assert_not_called()
    assert api.list_repo_commits.call_count == 1


def test_get_model_release_date_handles_hub_errors() -> None:
    """Release-date lookup remains optional when Hub history is unavailable."""
    api = MagicMock()
    api.list_repo_commits.side_effect = OSError("offline")

    with patch("euroeval.benchmark_modules.hf.sleep") as mock_sleep:
        assert get_model_release_date(api, "org/model", "main", None) is None

    assert mock_sleep.call_count == 5, "a connection error should be retried"


def test_get_model_release_date_retries_rate_limited_lookups() -> None:
    """A rate-limited lookup is temporary and must not become "no release date".

    Dating the whole results tree asks the Hub for a lot, and giving up on the
    first 429 is what left most models without a date.
    """
    commit = MagicMock(
        commit_id="weights",
        created_at=datetime.datetime(2024, 2, 3, tzinfo=datetime.timezone.utc),
    )
    api = MagicMock()
    api.list_repo_commits.side_effect = [
        HfHubHTTPError("429 Too Many Requests", response=MagicMock()),
        [commit],
    ]
    api.list_repo_files.return_value = ["model-00001-of-00002.safetensors"]

    with patch("euroeval.benchmark_modules.hf.sleep") as mock_sleep:
        assert get_model_release_date(api, "org/model", "main", None) == "2024-02-03"

    assert mock_sleep.call_count == 1


def test_get_model_release_date_returns_none_without_weights() -> None:
    """A repository without recognized model weights has no inferred release date."""
    api = MagicMock()
    commit = MagicMock(
        commit_id="readme",
        created_at=datetime.datetime(2024, 2, 3, tzinfo=datetime.timezone.utc),
    )
    api.list_repo_commits.return_value = [commit]
    api.list_repo_files.return_value = ["README.md", "optimizer.bin"]

    assert get_model_release_date(api, "org/model", "main", None) is None


@pytest.mark.parametrize(
    "weight_file",
    [
        "pytorch_model.bin",
        "nested/pytorch_model-00001-of-00002.bin",
        "adapter_model.bin",
    ],
)
def test_get_model_release_date_supports_pytorch_weights(weight_file: str) -> None:
    """PyTorch and adapter weight naming conventions count as model weights.

    Args:
        weight_file:
            Weight file supplied to the test.
    """
    api = MagicMock()
    commit = MagicMock(
        commit_id="weights",
        created_at=datetime.datetime(2024, 2, 3, tzinfo=datetime.timezone.utc),
    )
    api.list_repo_commits.return_value = [commit]
    api.list_repo_files.return_value = [weight_file]

    assert get_model_release_date(api, "org/model", "main", None) == "2024-02-03"


def test_get_model_release_date_uses_first_weights_commit() -> None:
    """Repository scaffolding before the weights upload is not a release."""
    api = MagicMock()
    old = MagicMock(
        commit_id="scaffold",
        created_at=datetime.datetime(2024, 1, 1, tzinfo=datetime.timezone.utc),
    )
    released = MagicMock(
        commit_id="weights",
        created_at=datetime.datetime(2024, 2, 3, tzinfo=datetime.timezone.utc),
    )
    newer = MagicMock(
        commit_id="readme",
        created_at=datetime.datetime(2024, 3, 1, tzinfo=datetime.timezone.utc),
    )
    api.list_repo_commits.return_value = [newer, released, old]
    # The file list is the tree at that revision, so the weights remain
    # present in every later commit
    api.list_repo_files.side_effect = lambda repo_id, revision, **kw: (
        ["README.md"] if revision == "scaffold" else ["README.md", "model.safetensors"]
    )

    assert get_model_release_date(api, "org/model", "main", None) == "2024-02-03"
    assert api.list_repo_files.call_count <= 3


def test_get_model_release_date_waits_out_the_rate_limit_window() -> None:
    """The Hub names the window to wait for, so waiting less wastes requests.

    The limit is 1000 requests per five minutes; retrying after a second keeps
    hitting the same full window and the model ends up without a date.
    """
    commit = MagicMock(
        commit_id="weights",
        created_at=datetime.datetime(2024, 2, 3, tzinfo=datetime.timezone.utc),
    )
    response = MagicMock()
    response.headers = {"Retry-After": "30"}
    api = MagicMock()
    api.list_repo_commits.side_effect = [
        HfHubHTTPError("429 Too Many Requests", response=response),
        [commit],
    ]
    api.list_repo_files.return_value = ["model.safetensors"]

    with patch("euroeval.benchmark_modules.hf.sleep") as mock_sleep:
        assert get_model_release_date(api, "org/model", "main", None) == "2024-02-03"

    mock_sleep.assert_called_once_with(30)


def test_load_model_from_pretrained_keyerror_retry_and_message() -> None:
    """Test KeyError retry and final message for _load_model_from_pretrained.

    KeyError('default') is retried once with ignore_mismatched_sizes, and the final
    InvalidModel includes the model ID, exception repr, and cause.

    Regression test for the EuroBERT/EuroBERT-210m transformers 5 RoPE loading bug.
    """
    mock_model_cls = MagicMock()
    # First call raises KeyError('default'), second call (with retry) also raises it.
    side_effects = [KeyError("default"), KeyError("default")]
    mock_model_cls.from_pretrained.side_effect = side_effects

    with pytest.raises(InvalidModel) as exc_info:
        _load_model_from_pretrained(
            model_cls=mock_model_cls,
            model_id="EuroBERT/EuroBERT-210m",
            model_kwargs={},
            task_group=TaskGroup.SEQUENCE_CLASSIFICATION,
        )

    # Verify the final error message contains model ID, exception repr, and cause.
    message = str(exc_info.value)
    assert "EuroBERT/EuroBERT-210m" in message
    assert "KeyError('default')" in message

    # Verify the exception chain is preserved.
    assert exc_info.value.__cause__ is not None
    assert isinstance(exc_info.value.__cause__, KeyError)

    # Verify from_pretrained was called twice: initial attempt + one retry.
    assert mock_model_cls.from_pretrained.call_count == 2


@pytest.mark.parametrize(
    ("architecture", "expected"),
    [
        ("BertModel", "fill-mask"),
        ("LlamaForCausalLM", "text-generation"),
        ("GPT2LMHeadModel", "text-generation"),
    ],
)
def test_local_model_pipeline_tag_inference(
    architecture: str, expected: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Infer local model capabilities without changing legacy catalogue behavior.

    Args:
        architecture: Declared model architecture.
        expected: Pipeline selected by the established runtime rules.
        tmp_path: Directory for the local configuration and cache.
        monkeypatch: Offline connectivity override.
    """
    model_path = tmp_path / "model"
    BertConfig(architectures=[architecture]).save_pretrained(model_path)
    monkeypatch.setattr(
        "euroeval.benchmark_modules.hf.internet_connection_available", lambda: False
    )
    info = get_model_repo_info(
        model_id=str(model_path),
        revision="main",
        api_key=None,
        cache_dir=str(tmp_path / "cache"),
        trust_remote_code=False,
        requires_safetensors=False,
        run_with_cli=False,
    )
    assert info is not None
    assert info.pipeline_tag == expected


@pytest.mark.parametrize(
    argnames=["model_type", "model_input_names", "padding_side", "use_real_fnet"],
    argvalues=[
        ("fnet", ["input_ids", "attention_mask"], "right", True),
        ("reformer", ["input_ids", "attention_mask"], "right", False),
        ("unknown_custom_encoder", ["input_ids", "attention_mask"], "right", False),
        ("bert", ["input_ids"], "right", False),
        ("bert", ["input_ids", "attention_mask"], "left", False),
    ],
    ids=[
        "fnet",
        "reformer",
        "unknown_model_type",
        "tokeniser_without_attention_mask",
        "left_padded_tokeniser",
    ],
)
def test_non_allowlisted_qa_encoder_preserves_max_length_and_unrounded_collator(
    benchmark_config: BenchmarkConfig,
    model_type: str,
    model_input_names: list[str],
    padding_side: str,
    use_real_fnet: bool,
) -> None:
    """Non-allowlisted or incompatible QA encoders keep `max_length` static padding.

    Args:
        benchmark_config:
            Benchmark configuration fixture.
        model_type:
            Encoder `model_type` string for the fallback test case.
        model_input_names:
            `model_input_names` configured on the tokeniser.
        padding_side:
            Padding side configured on the tokeniser.
        use_real_fnet:
            Whether to instantiate a real `FNetForQuestionAnswering` model.
    """
    qa_dataset_config = SimpleNamespace(task=RC)
    tokeniser = _build_qa_wordlevel_tokeniser(
        model_max_length=128,
        model_input_names=model_input_names,
        padding_side=padding_side,
    )
    encoder = object.__new__(HuggingFaceEncoderModel)
    encoder._tokeniser = tokeniser
    encoder.dataset_config = qa_dataset_config  # ty: ignore[invalid-assignment]
    encoder.benchmark_config = dataclasses.replace(
        benchmark_config, device=torch.device("mps")
    )
    if use_real_fnet:
        fnet_cfg = FNetConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=1,
            intermediate_size=32,
            max_position_embeddings=128,
        )
        encoder._model = FNetForQuestionAnswering(config=fnet_cfg)
    else:
        encoder._model = SimpleNamespace(  # ty: ignore[invalid-assignment]
            config=SimpleNamespace(max_position_embeddings=128, model_type=model_type),
            forward=lambda input_ids=None, attention_mask=None: None,
        )

    prepared = encoder.prepare_dataset(
        dataset=_build_sample_qa_dataset(), task=RC, itr_idx=0
    )

    # With model_max_length=128, stride=32 -> max_length=96 for padding="max_length".
    assert [len(ids) for ids in prepared["train"]["input_ids"]] == [96, 96]
    assert [len(ids) for ids in prepared["test"]["input_ids"]] == [96, 96]
    assert [len(offsets) for offsets in prepared["test"]["offset_mapping"]] == [96, 96]
    assert getattr(encoder.data_collator, "pad_to_multiple_of", None) is None


def test_padding_invariant_encoder_allowlist_contains_verified_types() -> None:
    """The public allowlist exposes the 16 verified padding-invariant model types."""
    assert PADDING_INVARIANT_ENCODER_MODEL_TYPES == frozenset(
        {
            "albert",
            "bert",
            "camembert",
            "deberta",
            "deberta-v2",
            "distilbert",
            "electra",
            "eurobert",
            "megatron-bert",
            "modernbert",
            "mpnet",
            "rembert",
            "roberta",
            "roberta-prelayernorm",
            "xlm-roberta",
            "xlm-roberta-xl",
        }
    )


@pytest.mark.parametrize(
    argnames=["arch"],
    argvalues=[("fnet",), ("reformer",), ("big_bird",), ("nystromformer",)],
)
def test_padding_sensitive_architectures_preserve_static_padding(
    dataset_config: DatasetConfig, benchmark_config: BenchmarkConfig, arch: str
) -> None:
    """Padding-sensitive encoders keep static chunk padding and unrounded collation.

    Args:
        dataset_config:
            Dataset configuration fixture.
        benchmark_config:
            Benchmark configuration fixture.
        arch:
            Padding-sensitive architecture identifier to verify.
    """
    model: torch.nn.Module
    if arch == "fnet":
        cfg = FNetConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=1,
            intermediate_size=32,
            max_position_embeddings=128,
        )
        cfg.num_labels = 2
        cfg.label2id = {"negative": 0, "positive": 1}
        model = FNetForSequenceClassification(config=cfg)
        long_text = "very bad movie today"
    elif arch == "reformer":
        cfg = ReformerConfig(
            vocab_size=32,
            attention_head_size=8,
            num_attention_heads=2,
            hidden_size=16,
            feed_forward_size=32,
            attn_layers=["local"],
            local_attn_chunk_length=8,
            axial_pos_shape=(8, 16),
            axial_pos_embds_dim=(8, 8),
            max_position_embeddings=128,
            is_decoder=False,
        )
        cfg.num_labels = 2
        cfg.label2id = {"negative": 0, "positive": 1}
        model = ReformerForSequenceClassification(config=cfg)
        long_text = " ".join(["movie"] * 128)
    elif arch == "big_bird":
        cfg = BigBirdConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=128,
            attention_type="block_sparse",
            block_size=16,
            num_random_blocks=1,
        )
        cfg.num_labels = 2
        cfg.label2id = {"negative": 0, "positive": 1}
        model = BigBirdForSequenceClassification(config=cfg)
        long_text = "very bad movie today"
    else:
        cfg = NystromformerConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=128,
            num_landmarks=16,
            segment_means_seq_len=16,
            conv_kernel_size=3,
        )
        cfg.num_labels = 2
        cfg.label2id = {"negative": 0, "positive": 1}
        model = NystromformerForSequenceClassification(config=cfg)
        long_text = " ".join(["movie"] * 16)

    tokeniser = _build_wordlevel_tokeniser(model_max_length=128)
    encoder = object.__new__(HuggingFaceEncoderModel)
    encoder._model = model
    encoder._tokeniser = tokeniser
    encoder.dataset_config = dataset_config
    encoder.benchmark_config = dataclasses.replace(
        benchmark_config, device=torch.device("mps")
    )

    raw = DatasetDict(
        {
            "train": Dataset.from_dict(
                {"text": ["good", long_text], "label": ["positive", "negative"]}
            )
        }
    )
    prepared = encoder.prepare_dataset(dataset=raw, task=dataset_config.task, itr_idx=0)
    assert len(prepared["train"]["input_ids"][0]) == len(
        prepared["train"]["input_ids"][1]
    )
    collator = encoder.data_collator
    assert getattr(collator, "pad_to_multiple_of", None) is None

    row0 = {
        key: value
        for key, value in prepared["train"][0].items()
        if key in {"input_ids", "attention_mask", "label"}
    }
    batch = collator([row0])
    with torch.inference_mode():
        kwargs: dict[str, torch.Tensor] = {"input_ids": batch["input_ids"]}
        if arch != "fnet":
            kwargs["attention_mask"] = batch["attention_mask"]
        outputs = model(**kwargs)
    assert outputs.logits.shape == (1, 2)


@pytest.mark.parametrize(
    argnames=["task"],
    argvalues=[(SENT,), (SUMM,)],
    ids=["sequence_classification", "text_to_text"],
)
def test_prepare_dataset_avoids_pickling_model_and_preserves_padding(
    task: Task, dataset_config: DatasetConfig, benchmark_config: BenchmarkConfig
) -> None:
    """`prepare_dataset` does not pickle `self._model` and preserves batch padding.

    Args:
        task:
            Task exercised through `HuggingFaceEncoderModel.prepare_dataset`.
        dataset_config:
            Dataset configuration fixture.
        benchmark_config:
            Benchmark configuration fixture.
    """
    pickle_attempts = 0

    class UnpicklableModel:
        """Record any attempt by `datasets.map` to pickle `self._model`."""

        config = MagicMock(label2id={"negative": 0, "positive": 1})

        def __reduce__(self) -> tuple:
            """Count serialisation attempts during dataset fingerprinting.

            Raises:
                RuntimeError:
                    Always raised after recording the attempt.
            """
            nonlocal pickle_attempts
            pickle_attempts += 1
            raise RuntimeError("Model should not be pickled during dataset.map")

    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "good": 2,
        "very": 3,
        "bad": 4,
        "movie": 5,
        "today": 6,
    }
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokeniser = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        model_max_length=64,
    )

    encoder = object.__new__(HuggingFaceEncoderModel)
    encoder._model = UnpicklableModel()  # ty: ignore[invalid-assignment]
    encoder._tokeniser = tokeniser
    encoder.dataset_config = dataset_config
    encoder.benchmark_config = benchmark_config

    texts = ["good", "very bad movie today"]
    columns: dict[str, list[str]] = {"text": texts}
    if task.task_group == TaskGroup.SEQUENCE_CLASSIFICATION:
        columns["label"] = ["positive", "negative"]
    raw = DatasetDict({"train": Dataset.from_dict(columns)})

    prepared = encoder.prepare_dataset(dataset=raw, task=task, itr_idx=0)
    expected = tokeniser(text=texts, truncation=True, padding=True)

    assert pickle_attempts == 0
    assert prepared["train"]["input_ids"] == expected["input_ids"]
    assert prepared["train"]["attention_mask"] == expected["attention_mask"]
    assert [len(ids) for ids in prepared["train"]["input_ids"]] == [4, 4]
    assert prepared["train"].cache_files == []
    if task.task_group == TaskGroup.SEQUENCE_CLASSIFICATION:
        assert prepared["train"]["label"] == [1, 0]


@pytest.mark.parametrize(
    argnames=["repo_files", "requires_safetensors", "model_exists"],
    argvalues=[
        (["model.safetensors", "config.json"], True, True),
        (["pytorch_model.bin", "config.json"], True, False),
        (["pytorch_model.bin", "config.json"], False, True),
        ([], True, False),
    ],
    ids=[
        "Model with safetensors",
        "Model without safetensors",
        "Safetensors check disabled",
        "Empty repo files",
    ],
)
def test_safetensors_check(
    repo_files: list[str],
    requires_safetensors: bool,
    model_exists: bool,
    benchmark_config: BenchmarkConfig,
) -> None:
    """Test the safetensors availability check functionality.

    Args:
        repo_files:
            Repo files supplied to the test.
        requires_safetensors:
            Requires safetensors supplied to the test.
        model_exists:
            Model exists supplied to the test.
        benchmark_config:
            Benchmark configuration exercised by the test.
    """
    with (
        patch.object(HfApi, "list_repo_files") as mock_list_files,
        patch.object(HfApi, "list_repo_commits") as mock_list_commits,
        patch.object(HfApi, "model_info") as mock_model_info,
    ):
        mock_list_files.return_value = repo_files
        mock_list_commits.return_value = [
            MagicMock(
                commit_id="weights",
                created_at=datetime.datetime(2024, 2, 3, tzinfo=datetime.timezone.utc),
            )
        ]
        mock_model_info.return_value = MagicMock(
            id="test-model", tags=["test"], pipeline_tag="fill-mask", siblings=[]
        )
        hash_model_id = hashlib.md5(
            ",".join(repo_files).encode("utf-8")
            + str(requires_safetensors).encode("utf-8")
        ).hexdigest()
        result = get_model_repo_info(
            model_id=f"model-{hash_model_id}",
            revision="main",
            api_key=benchmark_config.api_key,
            cache_dir=benchmark_config.cache_dir,
            trust_remote_code=benchmark_config.trust_remote_code,
            requires_safetensors=requires_safetensors,
            run_with_cli=benchmark_config.run_with_cli,
        )
        assert (result is not None) == model_exists
        if result is not None and repo_files:
            assert result.release_date == "2024-02-03"


def test_setup_model_for_qa_expands_single_row_token_type_embeddings() -> None:
    """Test setup_model_for_qa expands single-row token-type embeddings to two rows.

    Regression test for the fresh-xlm-roberta-base bug: the model's token-type
    embeddings have shape (1, hidden_size) and must be expanded to (2, hidden_size).
    """
    config = XLMRobertaConfig(
        vocab_size=1000,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=128,
        type_vocab_size=1,
    )
    model = XLMRobertaForQuestionAnswering(config)

    # Verify initial state: single-row token-type embeddings
    assert model.config.type_vocab_size == 1
    token_type_embeddings = model.roberta.embeddings.token_type_embeddings
    assert token_type_embeddings.weight.data.shape[0] == 1
    original_row = token_type_embeddings.weight.data[0].clone()

    # Run the setup function
    result = setup_model_for_question_answering(model)

    # Assert the same model object is returned
    assert result is model

    # Assert token-type embeddings expanded to two rows
    assert token_type_embeddings.weight.data.shape[0] == 2

    # Assert the original row is preserved
    assert torch.equal(token_type_embeddings.weight.data[0], original_row)

    # Assert config and embedding sizes are updated
    assert model.config.type_vocab_size == 2
    assert token_type_embeddings.num_embeddings == 2
