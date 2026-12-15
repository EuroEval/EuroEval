"""Unit tests for the `hf` module."""

import dataclasses
import datetime
import hashlib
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
from transformers import (
    FNetConfig,
    FNetForSequenceClassification,
    GPT2Config,
    GPT2ForSequenceClassification,
    PreTrainedTokenizerFast,
)
from transformers.models.xlm_roberta import (
    XLMRobertaConfig,
    XLMRobertaForQuestionAnswering,
)

from euroeval.benchmark_modules.hf import (
    HuggingFaceEncoderModel,
    _load_model_from_pretrained,
    align_model_and_tokeniser,
    get_dtype,
    get_model_release_date,
    get_model_repo_info,
    setup_model_for_question_answering,
)
from euroeval.data_models import BenchmarkConfig, DatasetConfig, ModelConfig
from euroeval.enums import TaskGroup
from euroeval.exceptions import InvalidModel
from euroeval.model_loading import load_model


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
    config = GPT2Config(
        vocab_size=128,
        n_embd=16,
        n_layer=1,
        n_head=2,
        n_positions=130,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
    )
    config.num_labels = 2
    model = GPT2ForSequenceClassification(config=config)
    tokeniser = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(vocab={"[PAD]": 0, "[UNK]": 1, "word": 2}, unk_token="[UNK]")
        ),
        pad_token="[PAD]",
        unk_token="[UNK]",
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
        [{"input_ids": [2] * 130, "attention_mask": [1] * 130, "label": 0}]
    )
    assert batch["input_ids"].shape == (1, 130)
    with torch.inference_mode():
        outputs = model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        )
    assert outputs.logits.shape == (1, 2)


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
    tokeniser = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(vocab={"[PAD]": 0, "[UNK]": 1}, unk_token="[UNK]")
        ),
        pad_token="[PAD]",
        unk_token="[UNK]",
        model_max_length=tokeniser_max_length,
    )
    encoder = object.__new__(HuggingFaceEncoderModel)
    encoder._tokeniser = tokeniser
    encoder.dataset_config = dataset_config
    encoder.benchmark_config = dataclasses.replace(
        benchmark_config, device=torch.device(device_name)
    )
    encoder._model = SimpleNamespace(  # ty: ignore[invalid-assignment]
        config=SimpleNamespace(max_position_embeddings=config_max_length)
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


def test_fnet_preserves_static_padding_and_unrounded_collation(
    dataset_config: DatasetConfig, benchmark_config: BenchmarkConfig
) -> None:
    """Models without `attention_mask` (e.g. FNet) keep static chunk padding.

    Args:
        dataset_config:
            Dataset configuration fixture.
        benchmark_config:
            Benchmark configuration fixture.
    """
    config = FNetConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        intermediate_size=32,
        max_position_embeddings=64,
    )
    config.num_labels = 2
    config.label2id = {"negative": 0, "positive": 1}
    model = FNetForSequenceClassification(config=config)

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
    encoder._model = model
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
    prepared = encoder.prepare_dataset(dataset=raw, task=dataset_config.task, itr_idx=0)
    assert len(prepared["train"]["input_ids"][0]) == len(
        prepared["train"]["input_ids"][1]
    )
    assert getattr(encoder.data_collator, "pad_to_multiple_of", None) is None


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


def test_qa_data_collator_keeps_unrounded_padding(
    benchmark_config: BenchmarkConfig,
) -> None:
    """QA collation omits `pad_to_multiple_of` so QA window widths stay unchanged.

    Args:
        benchmark_config:
            Benchmark configuration fixture.
    """
    qa_dataset_config = SimpleNamespace(
        task=SimpleNamespace(task_group=TaskGroup.QUESTION_ANSWERING)
    )
    tokeniser = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel(vocab={"[PAD]": 0, "[UNK]": 1}, unk_token="[UNK]")
        ),
        pad_token="[PAD]",
        unk_token="[UNK]",
        model_max_length=160,
    )
    encoder = object.__new__(HuggingFaceEncoderModel)
    encoder._tokeniser = tokeniser
    encoder.dataset_config = qa_dataset_config  # ty: ignore[invalid-assignment]
    encoder.benchmark_config = dataclasses.replace(
        benchmark_config, device=torch.device("mps")
    )
    encoder._model = SimpleNamespace(  # ty: ignore[invalid-assignment]
        config=SimpleNamespace(max_position_embeddings=160)
    )

    collator = encoder.data_collator
    assert getattr(collator, "pad_to_multiple_of", None) is None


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


def test_sequence_classification_prepare_dataset_uses_dynamic_lengths(
    dataset_config: DatasetConfig, benchmark_config: BenchmarkConfig
) -> None:
    """`prepare_dataset` leaves classification inputs unpadded without pickling.

    Args:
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
            """Count serialization attempts during dataset fingerprinting.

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
    prepared = encoder.prepare_dataset(dataset=raw, task=dataset_config.task, itr_idx=0)

    assert pickle_attempts == 0
    assert len(prepared["train"]["input_ids"][0]) == 1
    assert len(prepared["train"]["input_ids"][1]) == 4
    assert prepared["train"]["label"] == [1, 0]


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
