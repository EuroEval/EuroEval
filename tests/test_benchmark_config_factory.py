"""Tests for the `benchmark_config_factory` module."""

import copy
import os
from pathlib import Path
from typing import Generator

import pytest
import torch

from euroeval import Benchmarker
from euroeval.benchmark_config_factory import (
    _resolve_dataset_id,
    prepare_dataset_configs,
    prepare_device,
    prepare_languages,
)
from euroeval.data_models import DatasetConfig, Language, TranslationDatasetConfig
from euroeval.dataset_configs import get_all_dataset_configs
from euroeval.dataset_configs.danish import (  # noqa: E501
    DALA_CONFIG,
    MULTI_WIKI_QA_DA_CONFIG,
)
from euroeval.enums import Device
from euroeval.languages import (
    DANISH,
    ENGLISH,
    NORWEGIAN,
    NORWEGIAN_BOKMÅL,
    NORWEGIAN_NYNORSK,
    get_all_languages,
    get_correct_language_codes,
)
from euroeval.tasks import CONTAMINATION_DETECTION, LA


class TestBitsPerCharacterGating:
    """Tests for the BPC scoring-method gating inside `build_benchmark_config`."""

    def test_bpc_on_mcq_dataset_passes(self) -> None:
        """BPC on a multiple-choice dataset builds a config without raising."""
        benchmarker = Benchmarker(dataset="belebele-nl", use_bits_per_character=True)
        assert benchmarker.benchmark_config.use_bits_per_character is True

    def test_bpc_on_non_mcq_dataset_logs_debug(self) -> None:
        """BPC on a non-MCQ dataset logs a debug message."""
        benchmarker = Benchmarker(dataset="dala", use_bits_per_character=True)
        # Non-MCQ tasks still set the flag but log a debug message
        assert benchmarker.benchmark_config.use_bits_per_character is True

    def test_mcf_default(self) -> None:
        """MCF is the default when use_bits_per_character is not set."""
        benchmarker = Benchmarker(dataset="belebele-nl")
        assert benchmarker.benchmark_config.use_bits_per_character is False


@pytest.fixture(scope="module")
def all_official_dataset_configs() -> Generator[list[DatasetConfig], None, None]:
    """Fixture for all official dataset configurations.

    Yields:
        A list of all official dataset configurations.
    """
    yield [
        cfg
        for cfg in get_all_dataset_configs(
            custom_datasets_file=Path("custom_datasets.py"),
            dataset_ids=[],
            api_key=os.getenv("HF_TOKEN"),
            cache_dir=Path(".euroeval_cache"),
            trust_remote_code=True,
            run_with_cli=True,
        ).values()
        if not cfg.unofficial
    ]


@pytest.fixture(scope="module")
def all_official_la_dataset_configs() -> Generator[list[DatasetConfig], None, None]:
    """Fixture for all linguistic acceptability dataset configurations.

    Yields:
        A list of all linguistic acceptability dataset configurations.
    """
    yield [
        cfg
        for cfg in get_all_dataset_configs(
            custom_datasets_file=Path("custom_datasets.py"),
            dataset_ids=[],
            api_key=os.getenv("HF_TOKEN"),
            cache_dir=Path(".euroeval_cache"),
            trust_remote_code=True,
            run_with_cli=True,
        ).values()
        if LA == cfg.task and not cfg.unofficial
    ]


def test_contamination_detection_creates_only_a_virtual_dataset() -> None:
    """The canary task selects one virtual dataset without duplicating it."""
    selected = prepare_dataset_configs(
        task="contamination-detection",
        dataset=None,
        languages=[DANISH],
        custom_datasets_file=Path("custom_datasets.py"),
        api_key=os.getenv("HF_TOKEN"),
        cache_dir=Path(".euroeval_cache"),
        trust_remote_code=True,
        run_with_cli=True,
    )
    assert [config.name for config in selected] == ["contamination-canary-da"]
    assert selected[0].task is CONTAMINATION_DETECTION
    with pytest.raises(ValueError, match="source"):
        selected[0].source

    assert sum(config.task is CONTAMINATION_DETECTION for config in selected) == 1


def test_official_translation_configs_are_in_standard_suite(
    all_official_dataset_configs: list[DatasetConfig],
) -> None:
    """The standard suite includes English-to-local translation only.

    Args:
        all_official_dataset_configs:
            All official dataset configs supplied to the test.
    """
    translation_configs = [
        cfg
        for cfg in all_official_dataset_configs
        if isinstance(cfg, TranslationDatasetConfig)
    ]

    assert translation_configs
    assert all(cfg.source_language is ENGLISH for cfg in translation_configs)
    assert "wmt24pp-en-bg" in {cfg.name for cfg in translation_configs}
    assert "wmt24pp-bg-en" not in {cfg.name for cfg in translation_configs}


def test_ordinary_task_includes_the_canary() -> None:
    """An ordinary task run includes the virtual canary for the selected language."""
    selected = prepare_dataset_configs(
        task="classification",
        dataset=None,
        languages=[DANISH],
        custom_datasets_file=Path("custom_datasets.py"),
        api_key=None,
        cache_dir=Path(".euroeval_cache"),
        trust_remote_code=False,
        run_with_cli=True,
    )

    assert selected[-1].name == "contamination-canary-da"
    assert sum(config.task is CONTAMINATION_DETECTION for config in selected) == 1


@pytest.mark.parametrize(
    argnames=[
        "input_task",
        "input_dataset",
        "input_languages",
        "expected_dataset_configs",
    ],
    argvalues=[
        (
            None,
            None,
            list(get_all_languages().values()),
            "all_official_dataset_configs",
        ),
        (
            "linguistic-acceptability",
            None,
            list(get_all_languages().values()),
            "all_official_la_dataset_configs",
        ),
        (None, "dala", list(get_all_languages().values()), [DALA_CONFIG]),
        (
            "linguistic-acceptability",
            ["dala", "multi-wiki-qa-da"],
            list(get_all_languages().values()),
            [DALA_CONFIG],
        ),
        (
            ["linguistic-acceptability", "named-entity-recognition"],
            "dala",
            list(get_all_languages().values()),
            [DALA_CONFIG],
        ),
        (
            ["linguistic-acceptability", "reading-comprehension"],
            ["dala", "multi-wiki-qa-da", "nordjylland-news"],
            list(get_all_languages().values()),
            [DALA_CONFIG, MULTI_WIKI_QA_DA_CONFIG],
        ),
        (
            ["linguistic-acceptability", "reading-comprehension"],
            ["dala", "multi-wiki-qa-da", "multi-wiki-qa-sv"],
            [DANISH],
            [DALA_CONFIG, MULTI_WIKI_QA_DA_CONFIG],
        ),
        (
            ["linguistic-acceptability", "reading-comprehension"],
            None,
            [DANISH],
            [DALA_CONFIG, MULTI_WIKI_QA_DA_CONFIG],
        ),
        (
            None,
            new_config := DatasetConfig(
                name="new-dataset",
                pretty_name="New Dataset",
                source="some/hf-dataset",
                task=LA,
                languages=[DANISH, ENGLISH],
            ),
            [DANISH],
            [new_config],
        ),
    ],
    ids=[
        "all tasks and datasets",
        "single task",
        "single dataset",
        "single task and multiple datasets",
        "multiple tasks and single dataset",
        "multiple tasks and datasets",
        "multiple tasks and datasets, filtered by language",
        "multiple tasks, filtered by language",
        "custom dataset config",
    ],
)
def test_prepare_dataset_configs(
    input_task: str | list[str] | None,
    input_dataset: str | list[str] | None,
    input_languages: list[Language],
    expected_dataset_configs: list[DatasetConfig] | str,
    request: pytest.FixtureRequest,
) -> None:
    """Test the output of `prepare_dataset_configs`.

    Args:
        input_task:
            Input task supplied to the test.
        input_dataset:
            Input dataset supplied to the test.
        input_languages:
            Input languages supplied to the test.
        expected_dataset_configs:
            Expected dataset configs for this case.
        request:
            Pytest request for parametrised fixture setup.
    """
    # This replaces the string with the actual fixture
    if isinstance(expected_dataset_configs, str):
        expected_dataset_configs = request.getfixturevalue(expected_dataset_configs)

    prepared_dataset_configs = prepare_dataset_configs(
        task=input_task,
        dataset=input_dataset,
        languages=input_languages,
        custom_datasets_file=Path("custom_datasets.py"),
        api_key=os.getenv("HF_TOKEN"),
        cache_dir=Path(".euroeval_cache"),
        trust_remote_code=True,
        run_with_cli=True,
    )
    if input_dataset is None:
        canary_configs = [
            config
            for config in prepared_dataset_configs
            if config.task is CONTAMINATION_DETECTION
        ]
        assert len(canary_configs) == 1
        assert canary_configs[0].name == (
            "contamination-canary-" + input_languages[0].code
            if len(input_languages) == 1
            else "contamination-canary"
        )
        prepared_dataset_configs = [
            config
            for config in prepared_dataset_configs
            if config.task is not CONTAMINATION_DETECTION
        ]
    assert set(prepared_dataset_configs) == set(expected_dataset_configs)


@pytest.mark.skipif(
    condition=not os.getenv("HF_TOKEN"),
    reason="HF_TOKEN not set, required for dataset config loading",
)
def test_prepare_dataset_configs_invalid_dataset() -> None:
    """Test that an invalid dataset raises an error."""
    with pytest.raises(SystemExit) as exc_info:
        prepare_dataset_configs(
            task=None,
            dataset="invalid-dataset",
            languages=[DANISH],
            custom_datasets_file=Path("custom_datasets.py"),
            api_key=os.getenv("HF_TOKEN"),
            cache_dir=Path(".euroeval_cache"),
            trust_remote_code=True,
            run_with_cli=True,
        )
    assert exc_info.value.code == 1


def test_prepare_dataset_configs_invalid_task() -> None:
    """Test that an invalid task raises an error."""
    with pytest.raises(SystemExit) as exc_info:
        prepare_dataset_configs(
            task="invalid-task",
            dataset=None,
            languages=[DANISH],
            custom_datasets_file=Path("custom_datasets.py"),
            api_key=os.getenv("HF_TOKEN"),
            cache_dir=Path(".euroeval_cache"),
            trust_remote_code=True,
            run_with_cli=True,
        )
    assert exc_info.value.code == 1


def test_prepare_dataset_configs_language_filters_explicit_dataset() -> None:
    """Test that a language filters an explicitly requested dataset.

    Specifying a dataset does not bypass the language selection: a dataset is only
    benchmarked if it covers one of the requested languages. This is how `--language`
    narrows down the datasets expanded from a multi-language external dataset repo.
    """

    def prepare(languages: list[Language]) -> list[DatasetConfig]:
        """Prepare for this test.

        Args:
            languages:
                Languages supplied to the test.

        Returns:
            The value returned by the test helper.
        """
        return prepare_dataset_configs(
            task=None,
            dataset=["dansk"],
            languages=languages,
            custom_datasets_file=Path("custom_datasets.py"),
            api_key=None,
            cache_dir=Path(".euroeval_cache"),
            trust_remote_code=False,
            run_with_cli=True,
        )

    assert [dataset_config.name for dataset_config in prepare([DANISH])] == ["dansk"]
    assert prepare([ENGLISH]) == []


@pytest.mark.parametrize(
    argnames=["device", "expected_device"],
    argvalues=[
        (Device.CPU, torch.device("cpu")),
        (
            None,
            (
                torch.device("cuda")
                if torch.cuda.is_available()
                else (
                    torch.device("mps")
                    if torch.backends.mps.is_available()
                    else torch.device("cpu")
                )
            ),
        ),
    ],
    ids=["device provided", "device not provided"],
)
def test_prepare_device(device: Device, expected_device: torch.device) -> None:
    """Test the output of `prepare_device`.

    Args:
        device:
            Device supplied to the test.
        expected_device:
            Expected device for this case.
    """
    prepared_device = prepare_device(device=device)
    assert prepared_device == expected_device


@pytest.mark.parametrize(
    argnames=["input_language_codes", "input_language", "expected_language"],
    argvalues=[
        ("da", None, [DANISH]),
        (["da"], None, [DANISH]),
        (["da", "no"], ["da"], [DANISH]),
        (["da", "en"], None, [DANISH, ENGLISH]),
        ("no", None, [NORWEGIAN, NORWEGIAN_BOKMÅL, NORWEGIAN_NYNORSK]),
        (["nb"], None, [NORWEGIAN_BOKMÅL, NORWEGIAN]),
        ("all", None, list(get_all_languages().values())),
    ],
    ids=[
        "single language",
        "single language as list",
        "language takes precedence over model language",
        "multiple languages",
        "no -> no + nb + nn",
        "nb -> nb + no",
        "all -> all languages",
    ],
)
def test_prepare_languages(
    input_language_codes: str | list[str],
    input_language: list[str] | None,
    expected_language: list[Language],
) -> None:
    """Test the output of `prepare_languages`.

    Args:
        input_language_codes:
            Input language codes supplied to the test.
        input_language:
            Input language supplied to the test.
        expected_language:
            Expected language for this case.
    """
    prepared_language_codes = get_correct_language_codes(
        language_codes=input_language_codes
    )
    model_languages = prepare_languages(
        language_codes=input_language, default_language_codes=prepared_language_codes
    )
    model_languages = sorted(model_languages, key=lambda x: x.code)
    expected_language = sorted(expected_language, key=lambda x: x.code)
    assert model_languages == expected_language


def test_resolve_dataset_id_expands_external_subsets() -> None:
    """Test that a repo or split request selects all of its registered subsets."""
    configs = {}
    for name in [
        "dansk",
        "repo::dan::test_original",
        "repo::dan::test_synthetic",
        "repo::deu::test_original",
    ]:
        dataset_config = copy.copy(DALA_CONFIG)
        dataset_config.name = name
        dataset_config.source = name
        configs[name] = dataset_config

    def names(dataset_id: str) -> list[str]:
        """Names for this test.

        Args:
            dataset_id:
                Dataset id supplied to the test.

        Returns:
            The value returned by the test helper.
        """
        return [
            dataset_config.name
            for dataset_config in _resolve_dataset_id(
                dataset_id=dataset_id, all_dataset_configs=configs
            )
        ]

    assert names("dansk") == ["dansk"]
    assert names("repo") == [
        "repo::dan::test_original",
        "repo::dan::test_synthetic",
        "repo::deu::test_original",
    ]
    assert names("repo::test_original") == [
        "repo::dan::test_original",
        "repo::deu::test_original",
    ]
    assert names("repo::dan::test_synthetic") == ["repo::dan::test_synthetic"]
    with pytest.raises(KeyError):
        _resolve_dataset_id(dataset_id="repo::swe", all_dataset_configs=configs)


def test_resolve_dataset_id_handles_canonical_expanded_identities() -> None:
    """Repository and split expansion must understand exceptional identities."""
    configs = {}
    for name in [
        "repo::dan::test",
        "repo::__no_config__::test::__task_1__",
        "repo::dan::test::__task_2__",
    ]:
        dataset_config = copy.copy(DALA_CONFIG)
        dataset_config.name = name
        dataset_config.source = "repo::dan"
        configs[name] = dataset_config

    assert [
        config.name
        for config in _resolve_dataset_id(
            dataset_id="repo", all_dataset_configs=configs
        )
    ] == list(configs)
    assert [
        config.name
        for config in _resolve_dataset_id(
            dataset_id="repo::test", all_dataset_configs=configs
        )
    ] == list(configs)
    assert [
        config.name
        for config in _resolve_dataset_id(
            dataset_id="repo::dan::test", all_dataset_configs=configs
        )
    ] == ["repo::dan::test", "repo::dan::test::__task_2__"]


def test_resolve_dataset_id_selects_a_single_task_entry() -> None:
    """A task-index selector names one task entry, even when others share its split."""
    configs = {}
    for name in [
        "repo::dan::test::__task_0__",
        "repo::dan::test::__task_1__",
        "repo::deu::test",
    ]:
        dataset_config = copy.copy(DALA_CONFIG)
        dataset_config.name = name
        dataset_config.source = "repo::dan"
        configs[name] = dataset_config

    for name in ["repo::dan::test::__task_0__", "repo::dan::test::__task_1__"]:
        assert [
            config.name
            for config in _resolve_dataset_id(
                dataset_id=name, all_dataset_configs=configs
            )
        ] == [name]
    with pytest.raises(KeyError):
        _resolve_dataset_id(
            dataset_id="repo::dan::test::__task_2__", all_dataset_configs=configs
        )


def test_targeted_dataset_omits_the_canary() -> None:
    """Selecting a dataset does not silently widen the run with the canary."""
    selected = prepare_dataset_configs(
        task=None,
        dataset="dala",
        languages=[DANISH],
        custom_datasets_file=Path("custom_datasets.py"),
        api_key=None,
        cache_dir=Path(".euroeval_cache"),
        trust_remote_code=False,
        run_with_cli=True,
    )

    assert [config.name for config in selected] == ["dala"]
    assert all(config.task is not CONTAMINATION_DETECTION for config in selected)

    selected_config = prepare_dataset_configs(
        task=None,
        dataset=DALA_CONFIG,
        languages=[DANISH],
        custom_datasets_file=Path("custom_datasets.py"),
        api_key=None,
        cache_dir=Path(".euroeval_cache"),
        trust_remote_code=False,
        run_with_cli=True,
    )
    assert selected_config == [DALA_CONFIG]
