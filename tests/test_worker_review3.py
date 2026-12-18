"""Regression tests for the third volunteer-worker review."""

import dataclasses
import json
import sys
import types
import typing as t
from pathlib import Path

import pytest
from transformers import BertConfig, CTRLConfig, ViTConfig, XLNetConfig

from euroeval.data_models import DatasetConfig
from euroeval.enums import TaskGroup
from euroeval_worker import evaluator, runtime, safety
from euroeval_worker.broker import BrokerError, BrokerProtocol
from euroeval_worker.hardware import NoGpuError
from euroeval_worker.safety import ModelMetadata, SafetyError, check_model_safety
from euroeval_worker.state import StateStore
from euroeval_worker.types import EEERecord, Gpu, ModelEvidence, lease_from_dict
from tests.test_euroeval_worker import GPU, HARDWARE, LEASE


def test_active_lease_persists_identity_and_gpu_selection(tmp_path: Path) -> None:
    """Restart state keeps the contributor and UUID-pinned GPU.

    Args:
        tmp_path:
            Temporary directory for files created by the test.
    """
    state = StateStore(tmp_path)
    state.save_active(LEASE, github_login="contributor")

    active = state.load_active()
    assert active is not None
    assert active.github_login == "contributor"
    assert active.lease.selected_gpu_uuid == GPU.uuid
    assert active.lease.selected_gpu_index == GPU.index
    assert '"github_login":"contributor"' in (tmp_path / "active-lease.json").read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize("config", [BertConfig(), CTRLConfig(), ViTConfig()])
def test_encoder_preflight_checks_actual_selected_tasks(
    monkeypatch: pytest.MonkeyPatch, dataset_config: DatasetConfig, config: object
) -> None:
    """All selected tasks must load, irrespective of obsolete lease policy.

    Args:
        monkeypatch: Fixture replacing the official dataset catalogue.
        dataset_config: Base configuration for selected task definitions.
        config: Installed Transformers model configuration.
    """
    classification = dataclasses.replace(
        dataset_config.task, task_group=TaskGroup.SEQUENCE_CLASSIFICATION
    )
    tagging = dataclasses.replace(
        dataset_config.task, task_group=TaskGroup.TOKEN_CLASSIFICATION
    )
    datasets = {
        "classification": DatasetConfig(
            name="classification",
            task=classification,
            languages=dataset_config.languages,
        ),
        "tagging": DatasetConfig(
            name="tagging", task=tagging, languages=dataset_config.languages
        ),
    }
    monkeypatch.setattr(evaluator, "get_all_dataset_configs", lambda **kwargs: datasets)
    lease = dataclasses.replace(
        LEASE,
        language=dataset_config.languages[0].code,
        expected_scope=None,
        model_metadata=ModelEvidence(
            pipeline_tag="text-classification",
            architectures=("TestModel",),
            model_type="encoder",
        ),
    )
    metadata = ModelMetadata(
        private=False,
        gated=False,
        auto_map=False,
        files=("model.safetensors",),
        safetensors=True,
        estimated_bytes=20,
        repository_bytes=20,
        architectures=("TestModel",),
        pipeline_tag="text-classification",
        model_type="encoder",
        config=config,
        backend_compatible=True,
    )
    if isinstance(config, BertConfig):
        assert (
            check_model_safety(
                lease=lease, gpus=(GPU,), metadata=metadata
            ).estimated_bytes
            == 20
        )
    else:
        with pytest.raises(SafetyError, match="backend"):
            check_model_safety(lease=lease, gpus=(GPU,), metadata=metadata)


def test_full_encoder_preflight_uses_actual_selected_tasks(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fetch broad metadata, then check actual tasks instead of removed policy.

    Args:
        monkeypatch:
            Pytest fixture for replacing dependencies during the test.
        tmp_path:
            Temporary directory for files created by the test.
    """
    task_groups = (
        "sequence_classification",
        "token_classification",
        "question_answering",
        "multiple_choice_classification",
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"model_type": "xlnet", "architectures": ["XLNetModel"]}),
        encoding="utf-8",
    )

    class Info:
        """Fake repository metadata returned by the Hub API."""

        id = "org/model"
        private = False
        gated = False
        pipeline_tag = "text-classification"
        siblings = [
            type("Sibling", (), {"rfilename": "config.json", "size": 10})(),
            type("Sibling", (), {"rfilename": "model.safetensors", "size": 20})(),
        ]

    class Api:
        """Fake Hub API for model metadata requests."""

        def __init__(self, token: bool) -> None:
            """Init   for this test.

            Args:
                token:
                    Token supplied to the test.
            """
            assert token is False

        def model_info(self, **kwargs: object) -> Info:
            """Model info for this test.

            Args:
                kwargs:
                    Kwargs supplied to the test.

            Returns:
                The value returned by the test helper.
            """
            assert "revision" not in kwargs
            return Info()

    monkeypatch.setattr(safety, "HfApi", Api)
    monkeypatch.setattr(safety, "hf_hub_download", lambda **kwargs: str(config_path))
    monkeypatch.setattr(
        safety.AutoConfig, "from_pretrained", lambda *args, **kwargs: XLNetConfig()
    )

    metadata = safety.HuggingFaceMetadata().fetch(model_id="org/model")
    assert LEASE.expected_scope is not None
    lease = dataclasses.replace(
        LEASE,
        model_metadata=ModelEvidence(
            pipeline_tag="text-classification",
            architectures=("XLNetModel",),
            model_type="encoder",
        ),
        expected_scope=dataclasses.replace(
            LEASE.expected_scope, task_groups=(*task_groups, "fill_mask")
        ),
    )
    report = check_model_safety(
        lease, (GPU,), metadata, free_disk_bytes=metadata.repository_bytes
    )
    assert report.estimated_bytes == 20


def test_heartbeat_persists_renewed_expiry(tmp_path: Path) -> None:
    """A renewal remains usable after the original lease expiry.

    Args:
        tmp_path:
            Temporary directory for files created by the test.
    """
    renewed = dataclasses.replace(
        LEASE, model_type="encoder", expires_at="2099-01-02T00:00:00Z"
    )
    state = StateStore(tmp_path)
    state.save_active(LEASE, github_login="contributor")

    class Broker:
        """Fake broker implementing the operation exercised by this test."""

        def heartbeat(self, credential: str, lease_id: str) -> str:
            """Heartbeat for this test.

            Args:
                credential:
                    Credential supplied to the test.
                lease_id:
                    Lease id supplied to the test.

            Returns:
                The value returned by the test helper.
            """
            return renewed.expires_at

    heartbeat = runtime.Heartbeat(
        t.cast(BrokerProtocol, Broker()),
        "credential",
        LEASE,
        persist=state.renew_active,
    )
    heartbeat._renew()
    assert state.load_active() is not None
    assert state.load_active().lease.expires_at == renewed.expires_at


def test_heartbeat_reauthenticates_once_and_retries() -> None:
    """A 401 heartbeat retries with the replacement credential."""
    calls: list[str] = []

    class Broker:
        """Fake broker implementing the operation exercised by this test."""

        def heartbeat(self, credential: str, lease_id: str) -> str:
            """Heartbeat for this test.

            Args:
                credential:
                    Credential supplied to the test.
                lease_id:
                    Lease id supplied to the test.

            Returns:
                The value returned by the test helper.

            Raises:
                BrokerError:
                    If the simulated operation fails.
            """
            calls.append(credential)
            if credential == "old":
                raise BrokerError("expired", status=401)
            return "2099-01-02T00:00:00Z"

    heartbeat = runtime.Heartbeat(
        t.cast(BrokerProtocol, Broker()),
        "old",
        LEASE,
        reauthenticate=lambda credential: "new",
    )
    heartbeat._renew()
    assert calls == ["old", "new"]
    assert heartbeat.failed is None


def test_huggingface_metadata_uses_main_capability_evidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fetch pipeline metadata and run the installed-stack preflight.

    Args:
        monkeypatch:
            Pytest fixture for replacing dependencies during the test.
        tmp_path:
            Temporary directory for files created by the test.
    """
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"model_type": "novel", "architectures": ["NovelBaseModel"]}),
        encoding="utf-8",
    )

    class Info:
        """Fake repository metadata returned by the Hub API."""

        id = "org/model"
        private = False
        gated = False
        pipeline_tag = "fill-mask"
        siblings = [
            type("Sibling", (), {"rfilename": "config.json", "size": 10})(),
            type("Sibling", (), {"rfilename": "model.safetensors", "size": 20})(),
        ]

    class Api:
        """Fake Hub API for model metadata requests."""

        def __init__(self, token: bool) -> None:
            """Init   for this test.

            Args:
                token:
                    Token supplied to the test.
            """
            assert token is False

        def model_info(self, **kwargs: object) -> Info:
            """Model info for this test.

            Args:
                kwargs:
                    Kwargs supplied to the test.

            Returns:
                The value returned by the test helper.
            """
            assert "revision" not in kwargs
            return Info()

    monkeypatch.setattr(safety, "HfApi", Api)
    monkeypatch.setattr(safety, "hf_hub_download", lambda **kwargs: str(config_path))

    class Config:
        """Minimal model configuration used by the safety preflight."""

        model_type = "novel"

    monkeypatch.setattr(
        safety.AutoConfig, "from_pretrained", lambda *args, **kwargs: Config()
    )
    monkeypatch.setattr(safety, "_installed_backend_supports", lambda **kwargs: True)

    metadata = safety.HuggingFaceMetadata().fetch(model_id="org/model")
    assert metadata.pipeline_tag == "fill-mask"
    assert metadata.architectures == ("NovelBaseModel",)
    assert metadata.backend_compatible


def test_model_metadata_is_required_and_contradictions_fail_closed() -> None:
    """Reject missing, contradictory, and unverified capability evidence."""
    metadata = ModelMetadata(
        private=False,
        gated=False,
        auto_map=False,
        files=("config.json", "model.safetensors"),
        safetensors=True,
        estimated_bytes=1,
        architectures=("InventedModel",),
        repository_bytes=1,
        pipeline_tag="text-generation",
        model_type="encoder",
        backend_compatible=False,
    )
    with pytest.raises(SafetyError, match="capability"):
        check_model_safety(
            dataclasses.replace(LEASE, model_type="generative"), (GPU,), metadata
        )
    with pytest.raises(SafetyError, match="backend"):
        check_model_safety(
            dataclasses.replace(
                LEASE,
                model_type="generative",
                model_metadata=ModelEvidence(
                    pipeline_tag="text-generation",
                    architectures=("InventedModel",),
                    model_type="generative",
                ),
            ),
            (GPU,),
            ModelMetadata(
                private=False,
                gated=False,
                auto_map=False,
                files=("config.json", "model.safetensors"),
                safetensors=True,
                estimated_bytes=1,
                architectures=("InventedModel",),
                repository_bytes=1,
                pipeline_tag="text-generation",
                model_type="generative",
                backend_compatible=False,
            ),
        )
    with pytest.raises(SafetyError, match="omitted model metadata"):
        check_model_safety(
            dataclasses.replace(LEASE, model_metadata=None),
            (GPU,),
            ModelMetadata(
                private=False,
                gated=False,
                auto_map=False,
                files=("config.json", "model.safetensors"),
                safetensors=True,
                estimated_bytes=1,
                architectures=("InventedModel",),
                repository_bytes=1,
                pipeline_tag="fill-mask",
                model_type="encoder",
                backend_compatible=True,
            ),
        )


def test_model_type_and_gpu_safety_are_fail_closed() -> None:
    """Capability evidence must match and fit at 80 percent."""
    metadata = ModelMetadata(
        private=False,
        gated=False,
        auto_map=False,
        files=("config.json", "model.safetensors"),
        safetensors=True,
        estimated_bytes=1,
        architectures=("RobertaModel",),
        repository_bytes=1,
        pipeline_tag="fill-mask",
        model_type="encoder",
        backend_compatible=True,
    )
    lease = dataclasses.replace(LEASE, model_type="encoder")
    larger_gpu = dataclasses.replace(
        GPU,
        uuid="GPU-2",
        free_memory_bytes=30 * 1024**3,
        total_memory_bytes=40 * 1024**3,
    )
    assert check_model_safety(
        lease, (larger_gpu, GPU), metadata, free_disk_bytes=1, selected_gpu=GPU
    ).available_bytes == int(GPU.free_memory_bytes * 0.8)
    with pytest.raises(SafetyError, match="match"):
        check_model_safety(
            dataclasses.replace(lease, model_type="generative"), (GPU,), metadata
        )
    with pytest.raises(SafetyError, match="unsupported"):
        check_model_safety(
            dataclasses.replace(lease, model_type="unknown"), (GPU,), metadata
        )


def test_model_type_is_required_under_the_wire_name() -> None:
    """The lease decoder accepts only the capability-based model_type field."""
    wire = dataclasses.asdict(LEASE)
    wire["protocol_version"] = "volunteer-worker/v1"
    del wire["model_type"]
    with pytest.raises(ValueError, match="model_type"):
        lease_from_dict(wire)
    wire["model_type"] = "generative"
    wire["model_metadata"]["model_type"] = "generative"
    assert lease_from_dict(wire).model_type == "generative"


def test_pinned_vllm_registry_is_used_when_installed() -> None:
    """Exercise the pinned registry in environments that provide vLLM."""
    vllm = pytest.importorskip("vllm")
    version = getattr(vllm, "__version__", "")
    # macOS pins a newer vLLM to match vllm-metal; see pyproject.toml.
    assert version.startswith("0.30.0" if sys.platform == "darwin" else "0.27.1")
    assert safety._installed_backend_supports(
        model_type="generative",
        config=object(),
        architectures=("LlamaForCausalLM",),
        pipeline_tag="text-generation",
    )


def test_reauthentication_rejects_different_contributor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A replacement login preserves the active evidence and submits nothing.

    Args:
        monkeypatch:
            Pytest fixture for replacing dependencies during the test.
        tmp_path:
            Temporary directory for files created by the test.
    """
    state = StateStore(tmp_path)
    state.save_active(LEASE, github_login="old-login")
    state.save_auth("old-credential", "old-login")
    monkeypatch.setattr(
        runtime, "authenticate", lambda client, state: ("new-credential", "new-login")
    )
    worker = runtime.Worker(t.cast(BrokerProtocol, object()), state)
    with pytest.raises(runtime.AuthenticationIdentityError):
        worker._reauthenticate("old-credential", "old-login")
    assert state.load_active() is not None


def test_restart_requires_the_leased_gpu_uuid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A missing UUID-pinned GPU preserves evidence and performs no upload.

    Args:
        monkeypatch:
            Pytest fixture for replacing dependencies during the test.
        tmp_path:
            Temporary directory for files created by the test.
    """
    state = StateStore(tmp_path)
    state.save_active(LEASE, github_login="login")
    monkeypatch.setattr(
        runtime, "authenticate", lambda client, state: ("cred", "login")
    )
    broker = t.cast(BrokerProtocol, object())
    worker = runtime.Worker(
        client=broker,
        state=state,
        hardware_factory=lambda: dataclasses.replace(
            HARDWARE, gpus=(Gpu("A100", "GPU-other", 10, 20, "8.0", 4),)
        ),
    )

    with pytest.raises(NoGpuError):
        worker.run(once=True)
    assert state.load_active() is not None


def test_result_and_finalise_reauthenticate_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Upload and finalisation resume with a replacement same-login credential.

    Args:
        monkeypatch:
            Pytest fixture for replacing dependencies during the test.
        tmp_path:
            Temporary directory for files created by the test.
    """
    state = StateStore(tmp_path)
    state.save_auth("old", "contributor")
    credentials: list[str] = []
    monkeypatch.setattr(
        runtime, "authenticate", lambda client, state: ("new", "contributor")
    )
    worker = runtime.Worker(t.cast(BrokerProtocol, object()), state)
    worker._credential = "old"
    worker._login = "contributor"
    record = EEERecord({"id": "one"})

    class Broker:
        """Fake broker implementing the operation exercised by this test."""

        def finalise(self, credential: str, lease_id: str) -> str:
            """Finalise for this test.

            Args:
                credential:
                    Credential supplied to the test.
                lease_id:
                    Lease id supplied to the test.

            Returns:
                The value returned by the test helper.

            Raises:
                BrokerError:
                    If the simulated operation fails.
            """
            credentials.append(credential)
            if credential == "old":
                raise BrokerError("expired", status=401)
            return "stable-submission"

        def submit_result(
            self, credential: str, lease: object, result: EEERecord
        ) -> None:
            """Submit result for this test.

            Args:
                credential:
                    Credential supplied to the test.
                lease:
                    Lease supplied to the test.
                result:
                    Result supplied to the test.

            Raises:
                BrokerError:
                    If the simulated operation fails.
            """
            credentials.append(credential)
            if credential == "old":
                raise BrokerError("expired", status=401)

    worker.client = t.cast(BrokerProtocol, Broker())
    worker._submit_record("old", LEASE, record)
    assert worker._finalise("old", LEASE.lease_id) == "stable-submission"
    assert credentials == ["old", "new", "new"]
    assert state.load_auth() == ("new", "contributor")


def test_result_retry_honours_backoff_and_terminal_statuses(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Uploads retry transient responses but stop on lease and validation errors.

    Args:
        monkeypatch:
            Pytest fixture for replacing dependencies during the test.
        tmp_path:
            Temporary directory for files created by the test.
    """
    delays: list[float] = []
    monkeypatch.setattr(runtime.time, "sleep", delays.append)
    state = StateStore(tmp_path)
    worker = runtime.Worker(t.cast(BrokerProtocol, object()), state)
    worker._credential = "credential"
    worker._login = "contributor"
    record = EEERecord({"id": "one"})
    attempts = 0

    class Transient:
        """Broker fake that fails transiently before accepting uploads."""

        def submit_result(self, **kwargs: object) -> None:
            """Submit result for this test.

            Args:
                kwargs:
                    Kwargs supplied to the test.

            Raises:
                BrokerError:
                    If the simulated operation fails.
            """
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise BrokerError("busy", status=503, retry_after=0)

    worker.client = t.cast(BrokerProtocol, Transient())
    worker._submit_record("credential", LEASE, record)
    assert attempts == 3
    assert delays == [0, 0]

    for status in (409, 422):

        class Terminal:
            """Broker fake that returns a non-retryable upload error."""

            def submit_result(self, **kwargs: object) -> None:
                """Submit result for this test.

                Args:
                    kwargs:
                        Kwargs supplied to the test.

                Raises:
                    BrokerError:
                        If the simulated operation fails.
                """
                raise BrokerError("terminal", status=status)

        worker.client = t.cast(BrokerProtocol, Terminal())
        with pytest.raises(BrokerError):
            worker._submit_record("credential", LEASE, record)


def test_vllm_inspection_rejects_pooling_only_architecture(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Inferred causal metadata still requires a generative installed backend.

    Args:
        monkeypatch:
            Pytest fixture for replacing dependencies during the test.
        tmp_path:
            Directory containing the local model configuration.
    """

    class Info:
        """Fake repository metadata returned by the Hub API."""

        is_text_generation_model = False
        is_pooling_model = True

    class Registry:
        """Minimal vLLM registry used by the architecture inspection test."""

        models = {"PoolingForCausalLM": object()}

        @staticmethod
        def get_supported_archs() -> object:
            """Return the architectures supported by the fake registry.

            Returns:
                The registry architecture names.
            """
            return Registry.models.keys()

        @staticmethod
        def inspect_model_cls(
            architectures: object, config: object
        ) -> tuple[Info, str]:
            """Inspect model cls for this test.

            Args:
                architectures:
                    Architectures supplied to the test.
                config:
                    Config supplied to the test.

            Returns:
                The value returned by the test helper.
            """
            return Info(), "PoolingForCausalLM"

    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    registry_module = types.ModuleType("vllm.model_executor.models.registry")
    registry_module.ModelRegistry = Registry
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor", types.ModuleType("vllm.model_executor")
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.models",
        types.ModuleType("vllm.model_executor.models"),
    )
    monkeypatch.setitem(
        sys.modules, "vllm.model_executor.models.registry", registry_module
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps({"model_type": "llama", "architectures": ["PoolingForCausalLM"]}),
        encoding="utf-8",
    )
    hub_info = types.SimpleNamespace(
        id="org/model",
        private=False,
        gated=False,
        pipeline_tag=None,
        siblings=[types.SimpleNamespace(rfilename="model.safetensors", size=100)],
    )
    monkeypatch.setattr(
        safety,
        "HfApi",
        lambda **kwargs: types.SimpleNamespace(model_info=lambda **kwargs: hub_info),
    )
    monkeypatch.setattr(safety, "hf_hub_download", lambda **kwargs: str(config_path))
    with pytest.raises(SafetyError, match="installed evaluation backend"):
        safety.HuggingFaceMetadata().fetch(model_id="org/model")
    Info.is_text_generation_model = True
    Info.is_pooling_model = False
    metadata = safety.HuggingFaceMetadata().fetch(model_id="org/model")
    assert metadata.pipeline_tag == "text-generation"
    assert metadata.model_type == "generative"
    assert metadata.backend_compatible
