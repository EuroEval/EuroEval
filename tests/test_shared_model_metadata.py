"""Public tests for shared model classification rules."""

import pytest

from euroeval_shared import (
    derive_model_type,
    infer_pipeline_tag,
    resolve_model_metadata,
)


def test_admission_infers_only_unambiguous_causal_architectures() -> None:
    """Missing volunteer pipeline tags only infer from explicit causal architecture."""
    metadata = resolve_model_metadata(
        pipeline_tag=None, config={"architectures": ["XForCausalLM"], "model_type": "x"}
    )
    assert metadata.pipeline_tag == "text-generation"
    assert metadata.model_type == "generative"
    with pytest.raises(ValueError):
        resolve_model_metadata(
            pipeline_tag=None,
            config={"architectures": ["BertModel"], "model_type": "bert"},
        )


def test_admission_rejects_contradictory_capability_metadata() -> None:
    """Reject tags and flags that claim incompatible model capabilities."""
    for tag, flag in (("text-generation", True), ("text2text-generation", False)):
        with pytest.raises(ValueError):
            resolve_model_metadata(
                pipeline_tag=tag,
                config={
                    "architectures": ["Model"],
                    "model_type": "model",
                    "is_encoder_decoder": flag,
                },
            )
    assert (
        derive_model_type(pipeline_tag="text2text-generation", is_encoder_decoder=True)
        == "generative"
    )


def test_runtime_inference_uses_injected_catalogue_and_legacy_fallback() -> None:
    """Keep runtime inference dependent on injected Transformers catalogue values."""
    assert (
        infer_pipeline_tag(
            architectures=["Catalogued"], generative_architectures=("Catalogued",)
        )
        == "text-generation"
    )
    assert infer_pipeline_tag(architectures=["CustomForCausalLM"]) == "text-generation"
    assert infer_pipeline_tag(architectures=None) == "fill-mask"
    assert infer_pipeline_tag(architectures=["BertModel"]) == "fill-mask"
