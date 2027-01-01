"""Pure model metadata classification shared by EuroEval runtimes."""

from __future__ import annotations

import collections.abc as c
import dataclasses
import typing as t

GENERATIVE_PIPELINE_TAGS = [
    "text-generation",
    "text2text-generation",
    "image-text-to-text",
    "audio-text-to-text",
    "video-text-to-text",
    "any-to-any",
]

ModelType = t.Literal["encoder", "generative"]


@dataclasses.dataclass(frozen=True)
class ModelClassification:
    """Validated pipeline and capability evidence for a model."""

    pipeline_tag: str
    architectures: tuple[str, ...]
    model_type: ModelType
    is_encoder_decoder: bool | None


def resolve_model_metadata(
    *, pipeline_tag: object, config: c.Mapping[str, object]
) -> ModelClassification:
    """Validate volunteer-facing metadata with conservative missing-tag inference.

    Unlike runtime catalogue inference, admission infers a missing pipeline only when
    every declared architecture explicitly contains ``ForCausalLM``.

    Args:
        pipeline_tag: Hub pipeline tag or ``None``.
        config: Parsed model configuration.

    Returns:
        Immutable validated model classification.

    Raises:
        ValueError: If metadata is malformed, unsupported, or contradictory.
    """
    architectures = config.get("architectures")
    if (
        not isinstance(architectures, list)
        or not architectures
        or any(not isinstance(item, str) or not item.strip() for item in architectures)
    ):
        raise ValueError("The model config has no unambiguous architectures.")
    model_name = config.get("model_type")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("The model config omitted model_type.")
    flag = config.get("is_encoder_decoder")
    if "is_encoder_decoder" in config and not isinstance(flag, bool):
        raise ValueError("The model config has an invalid encoder-decoder flag.")
    tag = pipeline_tag
    if tag is None:
        if all("ForCausalLM" in name for name in architectures):
            tag = infer_pipeline_tag(architectures=architectures)
        else:
            raise ValueError("Hugging Face omitted an unambiguous pipeline tag.")
    if not isinstance(tag, str) or not tag.strip():
        raise ValueError("Hugging Face returned an invalid pipeline tag.")
    if tag in {"conversational", "text-to-audio", "automatic-speech-recognition"}:
        raise ValueError(
            "The model pipeline is not supported for volunteer evaluation."
        )
    model_type = derive_model_type(pipeline_tag=tag, is_encoder_decoder=flag)
    if model_type is None:
        raise ValueError("The model has contradictory capability metadata.")
    return ModelClassification(
        pipeline_tag=tag,
        architectures=tuple(architectures),
        model_type=model_type,
        is_encoder_decoder=flag if isinstance(flag, bool) else None,
    )


def derive_model_type(
    *, pipeline_tag: str | None, is_encoder_decoder: object = None
) -> ModelType | None:
    """Classify a non-empty pipeline tag unless encoder-decoder evidence conflicts.

    Args:
        pipeline_tag: Hub pipeline tag, or ``None`` if absent.
        is_encoder_decoder: Optional boolean encoder-decoder flag.

    Returns:
        The broad model type, or ``None`` for absent, malformed, or conflicting data.
    """
    if not isinstance(pipeline_tag, str) or not pipeline_tag.strip():
        return None
    if is_encoder_decoder is not None and not isinstance(is_encoder_decoder, bool):
        return None
    generative = pipeline_tag in GENERATIVE_PIPELINE_TAGS
    if is_encoder_decoder is True and not generative:
        return None
    if pipeline_tag == "text-generation" and is_encoder_decoder is True:
        return None
    if pipeline_tag == "text2text-generation" and is_encoder_decoder is False:
        return None
    return "generative" if generative else "encoder"


def infer_pipeline_tag(
    *,
    architectures: c.Sequence[str] | None,
    generative_architectures: c.Collection[object] = (),
) -> str:
    """Apply EuroEval's legacy architecture inference using injected task mappings.

    Args:
        architectures: Config architecture names, or ``None`` when unavailable.
        generative_architectures: Classes from the installed Transformers mappings.

    Returns:
        ``text-generation`` for a catalogue match or causal-LM suffix, otherwise
        ``fill-mask``.
    """
    catalogue = set(generative_architectures)
    if architectures is not None and (
        any(name in catalogue for name in architectures)
        or any("ForCausalLM" in name for name in architectures)
    ):
        return "text-generation"
    return "fill-mask"
