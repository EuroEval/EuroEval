"""Utility functions for the Every Eval Ever (EEE) output format."""

import collections.abc as c
import datetime
import json
import math
import time
import typing as t

from .constants import EEE_SCHEMA_VERSION

if t.TYPE_CHECKING:
    from .data_models import BenchmarkResult


def benchmark_result_from_eee_dict(config: dict) -> "BenchmarkResult":
    """Create a BenchmarkResult from an Every Eval Ever format dictionary.

    Reconstructs a full `BenchmarkResult` from a dictionary conforming to the
    Every Eval Ever (EEE) JSON schema v0.2.1.  This function is the inverse of
    `benchmark_result_to_eee_dict` and enables lossless round-trips.

    Args:
        config:
            A dictionary conforming to the EEE JSON schema v0.2.1, as produced
            by `benchmark_result_to_eee_dict`.

    Returns:
        The reconstructed benchmark result.

    Raises:
        ValueError: If candidate scoring metadata is misplaced or malformed.
    """
    from .data_models import BenchmarkResult  # noqa: PLC0415

    model_info = config.get("model_info", {})
    eval_library = config.get("eval_library", {})
    if not isinstance(eval_library, dict):
        raise ValueError("Invalid EEE evaluation library metadata")
    if any(
        "use_candidate_loglikelihood" in section for section in (config, eval_library)
    ):
        raise ValueError(
            "EEE candidate log-likelihood metadata belongs in "
            "eval_library.additional_details"
        )
    eval_lib_additional = eval_library.get("additional_details", {})
    if not isinstance(eval_lib_additional, dict):
        raise ValueError("Invalid EEE evaluation library additional details")
    use_candidate_loglikelihood = parse_candidate_mode(additional=eval_lib_additional)
    evaluation_results: c.Sequence[dict] = config.get("evaluation_results", [])

    model = model_info.get("name", "")
    model_additional = model_info.get("additional_details", {})
    inference_engine = model_info.get("inference_engine") or {}

    if evaluation_results:
        dataset = evaluation_results[0].get("source_data", {}).get("dataset_name", "")
    else:
        dataset = eval_lib_additional.get("dataset", "")

    raw_results_json = eval_lib_additional.get("raw_results", "[]")
    try:
        raw_results = json.loads(raw_results_json)
    except json.JSONDecodeError:
        raw_results = []

    total_dict: dict[str, float] = {}
    for eval_result in evaluation_results:
        metric_name = eval_result.get("evaluation_name", "")
        score_details = eval_result.get("score_details", {})
        total_dict[metric_name] = score_details.get("score", 0.0)

        uncertainty = score_details.get("uncertainty", {})
        ci_info = uncertainty.get("confidence_interval", {})
        if "lower" in ci_info and "upper" in ci_info:
            ci_half_width = (ci_info["upper"] - ci_info["lower"]) / 2
            total_dict[f"{metric_name}_ci95_halfwidth"] = ci_half_width

        details = score_details.get("details", {})
        if (
            "num_failed_instances" in details
            and "num_failed_instances" not in total_dict
        ):
            total_dict["num_failed_instances"] = float(details["num_failed_instances"])

    results = {"raw": raw_results, "total": total_dict}

    languages_json = eval_lib_additional.get("languages", "[]")
    try:
        languages: list[str] = json.loads(languages_json)
    except json.JSONDecodeError:
        languages = []

    # Metadata
    commercially_licensed = parse_optional_bool(
        model_additional.get(
            "commercially_licensed", config.get("commercially_licensed")
        )
    )
    open = parse_optional_bool(model_additional.get("open", config.get("open")))
    trained_from_scratch = parse_optional_bool(
        model_additional.get("trained_from_scratch", config.get("trained_from_scratch"))
    )
    release_date = parse_optional_str(
        model_additional.get("release_date", config.get("release_date"))
    )
    canary_evidence: dict[str, object] | None = None
    raw_canary_evidence = eval_lib_additional.get("contamination_canary_evidence")
    if raw_canary_evidence is not None:
        try:
            parsed_canary = (
                json.loads(raw_canary_evidence)
                if isinstance(raw_canary_evidence, str)
                else raw_canary_evidence
            )
            if isinstance(parsed_canary, dict):
                canary_evidence = parsed_canary
        except json.JSONDecodeError:
            pass

    return BenchmarkResult(
        dataset=dataset,
        task=eval_lib_additional.get("task", ""),
        languages=languages,
        model=model,
        results=results,
        num_model_parameters=int(
            model_additional.get("num_model_parameters", "0") or "0"
        ),
        max_sequence_length=int(
            model_additional.get("max_sequence_length", "0") or "0"
        ),
        vocabulary_size=int(model_additional.get("vocabulary_size", "0") or "0"),
        merge=model_additional.get("merge", "false") == "true",
        generative=model_additional.get("generative", "false") == "true",
        generative_type=parse_optional_str(model_additional.get("generative_type")),
        few_shot=parse_optional_bool(eval_lib_additional.get("few_shot")),
        validation_split=parse_optional_bool(
            eval_lib_additional.get("validation_split")
        ),
        use_bits_per_character=parse_optional_bool(
            eval_lib_additional.get("use_bits_per_character")
        ),
        use_candidate_loglikelihood=use_candidate_loglikelihood,
        euroeval_version=parse_optional_str(
            None
            if eval_library.get("version") == "unknown"
            else eval_library.get("version")
        ),
        transformers_version=parse_optional_str(
            eval_lib_additional.get("transformers_version")
        ),
        torch_version=parse_optional_str(eval_lib_additional.get("torch_version")),
        vllm_version=parse_optional_str(eval_lib_additional.get("vllm_version")),
        xgrammar_version=parse_optional_str(
            eval_lib_additional.get("xgrammar_version")
        ),
        litellm_version=parse_optional_str(eval_lib_additional.get("litellm_version")),
        laya_version=parse_optional_str(
            inference_engine.get("version")
            if inference_engine.get("name") == "laya"
            else None
        ),
        model_type=parse_optional_str(model_additional.get("model_type")),
        inference_engine=parse_optional_str(inference_engine.get("name")),
        commercially_licensed=commercially_licensed,
        open=open,
        trained_from_scratch=trained_from_scratch,
        release_date=release_date,
        contamination_canary_evidence=canary_evidence,
    )


def parse_candidate_mode(additional: dict) -> bool:
    """Parse the EEE candidate scoring flag without coercing malformed values.

    Args:
        additional: EEE evaluation library additional details.

    Returns:
        The scoring mode, defaulting to false only when the field is absent.

    Raises:
        ValueError: If the flag is neither a boolean nor a boolean string.
    """
    value = additional.get("use_candidate_loglikelihood", False)
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    raise ValueError("Invalid candidate log-likelihood metadata")


def parse_optional_bool(value: str | bool | None) -> bool | None:
    """Parse a string-encoded or bool optional boolean value.

    Args:
        value:
            The value to parse. `None` maps to `None`; bool values are
            returned as-is; string values are compared case-insensitively
            to `"true"`.

    Returns:
        `None` if value is `None`, otherwise a boolean.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    return value.lower() == "true"


def parse_optional_str(value: str | None) -> str | None:
    """Parse a string-encoded optional string value.

    Args:
        value:
            The string to parse.  `None` maps to `None`.

    Returns:
        `None` if value is `None`, otherwise the original string.
    """
    return None if value is None else value


def benchmark_result_to_eee_dict(result: "BenchmarkResult") -> dict:
    """Convert a BenchmarkResult to the Every Eval Ever (EEE) format.

    Produces a dictionary conforming to the Every Eval Ever JSON schema v0.2.1
    (https://github.com/evaleval/every_eval_ever/blob/main/eval.schema.json).
    The resulting dict can be written directly to
    `euroeval_benchmark_results.jsonl` and later reconstructed without loss via
    `benchmark_result_from_eee_dict`.

    The mapping is as follows:

    * Top-level fields: `schema_version`, `evaluation_id`,
      `evaluation_timestamp`, `retrieved_timestamp`, `source_metadata`.
    * `model_info`: model `id`/`name` plus EuroEval-specific details
      (`num_model_parameters`, `max_sequence_length`, `vocabulary_size`,
      `merge`, `generative`, `generative_type`) in `additional_details`.
    * `eval_library`: `name="euroeval"`, library version, and evaluation
      context (languages, task, shot config, library versions, raw per-iteration
      scores) in `additional_details`.
    * `evaluation_results`: one entry per metric. The 95 % confidence interval
      half-width stored in the `_ci95_halfwidth` or legacy `_se` keys is exposed as a
      `confidence_interval` with `confidence_level: 0.95`. Speed metrics do not include
      `score_type`,
      `min_score`, or `max_score` because tokens-per-second has no fixed upper
      bound.
    * `hallucination_rate` uses a 0–100 continuous range and is lower-is-better;
      `bits_per_character` is lower-is-better, continuous and nonnegative, with
      no maximum score.

    Args:
        result:
            The benchmark result to convert.

    Returns:
        A dictionary matching the EEE JSON schema v0.2.1.
    """
    current_time = time.time()
    retrieved_timestamp = str(int(current_time))
    evaluation_timestamp = datetime.datetime.fromtimestamp(
        current_time, tz=datetime.timezone.utc
    ).isoformat()
    evaluation_id = f"{result.dataset}/{result.model}/{retrieved_timestamp}"

    total_results: dict[str, float] = {}
    raw_results: list = []
    if isinstance(result.results, dict):
        if "total" in result.results and isinstance(result.results["total"], dict):
            total_results = result.results["total"]  # ty: ignore[invalid-assignment]
        if "raw" in result.results:
            raw_results = list(result.results["raw"])

    num_samples = len(raw_results)

    metric_names = [
        k
        for k in total_results
        if not k.endswith(("_se", "_ci95_halfwidth")) and k != "num_failed_instances"
    ]

    num_failed = total_results.get("num_failed_instances", 0.0)

    evaluation_results = []
    for metric_name in metric_names:
        score = total_results[metric_name]
        ci_key = f"{metric_name}_ci95_halfwidth"
        if ci_key in total_results:
            ci_half_width = total_results[ci_key]
        else:
            ci_half_width = total_results.get(f"{metric_name}_se", float("nan"))

        score_details: dict = {
            "score": score,
            "details": {"num_failed_instances": str(num_failed)},
        }

        uncertainty: dict = {}
        if not math.isnan(ci_half_width):
            uncertainty["confidence_interval"] = {
                "lower": score - ci_half_width,
                "upper": score + ci_half_width,
                "confidence_level": 0.95,
                "method": "bootstrap",
            }
        if num_samples > 0:
            uncertainty["num_samples"] = num_samples
        if uncertainty:
            score_details["uncertainty"] = uncertainty

        normalized_metric_name = metric_name.removeprefix("test_")
        is_speed_metric = "speed" in metric_name
        is_lower_is_better = normalized_metric_name in {
            "hallucination_rate",
            "bits_per_character",
        }
        metric_config: dict = {"lower_is_better": is_lower_is_better}
        if not is_speed_metric:
            metric_config["score_type"] = "continuous"
            metric_config["min_score"] = -100 if normalized_metric_name == "mcc" else 0
            if normalized_metric_name != "bits_per_character":
                metric_config["max_score"] = 100

        evaluation_results.append(
            {
                "evaluation_name": metric_name,
                "source_data": {
                    "dataset_name": result.dataset,
                    "source_type": "hf_dataset",
                },
                "metric_config": metric_config,
                "score_details": score_details,
            }
        )

    inference_engine = _result_inference_engine(result=result)
    model_additional_details: dict = {
        "num_model_parameters": str(result.num_model_parameters),
        "max_sequence_length": str(result.max_sequence_length),
        "vocabulary_size": str(result.vocabulary_size),
        "merge": str(result.merge).lower(),
        "generative": str(result.generative).lower(),
        "generative_type": result.generative_type
        if result.generative_type is not None
        else None,
    }
    if result.model_type is not None:
        model_additional_details["model_type"] = result.model_type

    # Preserve EuroEval-specific metadata fields
    if result.commercially_licensed is not None:
        model_additional_details["commercially_licensed"] = result.commercially_licensed
    if result.open is not None:
        model_additional_details["open"] = result.open
    if result.trained_from_scratch is not None:
        model_additional_details["trained_from_scratch"] = result.trained_from_scratch
    if result.release_date is not None:
        model_additional_details["release_date"] = result.release_date

    model_info: dict = {
        "name": result.model,
        "id": result.model,
        "additional_details": model_additional_details,
    }
    if inference_engine:
        model_info["inference_engine"] = inference_engine

    eval_lib_additional_details = {
        "dataset": result.dataset,
        "languages": json.dumps(list(result.languages), ensure_ascii=False),
        "task": result.task,
        "few_shot": str(result.few_shot).lower()
        if result.few_shot is not None
        else None,
        "validation_split": str(result.validation_split).lower()
        if result.validation_split is not None
        else None,
        "use_bits_per_character": str(result.use_bits_per_character).lower()
        if result.use_bits_per_character is not None
        else None,
        "transformers_version": result.transformers_version or None,
        "torch_version": result.torch_version or None,
        "vllm_version": result.vllm_version or None,
        "xgrammar_version": result.xgrammar_version or None,
        "litellm_version": result.litellm_version or None,
        "laya_version": result.laya_version or None,
        "raw_results": json.dumps(raw_results, ensure_ascii=False),
    }
    if result.use_candidate_loglikelihood:
        eval_lib_additional_details["use_candidate_loglikelihood"] = "true"
    if result.contamination_canary_evidence is not None:
        eval_lib_additional_details["contamination_canary_evidence"] = json.dumps(
            result.contamination_canary_evidence,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    return {
        "schema_version": EEE_SCHEMA_VERSION,
        "evaluation_id": evaluation_id,
        "evaluation_timestamp": evaluation_timestamp,
        "retrieved_timestamp": retrieved_timestamp,
        "source_metadata": {
            "source_name": "EuroEval",
            "source_type": "evaluation_run",
            "source_organization_name": "EuroEval",
            "source_organization_url": "https://euroeval.com",
            "evaluator_relationship": "third_party",
        },
        "model_info": model_info,
        "eval_library": {
            "name": "euroeval",
            "version": result.euroeval_version or "unknown",
            "additional_details": eval_lib_additional_details,
        },
        "evaluation_results": evaluation_results,
    }


def _result_inference_engine(result: "BenchmarkResult") -> dict:
    """Build inference-engine provenance, falling back for legacy records.

    Args:
        result:
            The benchmark result whose inference backend is recorded.

    Returns:
        The EEE inference-engine object, or an empty dict when unknown.
    """
    engine_name = result.inference_engine

    # Infer the backend for older result records which did not store it.
    if engine_name is None:
        if result.litellm_version:
            engine_name = "litellm"
        elif result.vllm_version:
            engine_name = "vllm"
        elif result.transformers_version:
            engine_name = "transformers"
    engine_versions = {
        "litellm": result.litellm_version,
        "vllm": result.vllm_version,
        "transformers": result.transformers_version,
        "laya": result.laya_version,
    }
    engine_version = engine_versions.get(engine_name) if engine_name else None
    if engine_name is None:
        return {}
    return (
        {"name": engine_name, "version": engine_version}
        if engine_version
        else {"name": engine_name}
    )
