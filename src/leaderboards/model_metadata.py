"""Model classification and metadata fixing for result records.

These helpers determine model attributes (generative type, licensing,
openness, merge/scratch status) and fill in or repair missing metadata
fields on records before they are processed into leaderboards.
"""

from __future__ import annotations

import logging
import re
import shutil
import typing as t
import urllib.parse
import warnings
from copy import deepcopy

import httpx
from huggingface_hub import HfApi
from huggingface_hub.errors import (
    GatedRepoError,
    HFValidationError,
    LocalTokenNotFoundError,
)
from huggingface_hub.hf_api import RepositoryNotFoundError
from requests.exceptions import RequestException
from tqdm.auto import tqdm

from euroeval.benchmark_modules.hf import get_model_release_date
from euroeval.benchmark_modules.litellm import (
    get_annotated_release_date,
    get_api_model_release_date,
)
from euroeval.date_utils import normalise_release_date
from euroeval.numeric_model_metadata import (
    positive_context_length,
    positive_integer,
    recover_numeric_metadata,
)
from euroeval.string_utils import split_model_id

from .cache import Cache, _is_hf_url_for_model
from .constants import (
    API_MODEL_PATTERNS,
    GENERATIVE_TYPE_KEYWORDS,
    HF_URL_HOSTS,
    PERMISSIVE_LICENSES,
    RESULTS_DIR,
)
from .link_generation import ask_user_to_remove_model, generate_model_url
from .record_fields import get_few_shot, get_task, get_version
from .records import get_bool_field, get_model_name, plain_model_id
from .result_identity import sanitise_model_dir_name

logger = logging.getLogger(__name__)


def add_missing_entries(
    record: dict, trained_from_scratch_patterns: list[re.Pattern], cache: Cache
) -> dict:
    """Adds missing entries to a record.

    Fields are stored in their appropriate nested locations within the EEE
    record (``model_info`` and ``eval_library``).

    Args:
        record:
            A record from the JSONL file.
        trained_from_scratch_patterns:
            A list of regex patterns for trained-from-scratch models.
        cache:
            The cache.

    Returns:
        The record with missing entries added.
    """
    model_info = record.setdefault("model_info", {})
    model_additional = model_info.setdefault("additional_details", {})
    eval_lib = record.setdefault("eval_library", {})
    eval_additional = eval_lib.setdefault("additional_details", {})

    if "validation_split" not in eval_additional:
        eval_additional["validation_split"] = False
    if "few_shot" not in eval_additional:
        eval_additional["few_shot"] = True
    if "generative" not in model_additional:
        model_additional["generative"] = False
    if "generative_type" not in model_additional:
        model_additional["generative_type"] = _get_generative_type(
            record=record, cache=cache
        )
    model_id = split_model_id(
        model_id=plain_model_id(_model_id_from_record(record=record))
    ).model_id
    stored_merge = model_additional.get("merge")
    if stored_merge is True or stored_merge == "true":
        cache.merge[model_id] = True
    if stored_merge is not True and stored_merge != "true":
        if model_id not in cache.merge_checked:
            if cache.merge.get(model_id) is not True:
                cache.merge.pop(model_id, None)
                is_merge(record=record, cache=cache)
            cache.merge_checked.add(model_id)
        if model_id in cache.merge:
            model_additional["merge"] = cache.merge[model_id]
        else:
            model_additional["merge"] = is_merge(record=record, cache=cache)
    else:
        model_additional["merge"] = True

    if "commercially_licensed" not in model_additional:
        model_additional["commercially_licensed"] = is_commercially_licensed(
            record=record, cache=cache
        )
    if "open" not in model_additional:
        model_additional["open"] = is_open(record=record, cache=cache)
    if "trained_from_scratch" not in model_additional:
        model_additional["trained_from_scratch"] = is_trained_from_scratch(
            record=record,
            trained_from_scratch_patterns=trained_from_scratch_patterns,
            cache=cache,
        )
    if "model_url" not in model_additional or model_additional["model_url"] is None:
        model_additional["model_url"] = _generate_model_url_with_cache(
            model_id=_model_id_from_record(record=record), cache=cache
        )
    model_additional["release_date"] = _get_release_date(record=record, cache=cache)
    _add_numeric_metadata(record=record, additional=model_additional, cache=cache)

    return record


def _add_numeric_metadata(record: dict, additional: dict, cache: Cache) -> None:
    """Recover absent numeric fields for a confirmed public Hub repository.

    Args:
        record:
            The result record being enriched.
        additional:
            Its model metadata details.
        cache:
            Per-run metadata cache shared across result records.
    """
    model_id = plain_model_id(get_model_name(record=record))
    model_url = additional.get("model_url")
    if (
        additional.get("open") is not True
        or not model_url
        or not _is_hf_url_for_model(model_url, model_id)
    ):
        return
    fields = ("num_model_parameters", "vocabulary_size", "max_sequence_length")
    validators = {
        "num_model_parameters": positive_integer,
        "vocabulary_size": positive_integer,
        "max_sequence_length": positive_context_length,
    }
    if not any(validators[field](additional.get(field)) is None for field in fields):
        return
    if (
        "max_sequence_length" in additional
        and positive_context_length(additional["max_sequence_length"]) is None
    ):
        additional.pop("max_sequence_length")
    if cache.numeric_metadata_attempts.get(model_id, 0) < 2:
        cache.numeric_metadata_attempts[model_id] = (
            cache.numeric_metadata_attempts.get(model_id, 0) + 1
        )
        values = recover_numeric_metadata(model_id=model_id)
        for field, value in values.items():
            if validators[field](value) is not None:
                cache.numeric_metadata.setdefault(model_id, {})[field] = value
    for field in fields:
        if validators[field](additional.get(field)) is None:
            recovered = cache.numeric_metadata.get(model_id, {}).get(field)
            if recovered is not None:
                additional[field] = recovered


def _generate_model_url_with_cache(model_id: str, cache: Cache) -> str | None:
    """Generates a model URL using a cache.

    When no URL can be generated, the operator is asked whether to drop the
    model from the results. A "keep" decision is cached so the prompt isn't
    repeated; a "remove" decision deletes the model's result file. Both
    decisions are persisted by ``ask_user_to_remove_model``.

    Args:
        model_id:
            The model ID.
        cache:
            The cache.

    Returns:
        The model URL, or None if no URL could be generated.
    """
    removal_identity = model_id
    model_id = split_model_id(model_id=plain_model_id(model_id)).model_id
    if model_id in cache.model_url:
        return cache.model_url[model_id]

    model_url = generate_model_url(model_id=model_id)
    if model_url is None and ask_user_to_remove_model(model_id=model_id):
        _remove_model_results(model_id=removal_identity)
        cache.removed_models.add(removal_identity)
    cache.model_url[model_id] = model_url
    return model_url


def _remove_model_results(model_id: str) -> None:
    """Delete a model's result directory from RESULTS_DIR.

    ``RESULTS_DIR`` is the source of truth for the leaderboard, so removing
    the directory drops the model from future builds.

    Args:
        model_id:
            The model id whose result directory should be removed.
    """
    model_dir = RESULTS_DIR / sanitise_model_dir_name(model_id)
    shutil.rmtree(model_dir, ignore_errors=True)
    logger.info(f"Removed result directory {model_dir.name} for {model_id}.")


def _get_generative_type(record: dict, cache: Cache) -> str | None:
    """Asks for the generative type of a model.

    Args:
        record:
            A record from the JSONL file.
        cache:
            The cache.

    Returns:
        The generative type of the model.
    """
    raw_model_id = _model_id_from_record(record=record)

    # Check special suffixes first
    if "#thinking" in raw_model_id:
        cache.generative_type[raw_model_id] = "reasoning"
        return "reasoning"
    if "#no-thinking" in raw_model_id:
        cache.generative_type[raw_model_id] = "instruction_tuned"
        return "instruction_tuned"

    # Normalise model ID
    model_id = split_model_id(model_id=plain_model_id(raw_model_id)).model_id

    while True:
        # Check cache
        if model_id in cache.generative_type:
            return cache.generative_type[model_id]

        # Try keyword inference
        inferred_type = _get_generative_type_from_keywords(model_id=model_id)
        if inferred_type is not None:
            cache.generative_type[model_id] = inferred_type
            return inferred_type

        # Ask user
        msg = f"What is the generative type of {model_id!r}?"
        if "/" in model_id:
            msg += f" (https://hf.co/{model_id})"
        msg += " [0=null, 1=base, 2=instruction_tuned, 3=reasoning] "
        with tqdm.external_write_mode():
            user_input = input(msg)
        parsed = _parse_generative_type_input(user_input)
        if parsed == "EXPLICIT_NULL":
            cache.generative_type[model_id] = None
            return None
        if parsed is not None:
            cache.generative_type[model_id] = parsed
            return parsed
        logger.error("Invalid input. Please try again.")


def _get_generative_type_from_keywords(model_id: str) -> str | None:
    """Try to infer generative type from model ID keywords.

    Args:
        model_id:
            The model ID to check.

    Returns:
        The inferred generative type or None.
    """
    for keywords, gen_type in GENERATIVE_TYPE_KEYWORDS:
        if any(
            re.search(pattern=keyword, string=model_id, flags=re.IGNORECASE)
            for keyword in keywords
        ):
            return gen_type
    return None


def _model_id_from_record(record: dict) -> str:
    """Return the model id from a record, unwrapping an HTML anchor tag.

    Args:
        record:
            A record from the JSONL file.

    Returns:
        The model id, with any surrounding anchor tag stripped.
    """
    model_id = record.get("model_info", {}).get("id") or get_model_name(record)
    if model_id.startswith("<a href="):
        model_id_match = re.search(r">(.+?)<", model_id)
        if model_id_match:
            return model_id_match.group(1)
    return model_id


def _parse_generative_type_input(
    user_input: str,
) -> str | None | t.Literal["EXPLICIT_NULL"]:
    """Parse user input for generative type.

    Args:
        user_input:
            The raw user input string.

    Returns:
        The parsed generative type, "EXPLICIT_NULL" for 0/null input, or None if
        invalid.
    """
    input_lower = user_input.lower()
    if input_lower in {"0", "null"}:
        return "EXPLICIT_NULL"
    if input_lower in {"1", "base"}:
        return "base"
    if input_lower in {"2", "instruction_tuned"}:
        return "instruction_tuned"
    if input_lower in {"3", "reasoning"}:
        return "reasoning"
    return None


def _get_release_date(record: dict, cache: Cache) -> str | None:
    """Get a model release date, using cached metadata when available.

    Args:
        record:
            An EEE result record.
        cache:
            The model metadata cache.

    Returns:
        The ISO-formatted release date, or None if no date can be determined.
    """
    additional = record["model_info"]["additional_details"]
    existing = normalise_release_date(additional.get("release_date"))
    if existing is not None:
        return existing

    model_id = split_model_id(
        model_id=plain_model_id(_model_id_from_record(record=record))
    ).model_id
    if model_id in cache.release_date:
        cached = cache.release_date[model_id]
        if cached is None:
            return None
        normalised_cached = normalise_release_date(cached)
        if normalised_cached is None:
            del cache.release_date[model_id]
        else:
            return normalised_cached

    model_url = additional.get("model_url") or cache.model_url.get(model_id)
    if _is_api_model(model_id=model_id) or _is_non_hf_url(model_url=model_url):
        release_date = get_api_model_release_date(model_id)
    else:
        release_date = get_model_release_date(
            hf_api=HfApi(), model_id=model_id, revision="main", token=None
        )
        if release_date is None:
            # Not a readable Hub repo either, e.g. a gated or renamed one:
            # fall back to the manual annotations rather than leaving the
            # model without a date.
            release_date = get_annotated_release_date(model_id=model_id)
    cache.release_date[model_id] = release_date
    return release_date


def _is_api_model(model_id: str) -> bool:
    """Whether a model ID names a hosted API model rather than a Hub repo.

    Keying on the ID rather than on a stored `model_url` matters: the URL is
    itself only filled in when it can be generated, so a model whose repo has
    since been renamed or deleted would otherwise be routed to the API
    lookup, which knows nothing about it.

    Args:
        model_id:
            The model ID.

    Returns:
        True if the ID matches one of the API model patterns.
    """
    plain = plain_model_id(model_id).split("#")[0]
    return any(pattern.fullmatch(plain) for pattern in API_MODEL_PATTERNS)


def _is_non_hf_url(model_url: str | None) -> bool:
    """Whether a recorded model URL points at a provider rather than the Hub.

    Args:
        model_url:
            The model URL, if one is recorded.

    Returns:
        True if a URL is recorded and it is not a Hugging Face URL.
    """
    if not isinstance(model_url, str) or not model_url:
        return False
    return urllib.parse.urlparse(model_url).netloc not in HF_URL_HOSTS


def is_commercially_licensed(record: dict, cache: Cache) -> bool:
    """Determine if a model is commercially licensed.

    First checks the cache, then tries best-effort inference from the
    Hugging Face model licence. Falls back to user prompt if licence
    cannot be inferred.

    Args:
        record:
            A record from the JSONL file.
        cache:
            The cache.

    Returns:
        Whether the model is commercially licensed.
    """
    model_id = split_model_id(
        model_id=plain_model_id(_model_id_from_record(record=record))
    ).model_id

    # Assume that non-generative models are always commercially licensed
    if not get_bool_field(record, "generative", True):
        cache.commercially_licensed[model_id] = True
        return True

    # Check cache first
    if model_id in cache.commercially_licensed:
        return cache.commercially_licensed[model_id]

    # Best-effort inference from HF licence
    # Use a separate cache dict since inference can return None on error
    licence_cache: dict[str, bool | None] = {}
    inferred = _infer_commercial_from_hf_licence(
        model_id=model_id, licence_cache=licence_cache
    )
    if inferred is not None:
        cache.commercially_licensed[model_id] = inferred
        return inferred

    # Fall back to user prompt
    while True:
        msg = f"Is {model_id!r} commercially licensed?"
        if "/" in model_id:
            msg += f" (https://hf.co/{model_id})"
        msg += " [y/n] "
        with tqdm.external_write_mode():
            user_input = input(msg)
        if user_input.lower() in {"y", "yes"}:
            cache.commercially_licensed[model_id] = True
            return True
        if user_input.lower() in {"n", "no"}:
            cache.commercially_licensed[model_id] = False
            return False
        logger.error("Invalid input. Please try again.")


def _infer_commercial_from_hf_licence(
    model_id: str, licence_cache: dict[str, bool | None]
) -> bool | None:
    """Infer commercial licence status from HF model info.

    Best-effort function that checks the Hugging Face model page for a
    permissive licence tag. Returns ``True`` for permissive licences
    (MIT, Apache-2.0, BSD, etc.), ``None`` for unknown/non-permissive
    licences or on any HF/network/auth error. Never crashes.

    Caches lookups per model_id to avoid repeated API calls.

    Args:
        model_id:
            The Hugging Face model ID (e.g. ``BAAI/bge-m3``).
        licence_cache:
            Cache dict mapping model IDs to inferred licence status.

    Returns:
        ``True`` if licence is permissive, ``False`` if explicitly
        non-permissive (not possible with current logic), or ``None``
        if unknown or on error.
    """
    if model_id in licence_cache:
        return licence_cache[model_id]

    try:
        api = HfApi()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            model_info = api.model_info(repo_id=model_id)
    except (
        GatedRepoError,
        LocalTokenNotFoundError,
        RepositoryNotFoundError,
        HFValidationError,
        RequestException,
        OSError,
        httpx.HTTPError,
        httpx.TransportError,
    ):
        licence_cache[model_id] = None
        return None

    # Extract licence from tags (format: "license:apache-2.0")
    licence: str | None = None
    if model_info.tags:
        for tag in model_info.tags:
            if tag.startswith("license:"):
                licence = tag.removeprefix("license:").lower()
                break

    result = licence in PERMISSIVE_LICENSES if licence else None
    licence_cache[model_id] = result
    return result


def is_merge(record: dict, cache: Cache) -> bool:
    """Determines if a model or any ancestor is a merged model.

    Args:
        record:
            A record from the JSONL file.
        cache:
            The cache.

    Returns:
        Whether the model or any model in its ancestry is a merged model.
    """
    model_id = split_model_id(
        model_id=plain_model_id(_model_id_from_record(record=record))
    ).model_id
    if model_id in cache.merge:
        return cache.merge[model_id]
    if model_id.startswith("fresh"):
        cache.merge[model_id] = False
        return False

    local_tags = record.get("model_info", {}).get("tags", [])
    if any(
        tag in {"merge", "mergekit"} or tag.startswith("base_model:merge:")
        for tag in local_tags
    ):
        cache.merge[model_id] = True
        return True
    api = HfApi()
    pending = [model_id]
    visited: set[str] = set()
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        if cache.merge.get(current) is True:
            cache.merge[model_id] = True
            return True
        if current in cache.merge_parents:
            pending.extend(cache.merge_parents[current])
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=UserWarning)
                info = api.model_info(repo_id=current)
        except (RepositoryNotFoundError, HFValidationError):
            cache.merge_parents[current] = []
            continue
        tags = set(info.tags or [])
        card_data = info.card_data
        relation = (
            getattr(card_data, "base_model_relation", None) if card_data else None
        )
        if relation == "merge" or any(
            tag == "merge" or tag == "mergekit" or tag.startswith("base_model:merge:")
            for tag in tags
        ):
            cache.merge[current] = True
            cache.merge[model_id] = True
            return True
        parents = getattr(card_data, "base_model", None) if card_data else None
        if isinstance(parents, str):
            parents = [parents]
        cache.merge_parents[current] = list(parents or [])
        pending.extend(parent for parent in parents or [] if parent not in visited)
    cache.merge[model_id] = False
    return False


def is_open(record: dict, cache: Cache) -> bool:
    """Determine if a model is open (open-weight) or closed.

    Args:
        record:
            A record from the JSONL file.
        cache:
            The cache.

    Returns:
        Whether the model is open (open-weight). Closed models return False.
    """
    model_id = split_model_id(
        model_id=plain_model_id(_model_id_from_record(record=record))
    ).model_id

    # Use exact model-id cache only (no base-model broadening)
    if model_id in cache.open:
        return cache.open[model_id]

    # Not in cache: check HF
    try:
        api = HfApi()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=UserWarning)
            api.model_info(repo_id=model_id)
    except (RepositoryNotFoundError, HFValidationError):
        cache.open[model_id] = False
        return False

    # Models found on the HF Hub are open-weight
    cache.open[model_id] = True
    return True


def is_trained_from_scratch(
    record: dict, trained_from_scratch_patterns: list[re.Pattern], cache: Cache
) -> bool:
    """Determine if a model was trained from scratch or fine-tuned.

    Args:
        record:
            A record from the JSONL file.
        trained_from_scratch_patterns:
            A list of regex patterns for trained-from-scratch models.
        cache:
            The cache.

    Returns:
        True if the model was trained from scratch.
    """
    model_id = split_model_id(
        model_id=plain_model_id(_model_id_from_record(record=record))
    ).model_id

    if model_id in cache.trained_from_scratch:
        return cache.trained_from_scratch[model_id]

    # Check if model is open or closed
    model_openness = cache.open.get(model_id)

    # For closed models, auto-return "scratch" without prompting
    if model_openness is False:
        cache.trained_from_scratch[model_id] = True
        return True

    # If it matches any of the trained-from-scratch patterns, set it automatically
    if any(
        pattern.match(model_id) is not None for pattern in trained_from_scratch_patterns
    ):
        return True

    # A declared upstream model is evidence this model was fine-tuned.
    if "/" in model_id:
        try:
            model_info = HfApi().model_info(repo_id=model_id)
        except (
            GatedRepoError,
            LocalTokenNotFoundError,
            RepositoryNotFoundError,
            HFValidationError,
            RequestException,
            OSError,
            httpx.HTTPError,
        ):
            model_info = None
        card_data = getattr(model_info, "card_data", None)
        base_model = getattr(card_data, "base_model", None)
        bases = [base_model] if isinstance(base_model, str) else base_model
        if isinstance(bases, list) and any(
            isinstance(base, str) and base.strip() and base.strip() != model_id
            for base in bases
        ):
            cache.trained_from_scratch[model_id] = False
            return False

    # For open models, prompt user
    while True:
        msg = f"Was {model_id!r} trained from scratch? "
        if "/" in model_id:
            msg += f" (https://hf.co/{model_id})"
        msg += " [y/n] "
        with tqdm.external_write_mode():
            user_input = input(msg)
        if user_input.lower() in {"y", "yes"}:
            cache.trained_from_scratch[model_id] = True
            return True
        if user_input.lower() in {"n", "no"}:
            cache.trained_from_scratch[model_id] = False
            return False
        logger.error("Invalid input. Please try again.")


def fix_metadata(record: dict[str, t.Any]) -> dict[str, t.Any]:
    """Fixes metadata in a record.

    Args:
        record:
            A record from the JSONL file.

    Returns:
        The record with fixed metadata.
    """
    # Copy the record to avoid modifying the original
    record = deepcopy(record)

    task = get_task(record)
    if task == "question-answering":
        record["eval_library"]["additional_details"]["task"] = "reading-comprehension"
    if task == "european-values":
        record["eval_library"]["additional_details"]["validation_split"] = None
        record["eval_library"]["additional_details"]["few_shot"] = None

    return record


def record_is_valid(
    record: dict,
    min_version: str,
    banned_versions: list[str],
    banned_model_patterns: list[re.Pattern],
    api_model_patterns: list[re.Pattern],
) -> bool:
    """Determine if a record is valid.

    Args:
        record:
            The record to validate.
        min_version:
            The minimum EuroEval version to consider.
        banned_versions:
            The EuroEval versions to ban.
        banned_model_patterns:
            The model IDs to ban.
        api_model_patterns:
            Regex patterns identifying models accessed via API.

    Returns:
        True if the record is valid, False otherwise.
    """
    # Remove anchors from model ID, for logging purposes
    inner_anchor_match = re.search(pattern=r">(.+?)<", string=get_model_name(record))
    inner_model_id = (
        inner_anchor_match.group(1) if inner_anchor_match else get_model_name(record)
    )

    # Remove records with disallowed EuroEval versions
    version = get_version(record)
    if version is None or version in banned_versions or version < min_version:
        return False

    # Remove banned models
    if any(
        re.search(pattern=pattern, string=inner_model_id)
        for pattern in banned_model_patterns
    ):
        return False

    # Do not allow few-shot evaluation for API models
    few_shot = get_few_shot(record)
    if (
        any(
            re.fullmatch(pattern=pattern, string=inner_model_id)
            for pattern in api_model_patterns
        )
        and few_shot
    ):
        return False

    # Otherwise, the record is valid
    return True
