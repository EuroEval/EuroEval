"""Generative models from an inference API, using the LiteLLM framework."""

import asyncio
import collections.abc as c
import datetime
import logging
import os
import re
import typing as t
from copy import deepcopy
from functools import cached_property
from time import sleep

import litellm
import ollama
from litellm.exceptions import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    NotFoundError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
    UnsupportedParamsError,
)
from litellm.llms.vertex_ai.common_utils import VertexAIError
from litellm.router import Router
from litellm.types.router import RouterRateLimitError
from litellm.types.utils import ChoiceLogprobs, Logprobs
from litellm.utils import supports_reasoning, supports_response_schema
from pydantic import ValidationError, conlist, create_model
from tqdm.asyncio import tqdm as tqdm_async

from ..async_utils import add_semaphore_and_catch_exception, safe_run
from ..constants import (
    CLASSIFICATION_OUTPUT_KEY,
    JSON_STRIP_CHARACTERS,
    MAX_LITELLM_LOGPROBS,
    REASONING_MAX_TOKENS,
    TOOL_CALLING_KEYS,
)
from ..data_models import (
    BenchmarkConfig,
    DatasetConfig,
    GenerativeModelOutput,
    ModelConfig,
    Task,
)
from ..enums import (
    BatchingPreference,
    GenerativeType,
    InferenceBackend,
    ModelType,
    ParameterAdjustment,
    TaskGroup,
)
from ..exceptions import (
    InvalidBenchmark,
    InvalidModel,
    NeedsAdditionalArgument,
    NeedsEnvironmentVariable,
    NeedsExtraInstalled,
)
from ..generation_utils import raise_if_wrong_params
from ..logging_utils import get_pbar, log, log_once
from ..model_cache import create_model_cache_dir
from ..safetensors_utils import get_num_params_from_safetensors_metadata
from ..string_utils import (
    clean_label_token,
    extract_classification_label,
    find_label_logprob_start,
    split_model_id,
)
from ..tasks import LOGIC
from ..tokenisation_utils import (
    get_first_label_token_mapping,
    should_prompts_be_stripped,
)
from ..types import ExtractLabelsFunction
from .base import (
    BenchmarkModule,
    _extract_labels_from_generation_helper,
    _prepare_dataset_helper,
)
from .hf import HuggingFaceEncoderModel, load_hf_model_config, load_tokeniser

if t.TYPE_CHECKING:
    from datasets import DatasetDict
    from litellm.types.utils import ModelResponse
    from transformers.trainer import Trainer


OPENAI_PREFIX = (
    r"(?:openai/|(?:bedrock(?:_mantle)?/)?(?:(?:global|us|us-gov|in)\.)?openai\.)?"
)
XAI_PREFIX = r"(?:xai/|(?:bedrock(?:_mantle)?/)?(?:(?:global|us|us-gov|in)\.)?xai\.)?"


ANTHROPIC_PREFIX = (
    r"(?:anthropic/|(?:bedrock(?:_mantle)?/)?"
    r"(?:(?:global|us|eu|au|jp|ca)\.)?anthropic\.)?"
)


VOCAB_SIZE_MAPPING = {
    # OpenAI models
    OPENAI_PREFIX + r"gpt-5\..*": -1,
    OPENAI_PREFIX + r"gpt-5-.*": 100_256,
    OPENAI_PREFIX + r"gpt-4-(32k)?(-[0-9]{4})?": 100_256,
    OPENAI_PREFIX + r"gpt-4-[0-9]{4}-preview": 100_256,
    OPENAI_PREFIX + r"gpt-4-turbo(-[0-9]{4}-[0-9]{2}-[0-9]{2})?": 100_256,
    OPENAI_PREFIX + r"gpt-4-(vision|turbo)(-preview)?": 100_256,
    OPENAI_PREFIX + r"gpt-3\.5-turbo-instruct(-[0-9]{4})?": 100_256,
    OPENAI_PREFIX + r"gpt-4o(-mini)?(-[0-9]{4}-[0-9]{2}-[0-9]{2})?": 200_019,
    OPENAI_PREFIX + r"o[1-9](-mini|-preview)?(-[0-9]{4}-[0-9]{2}-[0-9]{2})?": -1,
    # Anthropic models
    ANTHROPIC_PREFIX + r"claude-[1-9](-[1-9])?-(opus|sonnet|haiku)-[0-9]{8}": -1,
    # Gemini models
    r"(gemini/)?gemini-[1-9](\.[0-9])?-(flash|pro).*": 256_128,
    # xAI models
    XAI_PREFIX + r"grok.*": -1,
    # DeepSeek models
    r"deepseek/deepseek-flash.*": 129_280,
    # Ordbogen models
    r"(ordbogen/)?odin-medium.*": -1,
    r"(ordbogen/)?odin-large.*": -1,
    # ALX models
    r"alx/munin-2\.0": 131_072,
    r"(alx/)?qwen3\.5-397b.*": 248_320,
}


MODEL_MAX_LENGTH_MAPPING = {
    # OpenAI models
    (
        r"(?:bedrock(?:_mantle)?/)?(?:(?:global|us|us-gov|in)\.)?openai\."
        r"gpt-6\.1-sol"
    ): 1_000_000,
    OPENAI_PREFIX + r"gpt-6-(astra|sol|luna)": 1_050_000,
    OPENAI_PREFIX + r"gpt-6\.3-astra": 1_050_000,
    OPENAI_PREFIX + r"gpt-6\.2-(sol|astra)": 1_050_000,
    OPENAI_PREFIX + r"gpt-6\.1-sol": 1_050_000,
    OPENAI_PREFIX + r"gpt-6\.1-terra": 1_050_000,
    OPENAI_PREFIX + r"gpt-oss-(?:120b|20b)(?:-1:0)?": 131_072,
    OPENAI_PREFIX + r"gpt-oss-safeguard-(?:120b|20b)": 131_072,
    OPENAI_PREFIX + r"gpt-(?:5\.6|6)-cyber": 1_050_000,
    OPENAI_PREFIX + r"gpt-daybreak-blue-(?:5\.6-sol|6-(?:sol|luna))": 1_050_000,
    OPENAI_PREFIX + r"gpt-5\.6(-(?:sol|terra|luna))?": 1_050_000,
    OPENAI_PREFIX + r"gpt-5\.4-(mini|nano).*": 400_000,
    OPENAI_PREFIX + r"gpt-5\.[45].*": 1_050_000,
    OPENAI_PREFIX + r"gpt-5\.2.*": 400_000,
    OPENAI_PREFIX + r"gpt-5-.*": 272_000,
    OPENAI_PREFIX + r"gpt-4(-[0-9]{4})?": 8_191,
    OPENAI_PREFIX + r"gpt-4-32k(-[0-9]{4})?": 32_767,
    OPENAI_PREFIX + r"gpt-4-[0-9]{4}-preview": 128_000,
    OPENAI_PREFIX + r"gpt-4-turbo(-[0-9]{4}-[0-9]{2}-[0-9]{2})?": 128_000,
    OPENAI_PREFIX + r"gpt-4-(vision|turbo)(-preview)?": 128_000,
    OPENAI_PREFIX + r"gpt-3\.5-turbo-instruct(-[0-9]{4})?": 4_095,
    OPENAI_PREFIX + r"gpt-4o(-mini)?(-[0-9]{4}-[0-9]{2}-[0-9]{2})?": 128_000,
    OPENAI_PREFIX + r"o1-(mini|preview)(-[0-9]{4}-[0-9]{2}-[0-9]{2})?": 128_000,
    OPENAI_PREFIX + r"o1(-[0-9]{4}-[0-9]{2}-[0-9]{2})?": 200_000,
    OPENAI_PREFIX + r"o[2-9](-mini|-preview)?(-[0-9]{4}-[0-9]{2}-[0-9]{2})?": 200_000,
    OPENAI_PREFIX + r"gpt-4\.1.*": 1_047_576,
    # Anthropic models
    ANTHROPIC_PREFIX + r"claude-(opus|sonnet)-5": 1_000_000,
    ANTHROPIC_PREFIX + r"claude-(fable|mythos)-5(?:-1)?": 1_000_000,
    (
        ANTHROPIC_PREFIX + r"claude-(?:(?:opus|sonnet|haiku)-5-5|(?:fable|mythos)-5-2)"
    ): 1_000_000,
    ANTHROPIC_PREFIX + r"claude-opus-5-6": 1_000_000,
    ANTHROPIC_PREFIX + r"claude-opus-4-8": 1_000_000,
    ANTHROPIC_PREFIX + r"claude-sonnet-4-6": 1_000_000,
    ANTHROPIC_PREFIX + r"claude-haiku-4-5": 200_000,
    ANTHROPIC_PREFIX + r"claude-[1-9](-[1-9])?-(opus|sonnet|haiku)-[0-9]{8}": 200_000,
    ANTHROPIC_PREFIX + r"claude-(opus|sonnet|haiku)-[1-9](-[1-9])?-[0-9]{8}": 200_000,
    # Gemini models
    r"(gemini/)?gemini-4-(carbon|neon|hydrogen|argon)": 1_048_576,
    r"(gemini/)?gemini-3\.1-(pro-preview(?:-customtools)?|flash-lite)": 1_048_576,
    r"(gemini/)?gemini-3\.(?:5-(?:flash|flash-lite)|[678]-flash)": 1_048_576,
    r"(gemini/)?gemini-1\.5-flash.*": 1_048_576,
    r"(gemini/)?gemini-1\.5-pro.*": 2_097_152,
    r"(gemini/)?gemini-(?:2(?:\.[05])?|3(?:\.0)?)-(flash|pro).*": 1_048_576,
    # Mistral models
    r"(?:mistral/)?mistral-large-4(?:-0)?": 1_000_000,
    r"(?:mistral/)?mistral-large": 1_000_000,
    r"(?:mistral/)?mistral-small-(?:2603|latest|4-0-26-03)": 262_144,
    r"mistral/zai-glm-(?:5(?:-[34])?|latest)": 1_000_000,
    r"mistral/zai-glm-5-3-flash": 1_000_000,
    r"mistral/deepseek-v4-1-flash-1017": 1_000_000,
    # xAI models
    (r"(?:bedrock(?:_mantle)?/)?(?:(?:global|us)\.)?xai\.grok-4\.7"): 524_288,
    XAI_PREFIX + r"grok-4\.3": 1_000_000,
    XAI_PREFIX + r"grok-4\.(5|6|7)": 500_000,
    # DeepSeek models
    r"deepseek/deepseek-v4-pro": 1_048_576,
    r"deepseek/deepseek-flash.*": 1_048_576,
    # Ordbogen models
    r"(ordbogen/)?odin-medium.*": 131_072,
    r"(ordbogen/)?odin-large.*": 202_752,
    # ALX models
    r"alx/munin-2\.0": 131_072,
    r"alx/glm-5\.3-flash": -1,
    r"(alx/)?qwen3\.5-397b.*": 262_144,
}


NUM_PARAMS_MAPPING = {
    r"(?:mistral/)?mistral-large(?:-4(?:-0)?)?": 1_050_000_000_000,
    r"(?:mistral/)?mistral-small-(?:2603|latest|4-0-26-03)": 119_000_000_000,
    r"mistral/zai-glm-5-3": 753_000_000_000,
    r"mistral/zai-glm-5-3-flash": 320_000_000_000,
    r"mistral/deepseek-v4-1-flash-1017": 763_000_000_000,
    r"deepseek/deepseek-v4-pro": 1_600_000_000_000,
    # OpenAI models
    OPENAI_PREFIX + r"gpt-5.*": -1,
    OPENAI_PREFIX + r"gpt-4.*": -1,
    OPENAI_PREFIX + r"o[1-9](-mini|-preview)?(-[0-9]{4}-[0-9]{2}-[0-9]{2})?": -1,
    # Anthropic models
    ANTHROPIC_PREFIX + r"claude-*": -1,
    # Gemini models
    r"(gemini/)?gemini-1.5-flash-8b": 8_000_000_000,
    r"(gemini/)?gemini-1.5-flash-[0-9]+": -1,
    r"(gemini/)?gemini-[23](.[05])?.*": -1,
    # xAI models
    XAI_PREFIX + r"grok.*": -1,
    # DeepSeek models
    r"deepseek/deepseek-flash.*": 552_000_000_000,
    # Ordbogen models
    r"(ordbogen/)?odin-medium.*": -1,
    r"(ordbogen/)?odin-large.*": -1,
    # ALX models
    r"alx/munin-2\.0": 120_000_000_000,
    r"alx/glm-5\.3-flash": 320_000_000_000,
    r"(alx/)?qwen3\.5-397b.*": 403_000_000_000,
}


# Release dates for API aliases which do not carry a dated version in their ID.
# Dated model IDs are handled generically by `get_api_model_release_date` below.
MODEL_RELEASE_DATE_MAPPING = {
    # OpenAI
    OPENAI_PREFIX + r"gpt-3\.5-turbo": "2023-03-01",
    OPENAI_PREFIX + r"gpt-3\.5-turbo-instruct": "2023-09-18",
    OPENAI_PREFIX + r"gpt-3\.5-turbo-0301": "2023-03-01",
    OPENAI_PREFIX + r"gpt-3\.5-turbo-0613": "2023-06-13",
    OPENAI_PREFIX + r"gpt-3\.5-turbo-1106": "2023-11-06",
    OPENAI_PREFIX + r"gpt-3\.5-turbo-0125": "2024-01-25",
    OPENAI_PREFIX + r"gpt-3\.5-turbo-instruct-0914": "2023-09-14",
    OPENAI_PREFIX + r"gpt-4": "2023-03-14",
    OPENAI_PREFIX + r"gpt-4(?:-32k)?-0314": "2023-03-14",
    OPENAI_PREFIX + r"gpt-4(?:-32k)?-0613": "2023-06-13",
    OPENAI_PREFIX + r"gpt-4-turbo": "2024-04-09",
    OPENAI_PREFIX + r"gpt-4o": "2024-05-13",
    OPENAI_PREFIX + r"gpt-4o-mini": "2024-07-18",
    OPENAI_PREFIX + r"o1-(?:mini|preview)": "2024-09-12",
    OPENAI_PREFIX + r"o1": "2024-12-17",
    OPENAI_PREFIX + r"o1-pro": "2025-04-14",
    OPENAI_PREFIX + r"o3-mini": "2025-01-31",
    OPENAI_PREFIX + r"gpt-4\.1": "2025-04-14",
    OPENAI_PREFIX + r"gpt-4\.1-mini": "2025-04-14",
    OPENAI_PREFIX + r"gpt-4\.1-nano": "2025-04-14",
    OPENAI_PREFIX + r"o3": "2025-04-16",
    OPENAI_PREFIX + r"o4-mini": "2025-04-16",
    OPENAI_PREFIX + r"gpt-5": "2025-08-07",
    OPENAI_PREFIX + r"gpt-5-(?:chat-latest|pro)": "2025-08-07",
    OPENAI_PREFIX + r"gpt-5-mini": "2025-08-07",
    OPENAI_PREFIX + r"gpt-5-nano": "2025-08-07",
    OPENAI_PREFIX + r"gpt-5\.1": "2025-11-13",
    OPENAI_PREFIX + r"gpt-5\.1-chat-latest": "2025-11-13",
    OPENAI_PREFIX + r"gpt-5\.2": "2025-12-11",
    OPENAI_PREFIX + r"gpt-5\.2-(?:chat-latest|pro)": "2025-12-11",
    OPENAI_PREFIX + r"gpt-5\.3-codex": "2026-02-05",
    OPENAI_PREFIX + r"gpt-5\.3-chat-latest": "2026-03-03",
    OPENAI_PREFIX + r"gpt-5\.4": "2026-03-05",
    OPENAI_PREFIX + r"gpt-5\.4-pro": "2026-03-05",
    OPENAI_PREFIX + r"gpt-5\.4-(?:mini|nano)": "2026-03-17",
    OPENAI_PREFIX + r"gpt-5\.5": "2026-04-23",
    OPENAI_PREFIX + r"gpt-5\.5-pro": "2026-04-23",
    OPENAI_PREFIX + r"gpt-5\.6(?:-(?:sol|terra|luna))?": "2026-07-09",
    OPENAI_PREFIX + r"gpt-6-astra": "2026-09-03",
    OPENAI_PREFIX + r"gpt-6\.3-astra": "2026-12-11",
    r"(?:openai/)?gpt-ada": "2026-12-21",
    OPENAI_PREFIX + r"gpt-6-(?:sol|luna)": "2026-09-22",
    OPENAI_PREFIX + r"gpt-6\.2-(?:sol|astra)": "2026-11-17",
    OPENAI_PREFIX + r"gpt-6\.1-sol": "2026-09-29",
    OPENAI_PREFIX + r"gpt-6\.1-terra": "2026-10-26",
    OPENAI_PREFIX + r"gpt-oss-(?:120b|20b)(?:-1:0)?": "2025-08-05",
    OPENAI_PREFIX + r"gpt-oss-safeguard-(?:120b|20b)": "2025-10-29",
    OPENAI_PREFIX + r"gpt-5\.6-cyber": "2026-08-12",
    OPENAI_PREFIX + r"gpt-daybreak-blue-5\.6-sol": "2026-08-12",
    OPENAI_PREFIX + r"gpt-6-cyber": "2026-12-01",
    OPENAI_PREFIX + r"gpt-daybreak-blue-6-(?:sol|luna)": "2026-12-01",
    # Anthropic
    ANTHROPIC_PREFIX + r"claude-3-opus": "2024-03-04",
    ANTHROPIC_PREFIX + r"claude-3-sonnet": "2024-03-04",
    ANTHROPIC_PREFIX + r"claude-3-haiku": "2024-03-13",
    ANTHROPIC_PREFIX + r"claude-3-5-sonnet": "2024-06-20",
    ANTHROPIC_PREFIX + r"claude-3-5-haiku": "2024-11-04",
    ANTHROPIC_PREFIX + r"claude-3-7-sonnet": "2025-02-24",
    ANTHROPIC_PREFIX + r"claude-(?:opus|sonnet)-4": "2025-05-22",
    ANTHROPIC_PREFIX + r"claude-opus-4-1": "2025-08-05",
    ANTHROPIC_PREFIX + r"claude-sonnet-4-5": "2025-09-29",
    ANTHROPIC_PREFIX + r"claude-haiku-4-5": "2025-10-15",
    ANTHROPIC_PREFIX + r"claude-opus-4-5": "2025-11-24",
    ANTHROPIC_PREFIX + r"claude-opus-4-6": "2026-02-05",
    ANTHROPIC_PREFIX + r"claude-sonnet-4-6": "2026-02-17",
    ANTHROPIC_PREFIX + r"claude-opus-4-7": "2026-04-16",
    ANTHROPIC_PREFIX + r"claude-mythos-preview": "2026-04-07",
    ANTHROPIC_PREFIX + r"claude-opus-4-8": "2026-05-28",
    ANTHROPIC_PREFIX + r"claude-(?:fable|mythos)-5": "2026-06-09",
    ANTHROPIC_PREFIX + r"claude-sonnet-5": "2026-06-30",
    ANTHROPIC_PREFIX + r"claude-opus-5": "2026-07-24",
    (ANTHROPIC_PREFIX + r"claude-opus-5-5"): "2026-09-22",
    ANTHROPIC_PREFIX + r"claude-opus-5-6": "2026-12-21",
    (ANTHROPIC_PREFIX + r"claude-sonnet-5-5"): "2026-09-28",
    (ANTHROPIC_PREFIX + r"claude-haiku-5-5"): "2026-10-07",
    (ANTHROPIC_PREFIX + r"claude-fable-5-2"): "2026-11-09",
    ANTHROPIC_PREFIX + r"claude-(?:fable|mythos)-5-1": "2026-09-01",
    ANTHROPIC_PREFIX + r"claude-mythos-5-2": "2026-11-09",
    # Google
    r"(gemini/)?gemini-4-argon": "2026-10-13",
    r"(gemini/)?gemini-4-carbon": "2026-11-10",
    r"(gemini/)?gemini-4-hydrogen": "2026-11-12",
    r"(gemini/)?gemini-4-neon": "2026-11-18",
    r"(gemini/)?gemini-1\.5-pro.*": "2024-02-15",
    r"(gemini/)?gemini-1\.5-flash.*": "2024-05-14",
    r"(gemini/)?gemini-2\.0-flash.*": "2024-12-11",
    r"(gemini/)?gemini-2\.5-pro.*": "2025-03-25",
    r"(gemini/)?gemini-2\.5-flash.*": "2025-04-17",
    r"(gemini/)?gemini-3-pro.*": "2025-11-18",
    r"(gemini/)?gemini-3-flash.*": "2025-12-17",
    r"(gemini/)?gemini-3\.1-pro.*": "2026-02-19",
    r"(gemini/)?gemini-3\.1-flash-lite.*": "2026-03-03",
    r"(gemini/)?gemini-3\.5-flash$": "2026-05-19",
    r"(gemini/)?gemini-3\.5-flash-lite$": "2026-07-21",
    r"(gemini/)?gemini-3\.6-flash$": "2026-07-21",
    r"(gemini/)?gemini-3\.7-flash$": "2026-08-13",
    r"(gemini/)?gemini-3\.8-flash$": "2026-09-02",
    # xAI
    XAI_PREFIX + r"grok-1": "2023-11-04",
    XAI_PREFIX + r"grok-1\.5": "2024-03-28",
    XAI_PREFIX + r"grok-2": "2024-08-13",
    XAI_PREFIX + r"grok-3(?:-beta)?": "2025-02-19",
    XAI_PREFIX + r"grok-3-mini.*": "2025-04-09",
    XAI_PREFIX + r"grok-4": "2025-07-09",
    XAI_PREFIX + r"grok-4\.3": "2026-06-15",
    XAI_PREFIX + r"grok-4-fast.*": "2025-09-19",
    XAI_PREFIX + r"grok-4\.1.*": "2025-11-17",
    XAI_PREFIX + r"grok-4\.20.*": "2026-03-10",
    XAI_PREFIX + r"grok-4\.5.*": "2026-07-08",
    XAI_PREFIX + r"grok-4\.6.*": "2026-08-12",
    XAI_PREFIX + r"grok-4\.7": "2026-09-17",
    r"(?:mistral/)?mistral-large(?:-4(?:-0)?)?": "2026-10-06",
    r"(?:mistral/)?mistral-small-(?:2603|latest|4-0-26-03)": "2026-03-16",
    r"mistral/zai-glm-5-3": "2026-09-28",
    r"mistral/zai-glm-5-3-flash": "2026-10-22",
    # DeepSeek
    r"deepseek/deepseek-v4-pro": "2026-04-24",
    r"deepseek/deepseek-flash.*": "2026-09-10",
    # Typesafe
    r"typesafe/jev-1\.13\.0": "2026-09-15",
}

REASONING_MODELS = [
    r"(?:openai/)?gpt-6-rosalind",
    r"(?:openai/)?gpt-ada",
    r"alx/(?:munin-2\.0|glm-5\.3-flash)",
    r"(?:mistral/)?mistral-large(?:-4(?:-0)?)?",
    r"(?:mistral/)?mistral-small-(?:2603|latest|4-0-26-03)",
    r"mistral/zai-glm-(?:5(?:-[34])?|latest)",
    r"mistral/zai-glm-5-3-flash",
    r"mistral/deepseek-v4-1-flash-1017",
    r"(gemini/)?gemini-4-(carbon|neon|hydrogen|argon)",
    r"deepseek/deepseek-v4-pro",
    OPENAI_PREFIX + r"gpt-6(?:\.[12])?-(?:astra|sol|luna|terra|cyber)",
    OPENAI_PREFIX + r"gpt-5\.(?:4|5|6)(?:-(?:sol|terra|luna|cyber))?",
    OPENAI_PREFIX + r"gpt-daybreak-blue-(?:5\.6-sol|6-(?:sol|luna))",
    XAI_PREFIX + r"grok-4\.(?:3|6|7)",
    OPENAI_PREFIX + r"gpt-5.4-.*",
    OPENAI_PREFIX + r"o[1-9](-mini|-preview)?(-[0-9]{4}-[0-9]{2}-[0-9]{2})?",
    r"(gemini/)?gemini.*thinking.*",
    r"(gemini/)?gemini-2.5.*",
    XAI_PREFIX + r"grok-3-mini.*",
    r"deepseek/deepseek-flash.*",
    r".*gpt-oss.*",
    (ANTHROPIC_PREFIX + r"claude-(?:(?:opus|sonnet|haiku)-5-5|(?:fable|mythos)-5-2)"),
    ANTHROPIC_PREFIX + r"claude-opus-5-6",
    r"(ordbogen/)?odin-.*",
]

BASE_DECODER_MODELS = [
    OPENAI_PREFIX + r"gpt-3.5-turbo-instruct.*",
    OPENAI_PREFIX + r"ada-[0-9]{3}",
    OPENAI_PREFIX + r"babbage-[0-9]{3}",
    OPENAI_PREFIX + r"curie-[0-9]{3}",
    OPENAI_PREFIX + r"davinci-[0-9]{3}",
    OPENAI_PREFIX + r"text-davinci-[0-9]{3}",
]

CUSTOM_INFERENCE_API_PREFIXES = [
    "deepseek/",
    "bedrock/",
    "bedrock_mantle/",
    "huggingface/",
    "hosted_vllm/",
    "vllm/",
    "ollama/",
    "ollama_chat/",
    "llamafile/",
    "litellm_proxy/",
    "lm_studio/",
]

UNOFFICIAL_INFERENCE_API_PREFIXES = ["ordbogen/", "alx/", "atlascloud/"]

ATLASCLOUD_API_PREFIX = "atlascloud/"
ATLASCLOUD_API_BASE = "https://api.atlascloud.ai/v1"
ATLASCLOUD_API_KEY_ENV_VAR = "ATLASCLOUD_API_KEY"


class LiteLLMModel(BenchmarkModule):
    """A generative model from LiteLLM."""

    fresh_model = False
    batching_preference = BatchingPreference.ALL_AT_ONCE
    high_priority = False
    allowed_params: dict[re.Pattern[str], list[str]] = {
        # OpenAI models
        re.compile(OPENAI_PREFIX + r"gpt-6\.2-(sol|astra)"): [
            "low",
            "medium",
            "high",
            "xhigh",
            "max",
        ],
        re.compile(OPENAI_PREFIX + r"gpt-5.*"): [
            "none",
            "minimal",
            "low",
            "medium",
            "high",
            "xhigh",
        ],
        re.compile(
            OPENAI_PREFIX + r"o[1-9](-mini|-preview)?(-[0-9]{4}-[0-9]{2}-[0-9]{2})?"
        ): ["low", "medium", "high"],
        # Anthropic models
        re.compile(ANTHROPIC_PREFIX + r"claude-3-7-sonnet.*"): [
            "no-thinking",
            "thinking",
        ],
        re.compile(ANTHROPIC_PREFIX + r"claude-(sonnet|opus)-4.*"): [
            "no-thinking",
            "thinking",
        ],
        # Gemini models
        re.compile(r"(gemini/)?gemini-2\.5-flash-lite.*"): ["no-thinking", "thinking"],
        re.compile(r"(gemini/)?gemini-(2\.5|3)-flash.*"): ["no-thinking", "thinking"],
        # xAI models
        re.compile(XAI_PREFIX + r"grok-3-mini(-fast)?(-beta)?"): [
            "low",
            "medium",
            "high",
        ],
        # DeepSeek models
        re.compile(r"deepseek/.*"): ["no-thinking", "thinking", "low", "high", "max"],
    }

    def __init__(
        self,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        benchmark_config: BenchmarkConfig,
        log_metadata: bool = True,
        **generation_kwargs,
    ) -> None:
        """Initialise the model.

        Args:
            model_config:
                The model configuration.
            dataset_config:
                The dataset configuration.
            benchmark_config:
                The benchmark configuration.
            log_metadata (optional):
                Whether to log the model metadata. Defaults to True.
            generation_kwargs:
                The generation kwargs to pass to the model. If None, default values will
                be used.
        """
        raise_if_wrong_params(
            model_config=model_config, allowed_params=self.allowed_params
        )

        set_up_benchmark_config_for_model(
            benchmark_config=benchmark_config, model_id=model_config.model_id
        )

        # Atlas Cloud settings are kept on the model rather than on the shared
        # benchmark config, so they neither leak into other models nor into the
        # Hugging Face dataset token, and they survive config swaps
        self._atlascloud_api_key: str | None = None
        self._atlascloud_api_base: str | None = None
        if model_config.model_id.startswith(ATLASCLOUD_API_PREFIX):
            self._atlascloud_api_key = get_atlascloud_api_key()
            self._atlascloud_api_base = ATLASCLOUD_API_BASE

        # Detect whether the model is an Ollama model, as we need to extract metadata
        # differently for these models
        self.is_ollama = model_config.model_id.startswith(
            "ollama/"
        ) or model_config.model_id.startswith("ollama_chat/")
        self._ollama_show: ollama.ShowResponse = (
            ollama.show("/".join(model_config.model_id.split("/")[1:]))
            if self.is_ollama
            else ollama.ShowResponse(model_info=None)
        )

        super().__init__(
            model_config=model_config,
            dataset_config=dataset_config,
            benchmark_config=benchmark_config,
            log_metadata=log_metadata,
        )

        self.generation_kwargs = generation_kwargs
        self._parameter_adjustments: set[ParameterAdjustment] = set()
        self._max_thinking_budget: int | None = None
        self._prompt_tokeniser = None
        if self.generative_type == GenerativeType.BASE:
            if benchmark_config.tokenizer is not None:
                self._prompt_tokeniser = load_tokeniser(
                    model=None,
                    model_id=benchmark_config.tokenizer,
                    trust_remote_code=benchmark_config.trust_remote_code,
                    model_config=self.model_config,
                )
            else:
                log_once(
                    "No tokenizer was selected for this base LiteLLM model; prompts "
                    "will be preserved. Prompt-boundary tokenization affects base-"
                    "model scores. "
                    "Stop and rerun with --tokenizer and a known tokenizer "
                    "configuration.",
                    level=logging.WARNING,
                )
        self.buffer["first_label_token_mapping"] = get_first_label_token_mapping(
            dataset_config=self.dataset_config,
            model_config=self.model_config,
            tokeniser=None,
            generative_type=self.generative_type,
            log_metadata=self.log_metadata,
        )
        self.buffer["max_concurrent_calls"] = 20

    def collect_canary_completions(self, prompts: c.Sequence[str]) -> list[str]:
        """Generate bounded canary continuations through the configured API client.

        Capability probing uses one request before the corpus batch. It deliberately
        builds a fresh set of generation arguments rather than reusing the ordinary
        dataset arguments, since response schemas and log probabilities would change
        the canary protocol.

        Base models receive raw completion prompts. Chat-only models receive a neutral
        continuation request; their evidence remains separately identified by backend
        and generative type.

        Args:
            prompts:
                Prompts to continue for the canary corpus.

        Returns:
            One raw bounded continuation per prompt.
        """
        generation_kwargs = {
            "max_completion_tokens": 6,
            "stop": [],
            "temperature": 0.0,
            "seed": 4242,
            "api_key": self.inference_api_key,
            "api_base": self.inference_api_base,
            "api_version": self.benchmark_config.api_version,
            "max_retries": 3,
        }
        # Model parameters such as reasoning effort remain part of the request, but
        # dataset-specific logprobs are explicitly excluded from this protocol.
        generation_kwargs = self._setup_model_params(
            generation_kwargs=generation_kwargs, include_logprobs=False
        )
        generation_kwargs = self._apply_parameter_adjustments(
            generation_kwargs=generation_kwargs
        )
        if not any(
            key in generation_kwargs for key in ("max_completion_tokens", "max_tokens")
        ):
            generation_kwargs["max_output_tokens"] = 6
        test_input: c.Sequence[litellm.AllMessageValues] | str
        if self.generative_type == GenerativeType.BASE:
            test_input = "Test message json"
        else:
            test_input = [
                litellm.ChatCompletionUserMessage(
                    role="user", content="Test message json"
                )
            ]
        generation_kwargs = self._probe_generation_kwargs(
            generation_kwargs=generation_kwargs,
            test_input=test_input,
            canary_token_limit=6,
            detect_reasoning_content=False,
        )
        return self._collect_canary_batch(
            prompts=prompts, generation_kwargs=generation_kwargs
        )

    def _apply_parameter_adjustments(self, generation_kwargs: dict) -> dict:
        """Apply the persisted model-level parameter adjustments to fresh kwargs.

        Each adjustment is applied conditionally, so it only affects parameters
        that are actually present in the kwargs of the current dataset. For
        instance, `NO_JSON_SCHEMA` only replaces an existing JSON schema response
        format, and `USE_MAX_TOKENS` preserves the current dataset's token limit.

        This method is idempotent and is called several times per dataset --
        before and after the internal probe request in `get_generation_kwargs()`,
        and again in `generate()` -- so any new adjustment branch added here must
        remain idempotent as well.

        Args:
            generation_kwargs:
                The freshly built generation kwargs for the current dataset.

        Returns:
            The generation kwargs with all persisted adjustments applied.
        """
        adjustments = self._parameter_adjustments
        if ParameterAdjustment.NO_STOP_SEQUENCES in adjustments:
            if "stop" in generation_kwargs:
                generation_kwargs["stop"] = None
        if ParameterAdjustment.NO_LOGPROBS in adjustments:
            generation_kwargs = self._disable_logprobs(
                generation_kwargs=generation_kwargs
            )
        # NO_TOP_LOGPROBS must be applied before LOGPROBS_MUST_BE_BOOLEAN so that,
        # when both are persisted, the Boolean normalisation is the last thing to
        # touch `logprobs` and the pair stays idempotent across repeated calls.
        if ParameterAdjustment.NO_TOP_LOGPROBS in adjustments:
            if "top_logprobs" in generation_kwargs:
                generation_kwargs["logprobs"] = generation_kwargs.pop("top_logprobs")
        if ParameterAdjustment.LOGPROBS_MUST_BE_BOOLEAN in adjustments:
            if "logprobs" in generation_kwargs:
                generation_kwargs["logprobs"] = True
        if ParameterAdjustment.USE_MAX_TOKENS in adjustments:
            if "max_completion_tokens" in generation_kwargs:
                generation_kwargs["max_tokens"] = generation_kwargs.pop(
                    "max_completion_tokens"
                )
        if ParameterAdjustment.NO_MAX_TOKENS in adjustments:
            generation_kwargs.pop("max_tokens", None)
        if ParameterAdjustment.NO_TEMPERATURE in adjustments:
            generation_kwargs.pop("temperature", None)
        if ParameterAdjustment.TEMPERATURE_MUST_BE_ONE in adjustments:
            if "temperature" in generation_kwargs:
                generation_kwargs["temperature"] = 1.0
        if ParameterAdjustment.NO_JSON_SCHEMA in adjustments:
            response_format = generation_kwargs.get("response_format")
            uses_json_object = (
                isinstance(response_format, dict)
                and response_format.get("type") == "json_object"
            )
            if response_format is not None and not uses_json_object:
                generation_kwargs["response_format"] = dict(type="json_object")
        if ParameterAdjustment.THINKING_DISABLED_REQUIRES_TYPE in adjustments:
            thinking = generation_kwargs.get("thinking")
            if isinstance(thinking, dict) and thinking.get("budget_tokens") == 0:
                generation_kwargs["thinking"] = dict(type="disabled")
        if ParameterAdjustment.NO_SEED in adjustments:
            generation_kwargs.pop("seed", None)
        if ParameterAdjustment.NO_RESPONSE_FORMAT in adjustments:
            generation_kwargs.pop("response_format", None)
        generation_kwargs = self._apply_max_thinking_budget(
            generation_kwargs=generation_kwargs
        )
        return generation_kwargs

    def _apply_max_thinking_budget(self, generation_kwargs: dict) -> dict:
        """Cap the thinking budget at the maximum the model has told us it supports.

        Args:
            generation_kwargs:
                The generation kwargs to pass to the model.

        Returns:
            The generation kwargs with the thinking budget capped, if applicable.
        """
        thinking = generation_kwargs.get("thinking")
        if (
            self._max_thinking_budget is None
            or not isinstance(thinking, dict)
            or thinking.get("type") != "enabled"
            or not isinstance(thinking.get("budget_tokens"), int)
            or thinking["budget_tokens"] < self._max_thinking_budget
        ):
            return generation_kwargs
        generation_kwargs["thinking"] = dict(
            type="enabled", budget_tokens=self._max_thinking_budget - 1
        )
        return generation_kwargs

    def _disable_logprobs(self, generation_kwargs: dict) -> dict:
        """Disable logprobs in the generation kwargs and in the label token mapping.

        Note that this does not remove `response_format`, since the model's
        inability to compute logprobs says nothing about its ability to produce
        structured output.

        Args:
            generation_kwargs:
                The generation kwargs to pass to the model.

        Returns:
            The generation kwargs without logprobs.
        """
        self.buffer["first_label_token_mapping"] = False
        generation_kwargs.pop("logprobs", None)
        generation_kwargs.pop("top_logprobs", None)
        return generation_kwargs

    def _collect_canary_batch(
        self, prompts: c.Sequence[str], generation_kwargs: dict[str, t.Any]
    ) -> list[str]:
        """Collect the canary batch after its request parameters have been probed.

        Args:
            prompts:
                The canary prompts.
            generation_kwargs:
                The already-probed generation arguments.

        Returns:
            One completion for each prompt.

        Raises:
            ValueError:
                If the API does not return exactly one completion per prompt.
        """
        if self.generative_type == GenerativeType.BASE:
            model_inputs: c.Sequence[c.Sequence[litellm.AllMessageValues] | str] = list(
                prompts
            )
        else:
            model_inputs = t.cast(
                c.Sequence[c.Sequence[litellm.AllMessageValues] | str],
                [
                    [
                        {
                            "role": "user",
                            "content": (
                                "Continue the text below with only its next two words. "
                                "Do not explain.\n\n" + prompt
                            ),
                        }
                    ]
                    for prompt in prompts
                ],
            )
        successes, failures = safe_run(
            self._generate_async(
                model_id=self.model_config.model_id,
                inputs=model_inputs,
                max_concurrent_calls=self.buffer["max_concurrent_calls"],
                **generation_kwargs,
            )
        )
        success_indices = sorted(index for index, _ in successes)
        if failures or success_indices != list(range(len(prompts))):
            raise ValueError("canary generation did not return one result per prompt")
        ordered = [response for _, response in sorted(successes)]
        return list(
            self._create_model_output(
                model_responses=ordered, model_id=self.model_config.model_id
            ).sequences
        )

    @staticmethod
    def _create_model_output(
        model_responses: c.Sequence["ModelResponse"],
        model_id: str,
        classification_label_tokens: c.Collection[str] | None = None,
    ) -> GenerativeModelOutput:
        """Create a GenerativeModelOutput object from a list of ModelResponse objects.

        Args:
            model_responses:
                The list of ModelResponse objects to create the GenerativeModelOutput
                object from.
            model_id:
                The ID of the model.
            classification_label_tokens (optional):
                First tokens of mapped classification labels. Defaults to None.

        Returns:
            A GenerativeModelOutput object.

        Raises:
            InvalidBenchmark:
                If the model response is invalid.
        """
        sequences = []
        scores: list[c.Sequence[c.Sequence[tuple[str, float]]] | None] = []
        for model_response in model_responses:
            if not model_response.choices:
                sequences.append("")
                scores.append(None)
                log(
                    f"The model {model_id!r} did not end up "
                    "generating any text. This is likely because the model ran "
                    "out of tokens while reasoning. Returning an empty string.",
                    level=logging.WARNING,
                )
                continue

            model_response_choices = model_response.choices[0]

            if isinstance(model_response_choices, litellm.Choices):
                generated_message: litellm.Message = model_response_choices.message
                generation_output = generated_message.content or ""
                generation_output = generation_output.strip()
            elif isinstance(model_response_choices, litellm.litellm.TextChoices):
                generation_output = model_response_choices.text or ""
            else:
                raise InvalidBenchmark(
                    "The model response choices must be of type Choices or "
                    f"TextChoices. Got {type(model_response_choices)}."
                )

            # In the case where we're dealing with a classification task, the model is
            # outputting a JSON dictionary, so we will extract the generated text from
            # within the dictionary
            # This is not relevant for tooling and may cause problems there
            generation_dct: dict[str, t.Any] | None = None
            if CLASSIFICATION_OUTPUT_KEY in generation_output and not all(
                [k in generation_output for k in TOOL_CALLING_KEYS]
            ):
                if (
                    classification_label := extract_classification_label(
                        generation_output
                    )
                ) is not None:
                    generation_dct = {CLASSIFICATION_OUTPUT_KEY: classification_label}
                    generation_output = classification_label

            # Structure the model output as a GenerativeModelOutput object
            sequences.append(generation_output)
            sample_scores: c.Sequence[c.Sequence[tuple[str, float]]] | None = None
            if (
                hasattr(model_response_choices, "logprobs")
                and model_response_choices.logprobs is not None
            ):
                logprobs_obj = model_response_choices.logprobs

                if not isinstance(logprobs_obj, (Logprobs, ChoiceLogprobs)):
                    error_msg = (
                        "The logprobs object is malformed, so we won't use logprobs "
                        "to determine the labels."
                    )
                    if not isinstance(logprobs_obj, list):
                        log_once(error_msg, level=logging.WARNING)
                        scores.append(None)
                        continue

                    # Some APIs have implemented the logprobs differently, being a list
                    # of ChoiceLogprobs dictionaries rather than having that list being
                    # under the 'content' key, so we deal with that here.
                    # TODO: Maybe remove this in future if all APIs standardise this
                    try:
                        choice_logprobs_list = [
                            ChoiceLogprobs.model_validate(item) for item in logprobs_obj
                        ]
                    except ValidationError:
                        log_once(error_msg, level=logging.WARNING)
                        scores.append(None)
                        continue
                    if not all(
                        len(item.content or []) == 1 for item in choice_logprobs_list
                    ):
                        log_once(error_msg, level=logging.WARNING)
                        scores.append(None)
                        continue
                    logprobs_obj = ChoiceLogprobs(
                        content=[
                            item.content[0]
                            for item in choice_logprobs_list
                            if item.content
                        ]
                    )

                logprobs_list: c.Sequence[c.Sequence[tuple[str, float]]]
                generated_tokens: list[str] | None = None
                if isinstance(logprobs_obj, ChoiceLogprobs):
                    generated_tokens = [
                        content.token for content in logprobs_obj.content or list()
                    ]
                    logprobs_list = [
                        [
                            (top_logprob.token, top_logprob.logprob)
                            for top_logprob in content.top_logprobs
                        ]
                        for content in logprobs_obj.content or list()
                    ]
                else:
                    generated_tokens = logprobs_obj.tokens
                    logprobs_list = [
                        [
                            (token, logprob)
                            for token, logprob in (top_logprobs_dct or dict()).items()
                        ]
                        for top_logprobs_dct in logprobs_obj.top_logprobs or list()
                    ]

                # If the model outputted a JSON dictionary, we need to find the
                # token index of the value within the dictionary, rather than the
                # first token of the entire output
                if generation_dct:
                    logprobs_list = LiteLLMModel._trim_classification_logprobs(
                        logprobs_list=logprobs_list,
                        value=str(generation_dct[CLASSIFICATION_OUTPUT_KEY]),
                        classification_label_tokens=classification_label_tokens,
                        generated_tokens=generated_tokens,
                    )

                sample_scores = logprobs_list
            scores.append(sample_scores)

        if not sequences:
            log(
                f"No sequences were generated by the model {model_id!r}. This may be "
                "due to the model running out of tokens or an issue with the input "
                "data. Returning an empty GenerativeModelOutput.",
                level=logging.WARNING,
            )
            return GenerativeModelOutput(sequences=[], scores=None)

        if scores and len(sequences) != len(scores):
            raise InvalidBenchmark(
                "Sequences and scores must have the same length. "
                f"Got {len(sequences)} sequences and {len(scores)} scores."
            )

        # Only return scores if at least one sample has logprobs
        has_logprobs = any(s is not None for s in scores)
        # Convert None placeholders to empty lists for type compatibility
        scores_out: c.Sequence[c.Sequence[c.Sequence[tuple[str, float]]]] | None
        if has_logprobs:
            scores_out = [s if s is not None else [] for s in scores]
        else:
            scores_out = None
        return GenerativeModelOutput(sequences=sequences, scores=scores_out)

    @staticmethod
    def _trim_classification_logprobs(
        logprobs_list: c.Sequence[c.Sequence[tuple[str, float]]],
        value: str,
        classification_label_tokens: c.Collection[str] | None,
        generated_tokens: c.Sequence[str] | None = None,
    ) -> c.Sequence[c.Sequence[tuple[str, float]]]:
        """Remove JSON syntax tokens from classification logprobs.

        Args:
            logprobs_list:
                Candidate token log probabilities for the generated response.
            value:
                The extracted classification label value.
            classification_label_tokens:
                Tokens corresponding to the valid classification labels, if available.
            generated_tokens (optional):
                Generated tokens used to locate the label. Defaults to None.

        Returns:
            Logprob entries beginning with the label value.
        """
        value_start = find_label_logprob_start(
            logprobs_list=logprobs_list, value=value, generated_tokens=generated_tokens
        )
        if value_start is not None:
            return logprobs_list[value_start:]
        label_tokens = {
            clean_label_token(value),
            *(
                clean_label_token(label_token)
                for label_token in classification_label_tokens or ()
            ),
        }
        matching_indices = [
            index
            for index, token_logprobs in enumerate(logprobs_list)
            if any(
                clean_label_token(token) in label_tokens for token, _ in token_logprobs
            )
        ]
        if matching_indices:
            return logprobs_list[min(matching_indices) :]
        return [
            token_logprobs
            for token_logprobs in logprobs_list
            if (
                token_logprobs
                and token_logprobs[0]
                and (token := token_logprobs[0][0].strip(JSON_STRIP_CHARACTERS))
                and not CLASSIFICATION_OUTPUT_KEY.startswith(token)
            )
        ]

    async def _generate_async(
        self,
        model_id: str,
        inputs: c.Sequence[c.Sequence[litellm.AllMessageValues] | str],
        max_concurrent_calls: int,
        **generation_kwargs,
    ) -> tuple[
        c.Sequence[tuple[int, "ModelResponse"]], c.Sequence[tuple[int, Exception]]
    ]:
        """Generate outputs from the model asynchronously.

        Args:
            model_id:
                The ID of the model to use for generation.
            inputs:
                The inputs to pass to the model.
            max_concurrent_calls:
                The maximum number of concurrent calls to make to the model.
            **generation_kwargs:
                Additional generation arguments to pass to the model.

        Returns:
            A tuple (successes, failures), each being a list of tuples (idx, content),
            where the `idx` corresponds to the index of `conversations`, and `content`
            is either the model response or an Exception.

        Raises:
            InvalidBenchmark:
                If the model input is invalid.
        """
        cleaned_model_id = clean_model_id(
            model_id=model_id, benchmark_config=self.benchmark_config
        )

        # Create a LiteLLM router, which will ensure that we only use a single client
        # for all the requests, preventing "too many open files" errors
        router = Router(
            model_list=[
                litellm.DeploymentTypedDict(
                    model_name=cleaned_model_id,
                    litellm_params=litellm.LiteLLMParamsTypedDict(
                        model=cleaned_model_id
                    ),
                )
            ]
        )

        # Get the LLM generations asynchronously
        semaphore = asyncio.Semaphore(max_concurrent_calls)
        if self.generative_type == GenerativeType.BASE:
            if not all(isinstance(input_, str) for input_ in inputs):
                raise InvalidBenchmark(
                    "For base generative models, all inputs must be strings."
                )
            requests = [
                add_semaphore_and_catch_exception(
                    router.atext_completion(
                        model=cleaned_model_id, prompt=input_, **generation_kwargs
                    ),
                    semaphore=semaphore,
                )
                for input_ in inputs
                if isinstance(input_, str)
            ]
        else:
            if not all(isinstance(input_, list) for input_ in inputs):
                raise InvalidBenchmark(
                    "For instruction-tuned and reasoning generative models, all "
                    "inputs must be lists of messages."
                )
            requests = [
                add_semaphore_and_catch_exception(
                    router.acompletion(
                        model=cleaned_model_id, messages=input_, **generation_kwargs
                    ),
                    semaphore=semaphore,
                )
                for input_ in inputs
                if isinstance(input_, list)
            ]
        responses = await tqdm_async.gather(
            *requests, colour="yellow", ascii="—▰", leave=False
        )

        # If the outputs are empty, convert them to exceptions
        if all(
            not isinstance(response, Exception)
            and bool(response.choices)
            and isinstance(response.choices[0], litellm.Choices)
            and response.choices[0].message.content == "{}"
            for response in responses
        ):
            responses = [ValueError("The model returned empty outputs.")] * len(
                responses
            )

        # Separate the successful responses from the failed ones
        successes = [
            (idx, response)
            for idx, response in enumerate(responses)
            if not isinstance(response, Exception)
        ]
        failures = [
            (idx, response)
            for idx, response in enumerate(responses)
            if isinstance(response, Exception)
        ]

        # Close connections
        semaphore.release()
        router.reset()
        try:
            loop = asyncio.get_event_loop()
            if not loop.is_closed():
                loop.close()
        except RuntimeError:
            pass  # Already closed

        return successes, failures

    def _probe_generation_kwargs(
        self,
        generation_kwargs: dict[str, t.Any],
        test_input: c.Sequence[litellm.AllMessageValues] | str,
        *,
        canary_token_limit: int | None = None,
        detect_reasoning_content: bool = True,
    ) -> dict[str, t.Any]:
        """Probe one request and learn parameters accepted by the API.

        Args:
            generation_kwargs:
                The generation kwargs to probe and adjust.
            test_input:
                One input used for capability probing.
            canary_token_limit (optional):
                The visible canary output bound, if this is a canary probe.
                Defaults to None.
            detect_reasoning_content (optional):
                Whether a successful response may promote a model to reasoning mode.
                Defaults to True.

        Returns:
            Generation kwargs that succeeded for the probe request.

        Raises:
            InvalidModel:
                If the model fails to respond after multiple attempts.
        """
        standard_limit_rejected = (
            canary_token_limit is not None
            and ParameterAdjustment.USE_MAX_TOKENS in self._parameter_adjustments
            and ParameterAdjustment.NO_MAX_TOKENS in self._parameter_adjustments
        )
        for _ in range(num_attempts := 10):
            successes, failures = safe_run(
                self._generate_async(
                    model_id=self.model_config.model_id,
                    inputs=[test_input],
                    max_concurrent_calls=1,
                    **generation_kwargs,
                )
            )

            if successes and detect_reasoning_content:
                _, successful_content = successes[0]
                if self.generative_type != GenerativeType.REASONING:
                    successful_choices = successful_content.choices
                    if successful_choices and isinstance(
                        successful_choices[0], litellm.Choices
                    ):
                        successful_message = successful_choices[0].message
                    else:
                        successful_message = None
                    if (
                        successful_message is not None
                        and hasattr(successful_message, "reasoning_content")
                        and successful_message.reasoning_content is not None
                    ):
                        self.buffer["uses_reasoning_content"] = True
                        generation_kwargs["max_completion_tokens"] = (
                            REASONING_MAX_TOKENS
                        )
                        generation_kwargs.pop("response_format", None)
                        if self.is_ollama:
                            generation_kwargs["think"] = True
                        log_once(
                            "Detected reasoning content in model output for the model "
                            f"{self.model_config.model_id!r}, so changing the "
                            "generative type to reasoning.",
                            level=logging.DEBUG,
                        )

            if not failures:
                return self._apply_parameter_adjustments(
                    generation_kwargs=generation_kwargs
                )

            time_to_wait = 0
            for _, error in failures:
                had_standard_limit = any(
                    key in generation_kwargs
                    for key in ("max_completion_tokens", "max_tokens")
                )
                error_msg = str(error).lower()
                generation_kwargs, wait_time = self._handle_exception(
                    error=error, **generation_kwargs
                )
                standard_limit_rejected |= had_standard_limit and (
                    "max_completion_tokens" in error_msg or "max_tokens" in error_msg
                )
                time_to_wait = max(time_to_wait, wait_time)

            if (
                canary_token_limit is not None
                and standard_limit_rejected
                and "max_completion_tokens" not in generation_kwargs
                and "max_tokens" not in generation_kwargs
            ):
                generation_kwargs["max_output_tokens"] = canary_token_limit

            if time_to_wait > 0:
                log(
                    f"Waiting {time_to_wait} second(s) before retrying...",
                    level=logging.DEBUG,
                )
                sleep(time_to_wait)
        raise InvalidModel(
            "Failed to get a successful response from the model "
            f"{self.model_config.model_id!r} after {num_attempts} attempts."
        )

    def _handle_exception(
        self, error: Exception, **generation_kwargs
    ) -> tuple[dict, int]:
        """Handle an exception from the model.

        Args:
            error:
                The exception to handle.
            generation_kwargs:
                The generation kwargs to pass to the model.

        Returns:
            A pair (generation_kwargs, retry_delay_seconds), where `generation_kwargs`
            is the updated generation kwargs to pass to the model, and
            `retry_delay_seconds` is the number of seconds to wait before retrying.

        Raises:
            InvalidBenchmark:
                If the model's reasoning budget is not specified correctly.
        """
        error_msg = str(error).lower()
        model_id = self.model_config.model_id

        # Try parameter-specific handlers first. These may return a model-level
        # adjustment, which we remember so that it can be re-applied to the kwargs
        # of future datasets. Service and fatal errors never enter this set.
        param_result = self._handle_parameter_error(
            error=error,
            error_msg=error_msg,
            model_id=model_id,
            generation_kwargs=generation_kwargs,
        )
        if param_result is not None:
            generation_kwargs, wait_time, adjustment = param_result
            if adjustment is not None:
                self._parameter_adjustments.add(adjustment)
            return generation_kwargs, wait_time

        # Try service/retry handlers
        result = self._handle_service_error(
            error=error,
            error_msg=error_msg,
            model_id=model_id,
            generation_kwargs=generation_kwargs,
        )
        if result is not None:
            return result

        # Try error-raising handlers
        self._handle_fatal_error(error=error, error_msg=error_msg, model_id=model_id)

        # Default: raise InvalidBenchmark
        raise InvalidBenchmark(
            f"Failed to generate text. The error message was: {error}"
        ) from error

    def _handle_fatal_error(
        self, error: Exception, error_msg: str, model_id: str
    ) -> None:
        """Handle fatal errors that should raise exceptions.

        Args:
            error:
                The exception to handle.
            error_msg:
                The error message string.
            model_id:
                The model identifier.

        Raises:
            InvalidModel:
                If the model was not found.
            NeedsAdditionalArgument:
                If an API key is required but not provided.
        """
        if isinstance(error, NotFoundError):
            raise InvalidModel(
                f"The model {model_id!r} was not found. Please check the model ID "
                "and try again."
            ) from error

        if isinstance(error, AuthenticationError):
            raise NeedsAdditionalArgument(
                cli_argument="--api-key",
                script_argument="api_key=<your-api-key>",
                run_with_cli=self.benchmark_config.run_with_cli,
            ) from error

    def _handle_parameter_error(
        self, error: Exception, error_msg: str, model_id: str, generation_kwargs: dict
    ) -> tuple[dict, int, ParameterAdjustment | None] | None:
        """Handle parameter-related errors.

        Args:
            error:
                The exception to handle.
            error_msg:
                The error message string.
            model_id:
                The model identifier.
            generation_kwargs:
                The generation kwargs to pass to the model.

        Returns:
            A tuple of (updated_kwargs, wait_time, adjustment) if the error was
            handled, or None if the error was not handled. The `adjustment` is the
            model-level adjustment to persist across datasets, or None if the fix
            only applies to the current request (e.g. a temporary quota message).

        Raises:
            InvalidBenchmark:
                If there are too many open files.
            InvalidModel:
                If the model does not support a given parameter.
        """
        stop_pattern = re.compile(r"does not support parameters: \[.*'stop'.*\]")
        logprobs_pattern = re.compile(
            r"does not support parameters: \[.*'logprobs'.*\]"
        )
        top_logprobs_pattern = re.compile(
            r"does not support parameters: \[.*'top_logprobs'.*\]"
        )
        max_completion_tokens_pattern = re.compile(
            r"does not support parameters: \[.*'max_completion_tokens'.*\]"
        )
        max_tokens_pattern = re.compile(
            r"does not support parameters: \[.*'max_tokens'.*\]"
        )
        temperature_pattern = re.compile(
            r"does not support parameters: \[.*'temperature'.*\]"
        )
        seed_pattern = re.compile(r"does not support parameters: \[.*'seed'.*\]")
        thinking_budget_pattern = re.compile(
            r"the thinking budget [0-9]+ is invalid. please choose a value between "
            r"[0-9]+ and ([0-9]+)\."
        )

        # Stop sequences
        stop_messages = [
            "stop_sequences",
            "'stop' is not supported with this model",
            "'$.stop' is invalid",
        ]
        if (
            any(msg.lower() in error_msg for msg in stop_messages)
            or stop_pattern.search(string=error_msg) is not None
        ):
            log_once(
                f"The model {model_id!r} does not support "
                "stop sequences, so disabling them.",
                level=logging.DEBUG,
            )
            generation_kwargs["stop"] = None
            return generation_kwargs, 0, ParameterAdjustment.NO_STOP_SEQUENCES

        # Logprobs
        logprobs_messages = [
            "you are not allowed to request logprobs",
            "logprobs is not supported",
            "logprobs is not enabled",
        ]
        # This is a temporary quota message, so we disable logprobs for the current
        # request only, without persisting the adjustment for later datasets
        logprobs_quota_message = (
            "you've reached the maximum number of requests with logprobs"
        )
        if (
            any(msg.lower() in error_msg for msg in logprobs_messages)
            or logprobs_quota_message in error_msg
            or logprobs_pattern.search(string=error_msg) is not None
            or (isinstance(error, VertexAIError) and "logprobs" in error_msg)
        ):
            log_once(
                f"The model {model_id!r} does not support logprobs, so disabling it.",
                level=logging.DEBUG,
            )
            generation_kwargs = self._disable_logprobs(
                generation_kwargs=generation_kwargs
            )
            # The response format is only dropped for the current request, since the
            # persisted capability must not strip structured output from other
            # datasets
            generation_kwargs.pop("response_format", None)
            adjustment = (
                None
                if logprobs_quota_message in error_msg
                else ParameterAdjustment.NO_LOGPROBS
            )
            return generation_kwargs, 0, adjustment

        # Logprobs must be boolean
        if (
            "invalid value at 'generation_config.response_logprobs' (type_bool)"
            in error_msg
        ):
            log_once(
                f"The model {model_id!r} requires the `logprobs` argument to be a "
                "Boolean, so setting it to True.",
                level=logging.DEBUG,
            )
            generation_kwargs["logprobs"] = True
            return generation_kwargs, 0, ParameterAdjustment.LOGPROBS_MUST_BE_BOOLEAN

        # Top logprobs
        if (
            "got an unexpected keyword argument 'top_logprobs'" in error_msg
            or top_logprobs_pattern.search(string=error_msg) is not None
        ):
            log_once(
                f"The model {model_id!r} does not support the `top_logprobs` argument, "
                "so moving the value to `logprobs`.",
                level=logging.DEBUG,
            )
            generation_kwargs["logprobs"] = generation_kwargs.pop("top_logprobs", None)
            return generation_kwargs, 0, ParameterAdjustment.NO_TOP_LOGPROBS

        # Max completion tokens
        if max_completion_tokens_pattern.search(string=error_msg):
            log_once(
                f"The model {model_id!r} does not support max_completion_tokens, so "
                "disabling it.",
                level=logging.DEBUG,
            )
            generation_kwargs["max_tokens"] = generation_kwargs.pop(
                "max_completion_tokens", None
            )
            return generation_kwargs, 0, ParameterAdjustment.USE_MAX_TOKENS

        # Max tokens
        if max_tokens_pattern.search(string=error_msg):
            log_once(
                f"The model {model_id!r} does not support max_tokens, so disabling it.",
                level=logging.DEBUG,
            )
            generation_kwargs.pop("max_tokens", None)
            return generation_kwargs, 0, ParameterAdjustment.NO_MAX_TOKENS

        # Temperature not supported
        temperature_messages = [
            "'temperature' is not supported with this model.",
            "temperature is not supported with this model",
            "`temperature` is deprecated for this model.",
        ]
        if (
            any(msg.lower() in error_msg for msg in temperature_messages)
            or temperature_pattern.search(string=error_msg) is not None
        ):
            log_once(
                f"The model {model_id!r} does not support "
                "temperature, so disabling it.",
                level=logging.DEBUG,
            )
            generation_kwargs.pop("temperature", None)
            return generation_kwargs, 0, ParameterAdjustment.NO_TEMPERATURE

        # Temperature must be 1
        temperature_must_be_one_messages = [
            "`temperature` may only be set to 1",
            "'temperature' does not support 0.0 with this model. Only the default "
            "(1) value is supported",
            "'temperature' does not support 0 with this model. Only the default "
            "(1) value is supported",
            "Only temperature=1 is supported",
        ]
        if any(msg.lower() in error_msg for msg in temperature_must_be_one_messages):
            log_once(
                f"The model {model_id!r} requires "
                "temperature to be set to 1, so setting it.",
                level=logging.DEBUG,
            )
            generation_kwargs["temperature"] = 1.0
            return generation_kwargs, 0, ParameterAdjustment.TEMPERATURE_MUST_BE_ONE

        # Max items (token classification)
        if (
            "'maxitems' is not permitted." in error_msg
            and self.dataset_config.task.task_group == TaskGroup.TOKEN_CLASSIFICATION
        ):
            log_once(
                f"The model {model_id!r} does not support "
                "maxItems in the JSON schema, so disabling it.",
                level=logging.DEBUG,
            )
            tag_names = list(self.dataset_config.prompt_label_mapping.values())
            keys_and_their_types = {
                tag_name: (c.Sequence[str], ...) for tag_name in tag_names
            }
            pydantic_class = create_model("AnswerFormat", **keys_and_their_types)
            generation_kwargs["response_format"] = pydantic_class
            return generation_kwargs, 0, None

        # No JSON schema
        no_json_schema_messages = [
            "'json_schema' is not supported",
            # DeepSeek API rejects `json_schema` but supports `json_object`
            "This response_format type is unavailable now",
        ]
        # This complains about the specific schema rather than the model's general
        # capability to use JSON schemas, so we only apply the fallback for the
        # current request without persisting the adjustment
        malformed_schema_message = "Property keys should match pattern"
        if (
            any(msg.lower() in error_msg for msg in no_json_schema_messages)
            or malformed_schema_message.lower() in error_msg
        ):
            log_once(
                f"The model {self.model_config.model_id!r} does not support "
                "JSON schemas, so using the vanilla JSON format.",
                level=logging.DEBUG,
            )
            generation_kwargs["response_format"] = dict(type="json_object")
            adjustment = (
                None
                if malformed_schema_message.lower() in error_msg
                else ParameterAdjustment.NO_JSON_SCHEMA
            )
            return generation_kwargs, 0, adjustment

        # Thinking budget
        if thinking_match := thinking_budget_pattern.search(string=error_msg):
            thinking_budget = int(thinking_match.group(1))
            if thinking_budget >= REASONING_MAX_TOKENS:
                raise InvalidBenchmark(
                    f"The model {model_id!r} has an upper thinking budget of "
                    f"{thinking_budget:,} tokens, which is within the limit of "
                    f"{REASONING_MAX_TOKENS:,} tokens. This should not happen. The "
                    f"error message was: {error_msg}."
                ) from error
            log_once(
                f"The model {model_id!r} can at most use {thinking_budget:,} tokens "
                "for reasoning, which is less than the default of "
                f"{REASONING_MAX_TOKENS:,} tokens. Setting the thinking budget to "
                f"{thinking_budget:,} tokens.",
                level=logging.DEBUG,
            )
            self._max_thinking_budget = thinking_budget
            generation_kwargs = self._apply_max_thinking_budget(
                generation_kwargs=generation_kwargs
            )
            return generation_kwargs, 0, None

        # Thinking disabled required
        thinking_disabled_messages = [
            "thinking.type: field required",
            "thinking.adaptive.budget_tokens: extra inputs are not permitted",
        ]
        thinking = generation_kwargs.get("thinking")
        if (
            any(message in error_msg for message in thinking_disabled_messages)
            and isinstance(thinking, dict)
            and thinking.get("budget_tokens") == 0
        ):
            log_once(
                f"The model {model_id!r} requires the `thinking.type` field to be "
                f"set to `disabled` rather than just setting `budget_tokens` to 0. "
                "Setting `thinking.type` to `disabled`.",
                level=logging.DEBUG,
            )
            generation_kwargs["thinking"] = dict(type="disabled")
            return (
                generation_kwargs,
                0,
                ParameterAdjustment.THINKING_DISABLED_REQUIRES_TYPE,
            )

        # Seed
        if seed_pattern.search(string=error_msg):
            log_once(
                f"The model {model_id!r} does not support the `seed` parameter, so "
                "disabling it.",
                level=logging.DEBUG,
            )
            generation_kwargs.pop("seed", None)
            return generation_kwargs, 0, ParameterAdjustment.NO_SEED

        # Response format
        response_format_messages = [
            "got an unexpected keyword argument 'response_format'"
        ]
        # These messages complain about the specific request rather than the
        # model's general capability to use `response_format`, so we only drop it
        # for the current request without persisting the adjustment
        request_local_response_format_messages = [
            "'maxitems' is not supported",
            "must contain the word 'json'",
            "the model returned empty outputs",
        ]
        if any(msg.lower() in error_msg for msg in response_format_messages) or any(
            msg.lower() in error_msg for msg in request_local_response_format_messages
        ):
            log_once(
                f"The model {model_id!r} does not support the `response_format` "
                "parameter, so disabling it.",
                level=logging.DEBUG,
            )
            generation_kwargs.pop("response_format", None)
            adjustment = (
                None
                if any(
                    msg.lower() in error_msg
                    for msg in request_local_response_format_messages
                )
                else ParameterAdjustment.NO_RESPONSE_FORMAT
            )
            return generation_kwargs, 0, adjustment

        # Too many open files
        if "too many open files" in error_msg:
            raise InvalidBenchmark(
                "There are too many file descriptors running. See the current "
                "value by running `ulimit -n`. Try increasing it by running "
                "`ulimit -n <new-value>` and try again."
            ) from error

        # Unsupported params
        if isinstance(error, UnsupportedParamsError):
            unsupported_param_match = re.search(
                pattern=r"(?<=does not support parameters: \[')([^ ']+)(?='\])",
                string=error.message,
            )
            if unsupported_param_match is None:
                raise InvalidModel(error.message) from error
            unsupported_param = unsupported_param_match.group(0)
            raise InvalidModel(
                f"The model {model_id!r} does not support the parameter "
                f"{unsupported_param!r}. Try again without this parameter. "
                "Skipping this model."
            ) from error

        # API connection errors
        if isinstance(error, (APIConnectionError, OSError)):
            raise InvalidBenchmark(
                f"Encountered {type(error)} during generation: {error}."
            ) from error

        return None

    def _handle_service_error(
        self, error: Exception, error_msg: str, model_id: str, generation_kwargs: dict
    ) -> tuple[dict, int] | None:
        """Handle service-related errors.

        Args:
            error:
                The exception to handle.
            error_msg:
                The error message string.
            model_id:
                The model identifier.
            generation_kwargs:
                The generation kwargs to pass to the model.

        Returns:
            A tuple of (updated_kwargs, wait_time) if the error was handled, or None
            if the error was not handled.
        """
        # Service temporarily unavailable
        if isinstance(
            error, (Timeout, ServiceUnavailableError, InternalServerError, SystemError)
        ):
            log(
                "Service temporarily unavailable during generation. The error "
                f"message was: {error}. Retrying in 10 seconds...",
                level=logging.INFO,
            )
            return generation_kwargs, 10

        # Rate limit with retry info
        if isinstance(error, (RateLimitError, RouterRateLimitError, BadRequestError)):
            retry_match = re.search(
                pattern=(
                    r"\b(try( again)?|retry) in ([0-9]+(\.[0-9]+)?) ?(s|seconds?)\b"
                ),
                string=error_msg,
                flags=re.IGNORECASE,
            )
            if retry_match is not None:
                retry_seconds = float(retry_match.group(3))
                log_once(
                    f"You have encountered your rate limit for model {model_id!r}.",
                    level=logging.DEBUG,
                )
                return generation_kwargs, int(retry_seconds)

        # Rate limit without retry info
        if isinstance(error, (RateLimitError, RouterRateLimitError)):
            log_once(
                f"You have encountered your rate limit for model {model_id!r}.",
                level=logging.DEBUG,
            )
            return generation_kwargs, 10

        # API base needs /v1 suffix. NotFoundError is intentionally excluded here: it
        # must be raised by _handle_fatal_error (which runs after this handler), to
        # match the original precedence where NotFoundError always raised before /v1.
        if (
            isinstance(error, BadRequestError)
            and self.inference_api_base is not None
            and not self.inference_api_base.endswith("/v1")
        ):
            log_once(
                f"The API base {self.inference_api_base!r} is not valid. We "
                "will try appending '/v1' to it and try again.",
                level=logging.DEBUG,
            )
            if self._atlascloud_api_base is not None:
                self._atlascloud_api_base += "/v1"
            else:
                self.benchmark_config.api_base += "/v1"  # type: ignore[operator]
            generation_kwargs["api_base"] = self.inference_api_base
            return generation_kwargs, 0

        return None

    def _setup_model_params(
        self, generation_kwargs: dict[str, t.Any], *, include_logprobs: bool = True
    ) -> dict[str, t.Any]:
        """Set up model-specific parameters.

        Args:
            generation_kwargs:
                The generation kwargs to pass to the model.
            include_logprobs (optional):
                Whether to add dataset label log probability arguments. Defaults to
                True.

        Returns:
            The updated generation kwargs with model-specific parameters configured.
        """
        if include_logprobs and self.buffer["first_label_token_mapping"]:
            generation_kwargs["logprobs"] = True
            generation_kwargs["top_logprobs"] = MAX_LITELLM_LOGPROBS

        # Set the generic thinking/reasoning-effort shape first. DeepSeek-specific
        # post-processing (below) rewrites this, since LiteLLM's DeepSeek
        # transformation discards `budget_tokens` and the `reasoning_effort` level.
        param = self.model_config.param
        if param == "thinking":
            generation_kwargs["thinking"] = dict(
                type="enabled", budget_tokens=REASONING_MAX_TOKENS - 1
            )
            log_once(
                f"Enabling thinking mode for model {self.model_config.model_id!r}",
                level=logging.DEBUG,
            )
        elif param == "no-thinking":
            generation_kwargs["thinking"] = dict(budget_tokens=0)
            log_once(
                f"Disabling thinking mode for model {self.model_config.model_id!r}",
                level=logging.DEBUG,
            )
        elif param in {"none", "minimal", "low", "medium", "high", "xhigh", "max"}:
            generation_kwargs["reasoning_effort"] = param
            log_once(
                f"Enabling reasoning effort {param!r} for model "
                f"{self.model_config.model_id!r}",
                level=logging.DEBUG,
            )

        # DeepSeek only recognises `thinking.type` and silently ignores
        # `budget_tokens`, which would otherwise leave thinking enabled (its
        # default), so we rewrite `thinking` to just the `type` field. Likewise,
        # LiteLLM's DeepSeek transformation maps `reasoning_effort` to only
        # `thinking.type` (enabled/disabled), discarding the effort level, so we
        # instead move it into `extra_body`, which is merged into the request after
        # provider param mapping and thus reaches the DeepSeek API untouched. The
        # `deepseek/` prefix is required to distinguish the official DeepSeek API
        # from open-weight deployments (e.g. vLLM, Ollama, OpenRouter), which do not
        # get this DeepSeek-API-specific param shaping.
        if self.model_config.model_id.startswith("deepseek/"):
            if param == "thinking":
                generation_kwargs["thinking"] = dict(type="enabled")
            elif param == "no-thinking":
                generation_kwargs["thinking"] = dict(type="disabled")
            elif param in {"none", "minimal", "low", "medium", "high", "xhigh", "max"}:
                generation_kwargs["extra_body"] = {
                    **generation_kwargs.get("extra_body", {}),
                    "reasoning_effort": generation_kwargs.pop("reasoning_effort"),
                }

        return generation_kwargs

    @property
    def data_collator(self) -> c.Callable[[list[dict[str, t.Any]]], dict[str, t.Any]]:
        """The data collator used to prepare samples during finetuning.

        Returns:
            The data collator.

        Raises:
            NotImplementedError:
                LiteLLM models do not support finetuning data collators.
        """
        raise NotImplementedError(
            "The `data_collator` property has not been implemented for LiteLLM models."
        )

    @property
    def extract_labels_from_generation(self) -> ExtractLabelsFunction:
        """The function used to extract the labels from the generated output.

        Returns:
            The function used to extract the labels from the generated output.
        """
        return _extract_labels_from_generation_helper(
            dataset_config=self.dataset_config,
            model_config=self.model_config,
            first_label_token_mapping=self.buffer["first_label_token_mapping"],
        )

    def generate(self, inputs: dict) -> GenerativeModelOutput:
        """Generate outputs from the model.

        Args:
            inputs:
                A batch of inputs to pass through the model.

        Returns:
            The generated model outputs.

        Raises:
            InvalidBenchmark:
                If the inputs do not contain either 'messages' or 'text' keys.
        """
        model_inputs: c.Sequence[c.Sequence[litellm.AllMessageValues] | str]
        if "messages" in inputs:
            model_inputs = inputs["messages"]
        elif "text" in inputs:
            model_inputs = inputs["text"]
        else:
            raise InvalidBenchmark(
                "The inputs must contain either 'messages' or 'text' keys."
            )

        # Get the mapping from labels to the first token in the label. We call this each
        # time we generate a new dataset since the dataset config can change
        self.buffer["first_label_token_mapping"] = get_first_label_token_mapping(
            dataset_config=self.dataset_config,
            model_config=self.model_config,
            tokeniser=None,
            generative_type=self.generative_type,
            log_metadata=self.log_metadata,
        )

        if self.generative_type == GenerativeType.BASE:
            model_inputs = self._strip_base_prompts_if_needed(model_inputs)

        all_responses: dict[int, "ModelResponse"] = {}
        inputs_to_run: c.Sequence[
            tuple[int, c.Sequence[litellm.AllMessageValues] | str]
        ] = list(enumerate(model_inputs))
        # Build the kwargs afresh for the current dataset and (re-)apply the
        # model-level adjustments learned from earlier errors. This is idempotent
        # and exists for the `self.generation_kwargs` user-override path, so that
        # nothing dataset-specific (like `max_completion_tokens`) leaks across
        # datasets via `self.generation_kwargs`; the `get_generation_kwargs` path
        # is already fully adjusted by that method itself
        generation_kwargs = self._apply_parameter_adjustments(
            generation_kwargs=dict(
                self.generation_kwargs
                or self.get_generation_kwargs(dataset_config=self.dataset_config)
            )
        )

        for attempt in range(num_attempts := 10):
            if not inputs_to_run:
                break

            batch_indices, batch_inputs = zip(*inputs_to_run)
            successes, failures = safe_run(
                self._generate_async(
                    model_id=self.model_config.model_id,
                    inputs=list(batch_inputs),
                    max_concurrent_calls=self.buffer["max_concurrent_calls"],
                    **generation_kwargs,
                )
            )

            # Store the successful model outputs
            for idx, response in successes:
                orig_idx = batch_indices[idx]
                all_responses[orig_idx] = response

            # If all requests were successful, break
            if not failures:
                inputs_to_run = []
                break

            # Put the failed requests back in the queue to try again
            inputs_to_run = [
                (batch_indices[idx], model_inputs[batch_indices[idx]])
                for idx, _ in failures
            ]
            log(
                f"Attempt {attempt + 1:,}/{num_attempts:,}: retrying "
                f"{len(inputs_to_run):,} failed message(s). Here is the first error: "
                f"{failures[0][1]}.",
                level=logging.DEBUG,
            )

            concurrency_errors = [
                idx
                for idx, (_, error) in enumerate(failures)
                if isinstance(error, RateLimitError)
                or (
                    isinstance(error, litellm.BadGatewayError)
                    and "timeout" in str(error).lower()
                )
            ]
            if concurrency_errors and self.buffer["max_concurrent_calls"] > 1:
                failures = [
                    failures[i]
                    for i in range(len(failures))
                    if i not in concurrency_errors
                ]
                self.buffer["max_concurrent_calls"] = max(
                    1, self.buffer["max_concurrent_calls"] // 2
                )
                log(
                    f"Reducing the maximum number of concurrent calls to "
                    f"{self.buffer['max_concurrent_calls']:,} due to rate limiting "
                    "or gateway timeouts.",
                    level=logging.DEBUG,
                )

            # Attempt to handle the exceptions, to improve the chance of getting
            # successful generations next time around
            time_to_wait = 0
            for _, error in failures:
                generation_kwargs, wait_time = self._handle_exception(
                    error=error, **generation_kwargs
                )
                time_to_wait = max(time_to_wait, wait_time)

            if time_to_wait > 0:
                log(
                    f"Waiting {time_to_wait} second(s) before retrying...",
                    level=logging.DEBUG,
                )
                sleep(time_to_wait)
        else:
            raise InvalidBenchmark(
                message=f"Failed to generate text, after {num_attempts:,} attempts."
            )

        # Extract the generations from the model output
        ordered_responses = [all_responses[i] for i in range(len(model_inputs))]
        model_output = self._create_model_output(
            model_responses=ordered_responses,
            model_id=self.model_config.model_id,
            classification_label_tokens=(
                self.buffer["first_label_token_mapping"].values()
                if isinstance(self.buffer["first_label_token_mapping"], dict)
                else None
            ),
        )

        if len(model_inputs) != len(model_output.sequences):
            raise InvalidBenchmark(
                f"Number of model inputs ({len(model_inputs):,}) does not match the "
                f"number of model outputs ({len(model_output.sequences):,})."
            )

        return model_output

    def _strip_base_prompts_if_needed(
        self, inputs: c.Sequence[c.Sequence[litellm.AllMessageValues] | str]
    ) -> c.Sequence[c.Sequence[litellm.AllMessageValues] | str]:
        """Apply tokenizer-aware prompt trimming for base completions.

        Args:
            inputs:
                Prepared prompts for the completion endpoint.

        Returns:
            Prompts trimmed only when the tokenizer requires it.
        """
        tokeniser = self._prompt_tokeniser
        if tokeniser is None:
            return list(inputs)
        labels = list(self.dataset_config.prompt_label_mapping.values()) or [
            "negative",
            "positive",
        ]
        if should_prompts_be_stripped(
            labels_to_be_generated=labels, tokeniser=tokeniser
        ):
            return [item.strip() if isinstance(item, str) else item for item in inputs]
        return list(inputs)

    def get_generation_kwargs(self, dataset_config: DatasetConfig) -> dict[str, t.Any]:
        """Get the generation arguments for the model.

        Persisted parameter adjustments learned from earlier errors are applied
        both before and after the internal test request, so the returned kwargs
        never contain parameters we already know this model rejects.

        Args:
            dataset_config:
                The dataset configuration.

        Returns:
            A dictionary of generation kwargs configured for the model.
        """
        # Set core generation arguments
        generation_kwargs: dict[str, t.Any] = dict(
            max_completion_tokens=(
                REASONING_MAX_TOKENS
                if self.generative_type == GenerativeType.REASONING
                else dataset_config.max_generated_tokens
            ),
            stop=(["\n\n"] if self.generative_type == GenerativeType.BASE else []),
            temperature=0.0,
            seed=4242,
            api_key=self.inference_api_key,
            api_base=self.inference_api_base,
            api_version=self.benchmark_config.api_version,
            max_retries=3,
        )

        # Set up response_format for structured generation
        is_label_classification = dataset_config.task.task_group in {
            TaskGroup.SEQUENCE_CLASSIFICATION,
            TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION,
        } and (
            bool(dataset_config.labels)
            or dataset_config.task.task_group
            == TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION
        )
        if self.generative_type == GenerativeType.REASONING and (
            dataset_config.task.uses_structured_output or is_label_classification
        ):
            log_once(
                f"The model {self.model_config.model_id!r} is a reasoning model "
                "and thus does not support structured generation, so we do not "
                "enable it.",
                level=logging.DEBUG,
            )
        elif dataset_config.task.uses_structured_output:
            generation_kwargs = self._setup_response_format(
                dataset_config=dataset_config, generation_kwargs=generation_kwargs
            )
        elif is_label_classification:
            mapped_labels = [
                dataset_config.prompt_label_mapping[label]
                for label in dataset_config.labels
            ]
            label_type = (
                t.Literal.__getitem__(tuple(mapped_labels)) if mapped_labels else str
            )
            keys_and_their_types = {CLASSIFICATION_OUTPUT_KEY: (label_type, ...)}
            pydantic_class = create_model("AnswerFormat", **keys_and_their_types)
            generation_kwargs["response_format"] = pydantic_class

        # Ollama reasoning model
        if self.is_ollama and self.generative_type == GenerativeType.REASONING:
            generation_kwargs["think"] = True
            log_once(
                "Enabling thinking mode for Ollama model "
                f"{self.model_config.model_id!r}",
                level=logging.DEBUG,
            )

        # Ordbogen model
        if self.model_config.model_id.startswith("ordbogen/"):
            generation_kwargs["include_reasoning"] = False

        # Model-specific parameters
        generation_kwargs = self._setup_model_params(
            generation_kwargs=generation_kwargs
        )

        # Apply the persisted model-level adjustments learned from earlier errors
        # before probing the model, so the test request below does not re-send
        # parameters we already know this model rejects.
        generation_kwargs = self._apply_parameter_adjustments(
            generation_kwargs=generation_kwargs
        )

        test_input: c.Sequence[litellm.AllMessageValues] | str
        if self.generative_type == GenerativeType.BASE:
            test_input = "Test message json"
        else:
            test_input = [
                litellm.ChatCompletionUserMessage(
                    role="user", content="Test message json"
                )
            ]
        generation_kwargs = self._probe_generation_kwargs(
            generation_kwargs=generation_kwargs, test_input=test_input
        )

        return generation_kwargs

    def _setup_response_format(
        self, dataset_config: DatasetConfig, generation_kwargs: dict[str, t.Any]
    ) -> dict[str, t.Any]:
        """Set up response_format for structured generation.

        Args:
            dataset_config:
                The dataset configuration.
            generation_kwargs:
                The generation kwargs to pass to the model.

        Returns:
            The updated generation kwargs with response_format configured.

        Raises:
            InvalidBenchmark:
                If structured generation is required but not implemented for the task.
        """
        if dataset_config.task.structured_output_format is not None:
            pydantic_class = dataset_config.task.structured_output_format
            generation_kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": pydantic_class.__class__.__name__,
                    "schema": pydantic_class.model_json_schema(),
                },
            }
            log_once(
                "Enabling structured generation for model "
                f"{self.model_config.model_id!r} with response_format "
                f"{pydantic_class.model_json_schema()}.",
                level=logging.DEBUG,
            )
            return generation_kwargs

        if self.inference_api_base is not None or supports_response_schema(
            model=self.model_config.model_id
        ):
            if dataset_config.task.task_group == TaskGroup.TOKEN_CLASSIFICATION:
                tag_names = list(dataset_config.prompt_label_mapping.values())
                keys_and_their_types: dict[str, t.Any] = {
                    tag_name: (conlist(str, max_length=5), ...)
                    for tag_name in tag_names
                }
                pydantic_class = create_model("AnswerFormat", **keys_and_their_types)
                generation_kwargs["response_format"] = pydantic_class
                log_once(
                    "Enabling structured generation for model "
                    f"{self.model_config.model_id!r} with the JSON schema "
                    f"{pydantic_class.model_json_schema()}",
                    level=logging.DEBUG,
                )
                return generation_kwargs
            elif dataset_config.task == LOGIC:
                generation_kwargs["response_format"] = dict(type="json_object")
                log_once(
                    "Enabling structured generation for model "
                    f"{self.model_config.model_id!r} with a generic JSON schema",
                    level=logging.DEBUG,
                )
                return generation_kwargs
            else:
                raise InvalidBenchmark(
                    "This task requires structured generation, but it has not "
                    "been implemented for this task yet. Please open an issue "
                    "at https://github.com/EuroEval/EuroEval/issues."
                )

        generation_kwargs["response_format"] = dict(type="json_object")
        log_once(
            "Enabling structured JSON generation for model "
            f"{self.model_config.model_id!r} with no custom JSON schema, as "
            "the model does not support schemas.",
            level=logging.DEBUG,
        )
        return generation_kwargs

    @property
    def generative_type(self) -> GenerativeType | None:
        """The generative type of the model.

        Returns:
            The generative type of the model, or None if it has not been set yet.
        """
        if self.benchmark_config.generative_type is not None:
            type_ = self.benchmark_config.generative_type
        elif self.is_ollama:
            reasoning_model = "thinking" in (self._ollama_show.capabilities or [])
            if reasoning_model:
                type_ = GenerativeType.REASONING
            elif self.model_config.model_id.startswith("ollama_chat/"):
                type_ = GenerativeType.INSTRUCTION_TUNED
            else:
                type_ = GenerativeType.BASE
        elif self.model_config.param in {"thinking"}:
            type_ = GenerativeType.REASONING
        elif self.model_config.param in {"no-thinking"}:
            type_ = GenerativeType.INSTRUCTION_TUNED
        elif re.fullmatch(
            pattern="|".join(REASONING_MODELS),
            string=self.model_config.model_id,
            flags=re.IGNORECASE,
        ):
            type_ = GenerativeType.REASONING
        elif re.fullmatch(
            pattern="|".join(BASE_DECODER_MODELS),
            string=self.model_config.model_id,
            flags=re.IGNORECASE,
        ):
            type_ = GenerativeType.BASE
        elif supports_reasoning(model=self.model_config.model_id):
            type_ = GenerativeType.REASONING
        elif self.buffer.get("uses_reasoning_content", False):
            type_ = GenerativeType.REASONING
        else:
            type_ = GenerativeType.INSTRUCTION_TUNED

        if self.log_metadata:
            log_once(
                f"Detected generative type {type_.name!r} for model "
                f"{self.model_config.model_id!r}",
                level=logging.DEBUG,
            )
        return type_

    @classmethod
    def get_model_config(
        cls, model_id: str, benchmark_config: BenchmarkConfig
    ) -> ModelConfig:
        """Fetch the model configuration.

        Args:
            model_id:
                The model ID.
            benchmark_config:
                The benchmark configuration.

        Returns:
            The model configuration.
        """
        model_id_components = split_model_id(model_id=model_id)

        # Backwards compatibility: If the revision is set but not the parameter, we
        # assume that the revision is actually the parameter and log this as a warning.
        if model_id_components.revision != "main" and model_id_components.param is None:
            proper_model_id = (
                f"{model_id_components.model_id}#{model_id_components.revision}"
            )
            log_once(
                f"The model ID {model_id!r} specifies a revision "
                f"{model_id_components.revision!r} but not a parameter. We assume "
                "that the revision is actually the parameter and set the revision "
                "to 'main'. In the future, use the new '#' syntax to specify the "
                f"parameter (in this case, this would be {proper_model_id!r}), as this "
                "will be an error in future versions of EuroEval.",
                level=logging.WARNING,
            )
            model_id_components.param = model_id_components.revision
            model_id_components.revision = "main"

        return ModelConfig(
            model_id=model_id_components.model_id,
            revision=model_id_components.revision,
            param=model_id_components.param,
            task="text-generation",
            languages=list(),
            merge=False,
            inference_backend=InferenceBackend.LITELLM,
            model_type=ModelType.GENERATIVE,
            fresh=False,
            model_cache_dir=create_model_cache_dir(
                cache_dir=benchmark_config.cache_dir, model_id=model_id
            ),
            adapter_base_model_id=None,
            release_date=get_api_model_release_date(model_id_components.model_id),
        )

    @property
    def inference_api_base(self) -> str | None:
        """The API base used for inference requests."""
        if self._atlascloud_api_base is not None:
            return self._atlascloud_api_base
        return self.benchmark_config.api_base

    @property
    def inference_api_key(self) -> str | None:
        """The API key used for inference requests."""
        if self._atlascloud_api_key is not None:
            return self._atlascloud_api_key
        return self.benchmark_config.api_key

    @cached_property
    def model_max_length(self) -> int:
        """The maximum length of the model.

        Returns:
            The maximum length of the model.
        """
        if self.benchmark_config.max_context_length is not None:
            return self.benchmark_config.max_context_length
        registered_length = get_api_model_context_length(
            model_id=self.model_config.model_id
        )
        if registered_length is not None:
            return registered_length

        # If it is an Ollama model then we can get the maximum length from the Ollama
        # Python SDK
        if self.is_ollama:
            ollama_model_id = "/".join(self.model_config.model_id.split("/")[1:])
            model_info = self._ollama_show.modelinfo
            if model_info is not None:
                context_length_keys = [
                    key for key in model_info.keys() if "context_length" in key.lower()
                ]
                if context_length_keys:
                    context_length = model_info[context_length_keys[0]]
                    if context_length is not None:
                        if self.log_metadata:
                            log_once(
                                f"Detected context length key "
                                f"{context_length_keys[0]!r} for Ollama model "
                                f"{ollama_model_id!r}",
                                level=logging.DEBUG,
                            )
                        return int(context_length)
                elif self.log_metadata:
                    log_once(
                        f"Tried to get the maximum length of the Ollama model "
                        f"{ollama_model_id!r}, but could not find a context length. "
                        f"The model info was {model_info}. Returning -1",
                        level=logging.DEBUG,
                    )

        # If it is a model accessed through the Hugging Face inference API then we can
        # get the maximum length from the Hugging Face model configuration from the
        # Hugging Face Hub
        if self.model_config.model_id.startswith("huggingface/"):
            model_id = "/".join(self.model_config.model_id.split(sep="/")[-2:])
            if HuggingFaceEncoderModel.model_exists(
                model_id=model_id, benchmark_config=self.benchmark_config
            ):
                hf_config = load_hf_model_config(
                    model_id=model_id,
                    num_labels=self.dataset_config.num_labels,
                    id2label=self.dataset_config.id2label,
                    label2id=self.dataset_config.label2id,
                    revision="main",
                    model_cache_dir=self.model_config.model_cache_dir,
                    api_key=self.benchmark_config.api_key,
                    trust_remote_code=self.benchmark_config.trust_remote_code,
                    run_with_cli=self.benchmark_config.run_with_cli,
                )

                tokeniser = load_tokeniser(
                    model=None,
                    model_id=model_id,
                    trust_remote_code=self.benchmark_config.trust_remote_code,
                    model_config=self.model_config,
                )

                all_max_lengths: list[int] = list()

                # Add the registered max length of the tokeniser
                if hasattr(
                    tokeniser, "model_max_length"
                ) and tokeniser.model_max_length < int(1e30):
                    all_max_lengths.append(tokeniser.model_max_length)

                # Add the max length derived from the model's input sizes
                if hasattr(tokeniser, "max_model_input_sizes"):
                    all_max_lengths.extend(
                        [
                            size
                            for size in tokeniser.max_model_input_sizes.values()
                            if size is not None
                        ]
                    )

                # Add max length candidates from the model's configuration
                candidate_config_max_lengths = [
                    "max_position_embeddings",
                    "max_sequence_length",
                    "model_max_length",
                    "sliding_window",
                    "sliding_window_size",
                    "n_positions",
                ]
                for candidate_config_max_length in candidate_config_max_lengths:
                    if (
                        hasattr(hf_config, candidate_config_max_length)
                        and (value := getattr(hf_config, candidate_config_max_length))
                        is not None
                    ):
                        all_max_lengths.append(value)

                # To avoid models having artificially low max lengths, we remove any max
                # lengths that are less than 128
                all_max_lengths = [
                    max_length for max_length in all_max_lengths if max_length >= 128
                ]

                if len(list(all_max_lengths)) > 0:
                    return min(list(all_max_lengths))

        return -1

    @classmethod
    def model_exists(
        cls, model_id: str, benchmark_config: BenchmarkConfig
    ) -> bool | NeedsExtraInstalled | NeedsEnvironmentVariable:
        """Check if a model exists.

        Args:
            model_id:
                The model ID.
            benchmark_config:
                The benchmark configuration.

        Returns:
            Whether the model exists, or an error describing why we cannot check
            whether the model exists.

        Raises:
            APIError:
                The the API is not available.
        """
        model_id = split_model_id(model_id=model_id).model_id
        if model_id in litellm.model_list:
            return True

        set_up_benchmark_config_for_model(
            benchmark_config=benchmark_config, model_id=model_id
        )

        # Atlas Cloud settings are resolved per model, without touching the shared
        # benchmark config that is reused for all the other models
        api_key = benchmark_config.api_key
        api_base = benchmark_config.api_base
        is_atlascloud_model = model_id.startswith(ATLASCLOUD_API_PREFIX)
        if is_atlascloud_model:
            try:
                api_key = get_atlascloud_api_key()
            except NeedsEnvironmentVariable as e:
                return e
            api_base = ATLASCLOUD_API_BASE

        # Separate check for Ollama models
        if model_id.startswith("ollama/") or model_id.startswith("ollama_chat/"):
            ollama_model_exists = try_download_ollama_model(
                model_id=model_id, progress_bar=benchmark_config.progress_bar
            )
            if ollama_model_exists:
                return ollama_model_exists

        num_attempts = 10
        for _ in range(num_attempts):
            try:
                litellm.completion(
                    messages=[dict(role="user", content="X")],
                    model=clean_model_id(
                        model_id=model_id, benchmark_config=benchmark_config
                    ),
                    max_tokens=1,
                    api_key=api_key,
                    api_base=api_base,
                    api_version=benchmark_config.api_version,
                )
                return True
            # A rate limit indicates that the model *does* exist, but we are being rate
            # limited.
            except RateLimitError:
                return True
            except (
                APIConnectionError,
                Timeout,
                ServiceUnavailableError,
                InternalServerError,
            ) as e:
                log(
                    "Service temporarily unavailable while checking for model "
                    f"existence of the model {model_id!r}. The error message was: {e}. "
                    "Retrying in 10 seconds...",
                    level=logging.INFO,
                )
                sleep(10)
            except APIError as e:
                if "'503 Service Unavailable" not in str(e):
                    raise e
                log(
                    f"Failed to check if model {model_id!r} exists. Retrying in 10 "
                    "seconds...",
                    level=logging.WARNING,
                )
                sleep(10)
            except (BadRequestError, NotFoundError) as e:
                # Sometimes the error is simply because the completion couldn't finish.
                # We don't really care about that, since it still shows that the model
                # exists.
                if "could not finish the message" in str(e).lower():
                    return True

                # In case we're using `api_base`, try again with the `/v1` suffix
                if api_base is not None and not api_base.endswith("/v1"):
                    api_base += "/v1"
                    if not is_atlascloud_model:
                        benchmark_config.api_base = api_base
                    continue

                # Check for misspelled model IDs
                candidate_models = [
                    candidate_model_id
                    for candidate_model_id in litellm.model_list
                    if candidate_model_id.startswith(model_id)
                ]
                match len(candidate_models):
                    case 0:
                        pass
                    case 1:
                        log(
                            f"Could not find the model ID {model_id!r}. Did you mean "
                            f"{candidate_models[0]!r}?",
                            level=logging.WARNING,
                        )
                    case _:
                        candidate_models_str = "', '".join(candidate_models)
                        log(
                            f"Could not find the model ID {model_id!r}. Did you mean "
                            "any of the following model IDs: "
                            f"'{candidate_models_str}'?",
                            level=logging.WARNING,
                        )
                return False
        else:
            log(
                f"Failed to check if model {model_id!r} exists after {num_attempts} "
                "attempts. Assuming it does not exist.",
                level=logging.ERROR,
            )
            return False

    @cached_property
    def num_params(self) -> int:
        """The number of parameters in the model.

        Returns:
            The number of parameters in the model.
        """
        if self.benchmark_config.num_parameters is not None:
            return self.benchmark_config.num_parameters

        # Start by trying out the regex mapping, and use the value if it matches
        for key, value in NUM_PARAMS_MAPPING.items():
            if re.fullmatch(pattern=key, string=self.model_config.model_id) is not None:
                return value

        # If it is an Ollama model then we can get the number of parameters from the
        # Ollama Python SDK
        if self.is_ollama:
            model_info = self._ollama_show.modelinfo
            if model_info is not None:
                num_params = model_info.get("general.parameter_count")
                if num_params is not None:
                    return int(num_params)

        # If it is a model accessed through the Hugging Face inference API then we can
        # get the number of parameters from the Hugging Face model configuration from
        # the Hugging Face Hub
        if self.model_config.model_id.startswith("huggingface/"):
            model_id = "/".join(self.model_config.model_id.split(sep="/")[-2:])
            if HuggingFaceEncoderModel.model_exists(
                model_id=model_id, benchmark_config=self.benchmark_config
            ):
                # Try safetensors metadata first
                num_params_or_none = get_num_params_from_safetensors_metadata(
                    model_id=model_id,
                    revision="main",
                    api_key=self.benchmark_config.api_key,
                )
                if num_params_or_none is not None:
                    return num_params_or_none

                # Otherwise, try the Hugging Face model configuration
                hf_config = load_hf_model_config(
                    model_id=model_id,
                    num_labels=self.dataset_config.num_labels,
                    id2label=self.dataset_config.id2label,
                    label2id=self.dataset_config.label2id,
                    revision="main",
                    model_cache_dir=self.model_config.model_cache_dir,
                    api_key=self.benchmark_config.api_key,
                    trust_remote_code=self.benchmark_config.trust_remote_code,
                    run_with_cli=self.benchmark_config.run_with_cli,
                )
                if (
                    hasattr(hf_config, "num_params")
                    and hf_config.num_params is not None
                ):
                    return hf_config.num_params

        return -1

    def prepare_dataset(
        self, dataset: "DatasetDict", task: Task, itr_idx: int
    ) -> "DatasetDict":
        """Prepare the dataset for the model.

        This includes things like tokenisation.

        Args:
            dataset:
                The dataset to prepare.
            task:
                The task to prepare the dataset for.
            itr_idx:
                The index of the dataset in the iterator.

        Returns:
            The prepared dataset.
        """
        return _prepare_dataset_helper(
            dataset=dataset,
            task=task,
            model_config=self.model_config,
            dataset_config=self.dataset_config,
            benchmark_config=self.benchmark_config,
            generative_type=self.generative_type,
            itr_idx=itr_idx,
            always_populate_text_field=False,
            tokeniser=None,
            classification_output_key=(
                CLASSIFICATION_OUTPUT_KEY
                if (
                    self.dataset_config.task.task_group
                    in {
                        TaskGroup.SEQUENCE_CLASSIFICATION,
                        TaskGroup.MULTIPLE_CHOICE_CLASSIFICATION,
                    }
                )
                else None
            ),
        )

    @property
    def trainer_class(self) -> t.Type["Trainer"]:
        """The Trainer class to use for finetuning.

        Returns:
            The Trainer class.

        Raises:
            NotImplementedError:
                LiteLLM models do not support finetuning trainers.
        """
        raise NotImplementedError(
            "The `trainer_class` property has not been implemented for LiteLLM models."
        )

    @cached_property
    def vocab_size(self) -> int:
        """The vocabulary size of the model.

        Returns:
            The vocabulary size of the model.
        """
        if self.benchmark_config.vocabulary_size is not None:
            return self.benchmark_config.vocabulary_size
        # Start by trying out the regex mapping, and use the value if it matches
        for key, value in VOCAB_SIZE_MAPPING.items():
            if re.fullmatch(pattern=key, string=self.model_config.model_id) is not None:
                return value

        # If it is a model accessed through the Hugging Face inference API then we can
        # get the vocabulary size from the Hugging Face model configuration from the
        # Hugging Face Hub
        if self.model_config.model_id.startswith("huggingface/"):
            model_id = "/".join(self.model_config.model_id.split(sep="/")[-2:])
            if HuggingFaceEncoderModel.model_exists(
                model_id=model_id, benchmark_config=self.benchmark_config
            ):
                hf_config = load_hf_model_config(
                    model_id=model_id,
                    num_labels=self.dataset_config.num_labels,
                    id2label=self.dataset_config.id2label,
                    label2id=self.dataset_config.label2id,
                    revision="main",
                    model_cache_dir=self.model_config.model_cache_dir,
                    api_key=self.benchmark_config.api_key,
                    trust_remote_code=self.benchmark_config.trust_remote_code,
                    run_with_cli=self.benchmark_config.run_with_cli,
                )

                tokeniser = load_tokeniser(
                    model=None,
                    model_id=model_id,
                    trust_remote_code=self.benchmark_config.trust_remote_code,
                    model_config=self.model_config,
                )

                if (
                    hasattr(hf_config, "vocab_size")
                    and hf_config.vocab_size is not None
                ):
                    vocab_size = hf_config.vocab_size
                elif (
                    hasattr(tokeniser, "vocab_size")
                    and tokeniser.vocab_size is not None
                ):
                    vocab_size = tokeniser.vocab_size
                else:
                    vocab_size = -1
                return vocab_size

        return -1


def clean_model_id(model_id: str, benchmark_config: BenchmarkConfig) -> str:
    """Clean a model ID.

    This adds the default `openai/` prefix to the model ID if we're benchmarking a
    custom API inference server and no prefix is used, just to make it more
    convenient for the user.

    Args:
        model_id:
            The model ID.
        benchmark_config:
            The benchmark configuration.

    Returns:
        The cleaned model ID.
    """
    new_model_id = deepcopy(model_id)
    if re.fullmatch(
        pattern=(
            r"bedrock/(?:(?:global|us|us-gov|in)\.)?"
            r"(?:openai\.gpt-.*|xai\.grok-4\.[67])"
        ),
        string=new_model_id,
    ):
        new_model_id = "bedrock/converse/" + new_model_id.removeprefix("bedrock/")

    # Detect the gateway before stripping its prefix. Once a gateway prefix such as
    # `atlascloud/` has been matched, the remainder is that gateway's own model ID
    # (which can start with a LiteLLM provider prefix such as `deepseek/`), so the
    # transport must not be inferred from it
    gateway_prefix = next(
        (
            prefix
            for prefix in UNOFFICIAL_INFERENCE_API_PREFIXES
            if new_model_id.startswith(prefix)
        ),
        None,
    )
    if gateway_prefix is not None:
        new_model_id = new_model_id.removeprefix(gateway_prefix)

    api_base = benchmark_config.api_base
    if gateway_prefix == ATLASCLOUD_API_PREFIX:
        api_base = ATLASCLOUD_API_BASE

    if api_base is not None and (
        gateway_prefix is not None
        or not any(
            new_model_id.startswith(prefix) for prefix in CUSTOM_INFERENCE_API_PREFIXES
        )
    ):
        if benchmark_config.generative_type == GenerativeType.BASE:
            prefix = "text-completion-openai/"
        else:
            prefix = "openai/"
        new_model_id = prefix + new_model_id

    # When we want to evaluate an OpenAI model on a custom inference server, such as HF
    # inference endpoints, LiteLLM gets confused since it's already using the `openai/`
    # prefix. We thus have to add it twice, and this hack here is to ensure that we
    # don't store the results with model ID `openai/openai/...`.
    elif api_base is not None and new_model_id.startswith("openai/"):
        new_model_id = "openai/openai/" + re.sub(r"(openai/)*", "", new_model_id)

    return new_model_id


def get_api_model_context_length(model_id: str) -> int | None:
    """Get a registered context length for an API model identifier.

    Args:
        model_id:
            The LiteLLM model identifier.

    Returns:
        The registered context length, or None if no mapping matches.
    """
    for pattern, context_length in MODEL_MAX_LENGTH_MAPPING.items():
        if re.fullmatch(pattern=pattern, string=model_id) is not None:
            return context_length
    return None


def get_api_model_release_date(model_id: str) -> str | None:
    """Get an API model release date from its version or manual metadata.

    Args:
        model_id:
            The LiteLLM model identifier.

    Returns:
        The ISO-formatted release date, or None if no date is known.
    """
    annotated = get_annotated_release_date(model_id=model_id)
    if annotated is not None:
        return annotated

    date_match = re.search(r"(?<!\d)(\d{4})-?(\d{2})-?(\d{2})(?!\d)", model_id)
    if date_match is not None:
        try:
            return datetime.date(*map(int, date_match.groups())).isoformat()
        except ValueError:
            pass
    return None


def get_annotated_release_date(model_id: str) -> str | None:
    """Get a release date from the manually maintained annotations.

    These are authoritative, including corrections to a date embedded in an
    upstream model identifier, and they are the only way to date a model that
    exists on neither the Hub nor a documented API.

    Args:
        model_id:
            The model identifier.

    Returns:
        The ISO-formatted date, or None if the model is not annotated.
    """
    for pattern, release_date in MODEL_RELEASE_DATE_MAPPING.items():
        if re.fullmatch(pattern=pattern, string=model_id) is not None:
            return release_date
    return None


def get_atlascloud_api_key() -> str:
    """Get the Atlas Cloud API key from the environment.

    Returns:
        The API key.

    Raises:
        NeedsEnvironmentVariable:
            If the `ATLASCLOUD_API_KEY` environment variable is missing or empty.
            This is checked up front, as LiteLLM's OpenAI transport would otherwise
            fall back to `OPENAI_API_KEY` and send it to Atlas Cloud.
    """
    api_key = os.getenv(ATLASCLOUD_API_KEY_ENV_VAR)
    if api_key is None or not api_key.strip():
        raise NeedsEnvironmentVariable(env_var=ATLASCLOUD_API_KEY_ENV_VAR)
    return api_key


def set_up_benchmark_config_for_model(
    benchmark_config: BenchmarkConfig, model_id: str
) -> None:
    """Set up the benchmark configuration for the model.

    Args:
        benchmark_config:
            The benchmark configuration to set up.
        model_id:
            The model ID.
    """
    if (
        benchmark_config.api_base is None
        and re.fullmatch(
            pattern=r"bedrock_mantle/(?:openai\.gpt-[56].*|xai\.grok-4\.[36])",
            string=model_id,
        )
        is not None
    ):
        region = (
            os.getenv("BEDROCK_MANTLE_REGION")
            or os.getenv("AWS_REGION_NAME")
            or os.getenv("AWS_REGION")
            or "us-east-1"
        )
        benchmark_config.api_base = (
            os.getenv("BEDROCK_MANTLE_API_BASE")
            or f"https://bedrock-mantle.{region}.api.aws/openai/v1"
        )
    if model_id.startswith("ordbogen/"):
        benchmark_config.api_key = os.getenv("ORDBOGEN_API_KEY")
        benchmark_config.api_base = "https://api.ordbogen.ai/v1"
    elif model_id.startswith("alx/"):
        benchmark_config.api_key = os.getenv("ALX_API_KEY")
        benchmark_config.api_base = "https://inference.alexandra.dk/v1"


def try_download_ollama_model(model_id: str, progress_bar: bool) -> bool:
    """Try to download an Ollama model.

    Args:
        model_id:
            The model ID. If the model does not start with "ollama/" or "ollama_chat/"
            then this function will return False.
        progress_bar:
            Whether to show a progress bar while downloading the model.

    Returns:
        Whether the model was downloaded successfully.

    Raises:
        InvalidModel:
            If Ollama is not running or the model cannot be downloaded.
    """
    if not (model_id.startswith("ollama/") or model_id.startswith("ollama_chat/")):
        return False

    if model_id.startswith("ollama/"):
        log_once(
            "You're trying to benchmark a model with the old 'ollama/' prefix, which "
            "probably results in bad performance, as it doesn't use the model's chat "
            "template. If the model is not a chat model then just disregard this "
            "warning, but if it is a chat model then please cancel this run and "
            "use the 'ollama_chat/' prefix instead.",
            level=logging.WARNING,
        )

    try:
        downloaded_ollama_models: c.Sequence[str] = [
            model_obj.model
            for model_obj in ollama.list().models
            if model_obj.model is not None
        ]
    except ConnectionError as e:
        raise InvalidModel(
            "Ollama does not seem to be running, so we cannot evaluate the model "
            f"{model_id!r}. Please make sure that Ollama is running and try again."
        ) from e

    ollama_model_id = "/".join(model_id.split("/")[1:])
    if ollama_model_id not in downloaded_ollama_models:
        # Try fetching the model info
        try:
            response = ollama.pull(model=ollama_model_id, stream=True)
        except ollama.ResponseError as e:
            if "file does not exist" in str(e).lower():
                # Check if the model exists if we prepend "hf.co/"
                try:
                    ollama_model_id_with_prefix = f"hf.co/{ollama_model_id}"
                    model_id_with_prefix = (
                        f"{model_id.split('/')[0]}/{ollama_model_id_with_prefix}"
                    )
                    ollama.pull(model=ollama_model_id_with_prefix, stream=True)
                    log_once(
                        f"The model {model_id!r} cannot be found on Ollama, but the "
                        f"model {model_id_with_prefix} *was* found, so we would "
                        "recommend you cancelling this run and trying the evaluation "
                        "with that model ID instead.",
                        level=logging.WARNING,
                    )
                    return False
                except ollama.ResponseError as inner_e:
                    if "file does not exist" in str(inner_e).lower():
                        return False
                    else:
                        raise InvalidModel(
                            f"Failed to download Ollama model {ollama_model_id}. "
                            f"The error message was: {inner_e}"
                        ) from inner_e
            else:
                raise InvalidModel(
                    f"Failed to download Ollama model {ollama_model_id}. "
                    f"The error message was: {e}"
                ) from e

        # Download the model
        with get_pbar(
            desc=f"Downloading {ollama_model_id}",
            unit_scale=True,
            unit="B",
            disable=not progress_bar,
        ) as pbar:
            for status in response:
                if status.total is not None:
                    pbar.total = status.total
                if status.completed is not None:
                    pbar.update(status.completed - pbar.n)
        return True

    else:
        log_once(
            f"Ollama model {ollama_model_id!r} already downloaded, so skipping "
            "download.",
            level=logging.DEBUG,
        )
        return True
