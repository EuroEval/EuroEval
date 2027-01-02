# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/) and this
project adheres to [Semantic Versioning](http://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Added the Voyager release date and reasoning classification for OpenAI GPT-Ada.
- Added Claude Opus 5.6 metadata: 1M-token context, release date, and reasoning
  classification for direct Anthropic and Bedrock model IDs.
- Added the unofficial common-sense reasoning datasets
  [ObviousQA](https://huggingface.co/datasets/Heronetic/ObviousQA) for English and its
  Dutch translation [ObviousQA-nl](https://huggingface.co/datasets/AIStudioDelta/ObviousQA-nl).
  They consist of objectively obvious true/false, yes/no and multiple-choice questions,
  each with a paraphrase. This was contributed by @Rijgersberg ✨
- Added GPT-6.3 Astra's 1.05M-token context and 2026-12-11 release date. Historical
  records without a usable context now display the registered value without changing
  stored results.
- Added the Swedish summarisation dataset `riksdagen-summ-sv`, built from CC0
  public-domain Swedish parliamentary committee reports and government bills
  (`naiss-se/riksdagen-summ-sv`). It is marked as `unofficial` for now. This was
  contributed by @BirgerMoell ✨
- Added Montenegrin (`cnr`) as a language, including Cyrillic-to-Latin
  transliteration for character-based metrics. No Montenegrin datasets yet.
  This was contributed by @bassam-111 ✨
- Added the Dutch words-in-context dataset WiC-NL, marked as official.
- Added an optional invalid-benchmark callback so callers can record unscorable planned
  evaluations while continuing the benchmark run.
- Added resumable benchmark plan callbacks for broker-covered results.
- Added Schibsted-sv as an official Swedish summarisation dataset.

### Changed

- Shared strict broker and worker model metadata classification in the bundled EuroEval
  distribution.
- Masked padding logits (`attention_mask == 0` and right-padded evaluation tails) to
  `-inf` in question-answering training loss and answer extraction, and enabled
  dynamic per-batch padding with aligned `pad_to_multiple_of` collation for verified
  padding-invariant encoder architectures on question-answering tasks (preserving
  `padding="max_length"` and unrounded collation for unverified architectures). This
  is an intentional QA objective change that may slightly shift QA scores while
  eliminating long-context padding waste and MPS segfaults.
  This was contributed by @TheAstroByte ✨
- Reduce encoder finetuning overhead by saving only the best checkpoint's model weights
  (outside FSDP/DeepSpeed), disabling Trainer NaN/Inf log filtering, and skipping unused
  question-answering validation logit gathering. This was contributed by @TheAstroByte ✨
- Raised the minimum PyTorch requirement to `torch>=2.13.0` and enabled the fused
  `adamw_torch_fused` optimizer for finetuning on MPS and CUDA devices, keeping
  `adamw_torch` on CPU. This was contributed by @TheAstroByte ✨

### Fixed

- Tool-calling accuracy now counts malformed model outputs as failed calls even when
  running Python with `-O` or when a prediction exceeds the JSON decoder's nesting or
  integer length limits. This was contributed by @Honorllq ✨
- The `math` metric no longer stalls on answers with a long run of whitespace. An answer
  with 1,000 spaces took about a second to score, and one with 4,000 over a minute. This
  was contributed by @hassaanch23 ✨
- The `math` metric now reads fractions without braces, such as `\frac43`, and braces
  around a value. Correct answers were scored as wrong, and an answer such as `-{5}`
  crashed the evaluation. This was contributed by @hassaanch23 ✨
- The `math` metric now reads an integer in front of a fraction as a mixed number, so
  `2\frac{1}{2}` is 2.5. It was read as the product 1, so correct answers were scored as
  wrong and an answer of `1` was accepted. This was contributed by @hassaanch23 ✨
- The `math` metric preserves multiplication after signed exponents, including repeated
  unary signs and scientific notation with a trailing decimal point in the mantissa.
- Retry transient Hugging Face dataset outages with bounded backoff for up to 10.5 minutes,
  while classifying missing datasets and credential failures as invalid benchmarks.
- An `eval.yaml` with a non-string value in a string field (such as `prompt_template`,
  `input_column` or `test_split`) is now rejected, as invalid integer, label and
  choices fields already are, instead of logging an error and silently loading the
  dataset with the default value. This was contributed by @avalyset ✨
- Normalize ChrF predictions and references to NFC before scoring so canonically
  equivalent Unicode text receives the same score without removing accents.
- The IFEval constraints that ask for an answer in Spanish, French or Catalan in all
  capital letters now detect the language on the lowercased answer. The language detector
  takes most all-caps text in these languages for English, German or Portuguese, so
  correct answers were scored as wrong. This was contributed by @alialrikabi313 ✨
- Free-text answers to multiple choice questions, such as "Answer: c", are now parsed as
  the letter they contain, instead of as the first letter of the answer ("a"). This
  applies when neither logprobs nor a JSON label is available.
  This was contributed by @avalyset ✨
- Reduce LiteLLM request concurrency after gateway timeout errors.
- Requesting a single `eval.yaml` task entry by its task-index identity (such as
  `repo::dan::test::__task_1__`) now selects only that entry. When another loaded entry
  shared its configuration and split, the request expanded to every subset of the
  repository, and an unknown task index did the same instead of being reported.
  This was contributed by @avalyset ✨
- Tool calling accuracy now accepts correct object arguments. BFCL lists the expected
  values for each key of an object, which the metric compared directly with the predicted
  object, so these calls were always scored as wrong. A prediction that copies these
  lists is no longer accepted. This was contributed by @avalyset ✨
- Reuse the shared checkpoint-download path for zero-shot classifiers in download-only
  benchmarks.
- Enable RNG-preserving gradient checkpointing automatically for supported finetuning
  models to reduce activation memory.
- Transfer encoder ownership to finetuning so prior encoder instances can be released
  before subsequent iterations or out-of-memory retries.
- Release encoder models after alignment instead of retaining them in argument caches.
- Avoid pickling encoder model weights during `datasets.map` preprocessing for
  sequence-classification and text-to-text tasks, and keep mapped
  sequence-classification datasets in memory. This was contributed by @TheAstroByte ✨
- Defer encoder padding to dynamic per-batch collation with aligned
  `pad_to_multiple_of` rounding for verified padding-invariant encoder architectures on
  sequence-classification, token-classification, and text-to-text tasks, keeping static
  padding and unrounded collation as fallback for unverified architectures.
  This was contributed by @TheAstroByte ✨
- A tool-calling prediction whose `tool_calls` value is not a list (such as `null`) now
  counts as an incorrect call instead of raising a `TypeError` that aborted the
  evaluation of the whole dataset. This was contributed by @avalyset ✨
- A LiteLLM response with malformed logprobs now falls back to extracting its label
  from the generated text. Before, unless every response was malformed, it raised
  `Sequences and scores must have the same length` and the whole evaluation iteration
  was skipped. This was contributed by @zuraiz-anjum ✨

### Removed

- Removed the Swedish summarisation dataset SweDN following a copyright takedown
  request concerning its Dagens Nyheter news articles. Use Schibsted-sv instead.

### Fixed

- JSON extraction from generated output, used by token classification, logic puzzles
  and LLM-as-a-judge, now skips brace-delimited text that is not a JSON dictionary
  (such as a placeholder in the reasoning) instead of giving up on the sample.
  This was contributed by @sarankumar1325 ✨
- Keep keyword argument names in the cache keys of `cache_arguments()`, so calls
  such as `f(a=1)` and `f(b=1)` no longer share a cached result.
  This was contributed by @sarankumar1325 ✨

## [v18.6.0] - 2026-12-10

### Added

- Added the unofficial Faroese datasets `foblimp-translation-preference`, `fobcomp`,
  and `foblimp-pairwise-linguistic-acceptability`.
- Refreshed LiteLLM metadata for Gemini 4, Claude Mythos 5.2, DeepSeek V4-Pro,
  Mistral Large/Small 4 and hosted GLM/DeepSeek models, GPT-6 Rosalind, and the
  current Alexandra API models, preserving unpublished metadata as unknown.
- Added resumable benchmarking with typed result identities and optional hooks.
- Added Claude 5.5 and Fable 5.2 release/context metadata and native Bedrock routing.
- Added Bedrock and Bedrock Mantle routing and metadata for OpenAI and Grok models.

### Fixed

- Accept exact sentence counts in English-valued IFEval constraints.
- Write 95% confidence-interval halfwidths under `test_<metric>_ci95_halfwidth`, while
  retaining legacy `_se` result compatibility.
- Count every generation parser/extraction failure, including failures with correct
  fallback predictions.
- Align dataset row metadata with fresh-then-cached prediction and reference order
  during scoring on partial cache hits.
- Support selecting a Hugging Face tokenizer for base LiteLLM endpoints, matching
  vLLM prompt-stripping behaviour; preserve prompts and warn when none is selected.
- Exclude tokenizer-declared special tokens from hallucination-rate accounting.
- Export hallucination rate and bits-per-character metadata with lower-is-better
  direction and correct score ranges.
- Tool-calling accuracy now rejects arguments not present in the reference and checks
  supplied optional argument values.
- Match generated named entities only to complete, contiguous token spans.
- Normalised boundary whitespace in predictions and references for text-to-text tasks.
- Corrected the Faroese named-entity-recognition prompts.
- Corrected approximate normal bootstrap intervals to use the spread of bootstrap scores,
  and preserved asymmetric percentile bounds for rank-score displays.
- Ask for answers in as few words as possible (answer only) across
  reading-comprehension languages instead of imposing a three-word limit.
- Preserve reliable per-sample logprob label predictions when other samples in the
  batch require text-based fallback.
- Download only the configured pipeline file from Hugging Face, avoiding repository
  tree pagination and using the Hub SDK's transient download retries.
- Use pinned ICU multilingual word segmentation for IFEval, retaining an explicitly
  named canonical English compatibility mode.
- Clarify that few-shot length thresholds count characters, not tokenizer tokens.
- Validate logic-puzzle house identities and attribute rows while preserving partial
  cell credit and scoring malformed predictions as incorrect.

## [v18.5.1] - 2026-12-02

### Fixed

- Fix package import and CLI startup when only the ScandEval distribution is installed.

## [v18.5.0] - 2026-12-02

### Added

- Added documented context-length, release-date and reasoning metadata for GPT-6.2 Sol
  and GPT-6.2 Astra, and included both models in OpenAI model discovery.
- Added BLiMP-NL-mini as an unofficial Dutch sentence-level acceptability dataset,
  preserving linguistic phenomenon and paradigm metadata for analysis.
- Added typed System One evaluation for Hugging Face repositories tagged
  `decision-model`, using checkpoint `decision_config.json` format metadata to select
  supported protocols and requiring an explicit `--api-base` endpoint.

### Fixed

- Use double-newline stop tokens for base LiteLLM completions and handle their
  text-completion responses without chat-only assumptions.
- Accept omitted non-required tool-call arguments when BFCL reference values mark
  omission as valid, avoiding false negatives in tool-calling accuracy.
  This was contributed by @chenyangsu ✨
- Release owned inference engines after successful or interrupted benchmarks and
  scoring failures, preserving the original evaluation error and respecting the
  configured error-handling policy during teardown.
- Load standalone contamination-canary metadata using an internal neutral task
  without depending on language-specific benchmark prompts.
- Count logical parameters from Hugging Face model metadata when packed safetensors
  tensors make shard-storage counts lower than the actual model size.
- Retry transient Hugging Face Hub failures when checking model availability, and
  propagate exhausted rate limits and server errors instead of treating models as
  missing.
- Pass the expected served model identity through the public benchmarker configuration.
- Preserve quoted `}{` in the shared JSONL result parser and quoted Unicode line
  separators in its readers, queue input, collector and result synchronization.
  Recovery of concatenated JSON objects remains supported by the shared parser.
  This was contributed by @anishpentyala ✨
- Recover numeric metadata using configured Hub credentials and cache locations,
  rejecting context sentinels and preserving finite integral recorded values.

## [v18.4.0] - 2026-11-06

### Added

- Added the unofficial multiple choice knowledge datasets MKQA-da, MKQA-de, MKQA-en,
  MKQA-es, MKQA-fi, MKQA-fr, MKQA-hu, MKQA-it, MKQA-nl, MKQA-no, MKQA-pl, MKQA-pt and
  MKQA-sv. They are built from the open-domain questions in the
  [MKQA dataset](https://github.com/apple/ml-mkqa), with the correct answer and three
  answers to other questions of the same type as options. This was contributed by
  @avalyset ✨
- Dataset loading now supports pinned Hugging Face revisions, with built-in dataset
  revisions refreshed and validated before version bumps.
- Leaderboard views can now be shared and embedded via URL query parameters: table
  filters (e.g. `?model=...&type=...&parameters=...`), `?highlight=` (outline matching
  rows, repeatable), `?category=` (all, understanding, generative, chat), `?view=`
  (table, model-size, release-date) and `?rows=` (rows per page, default 10). The
  model filter also accepts double-quoted phrases (e.g.
  `"gpt-6.1-sol (zero-shot, val)"`) to match a single result row exactly, and the
  Embed snippet includes the active parameters. The page state always mirrors the
  URL, so removing a parameter (or following a link without it) clears that filter
  or tab, and updating filters keeps the scroll position. This was contributed by
  @SushantGautam ✨

## [v18.3.0] - 2026-10-08

### Added

- Added support to evaluate zero-shot classifiers, aka decision models. This includes
  the Jev API, Laya-based models, Kev-based models and GLiNER2.5-Decide models. For the
  Jev API, the environment variable `TYPESAFE_API_KEY` is required.
- Hallucination rate is now shown as an optional orthogonal percentage in chat
  leaderboards; missing results do not affect eligibility, rank or aggregate score.
- LiteLLM model context-length metadata now covers the documented GPT-5.6/GPT-6/6.1 Sol,
  Gemini 3.1/3.5/3.6/3.7/3.8, Claude 5/Fable/Mythos and 5.5, and Grok 4.5–4.7 IDs.
  Unverified model variants are not assigned these family-specific context lengths.

### Fixed

- Structured classification prompts now convert choices only in the rendered
  choice-instruction field, preserving quoted label text in user-provided inputs.
- Kev multiple-choice classification now accepts repeated option text while retaining
  each choice's distinct letter identity, and derives answer letters and instruction
  labels from the options parsed in each sample.
- Encoder fine-tuning now creates a deterministic validation holdout from the original
  training split for datasets without a configured validation split. The holdout is
  disjoint from training, leaves the published test split unchanged, and is not applied
  to generative evaluations.
- Encoder final scores now always come from the published test split, regardless of
  validation-split configuration; validation remains available for early stopping. This
  was a regression in a previous release.
- Encoder multiple-choice fine-tuning now supports datasets with different numbers of
  answers per question. Batch padding is explicitly masked from training loss and model
  predictions, and BE-WSC and Danish Citizen Tests declare their verified label sets.
  Multiline answer options in datasets such as ALBA-MCQ are parsed without changing the
  questions, labels, or published dataset splits.

## [v18.2.0] - 2026-09-29

### Added

- Added Laya zero-shot classifier support through the `laya` extra and
  `ModelType.ZERO_SHOT_CLASSIFIER`, including bundled and standalone checkpoints,
  `model_id#param` variants, local models, and configured device/cache handling. This
  was contributed by @mathiasesn ✨
- Added the `contamination-detection` task for collecting experimental private
  contamination-canary evidence. It uses a virtual dataset configuration, is included
  automatically in suite, ordinary task, and language runs without `--dataset`, and is
  omitted from targeted dataset selections. Explicit task selection remains supported
  without duplicating the virtual dataset. Existing result identities and evidence
  schema are preserved; there is no bespoke canary flag. The private corpus is fetched
  with EuroEval's packaged, obfuscated dataset credential, and evidence is interpreted
  only during private leaderboard processing.
- Added a `--num-parameters` CLI option and matching `num_parameters` Python argument
  for overriding model parameter counts when they cannot be inferred automatically.
- Added support for DeepSeek-V4.1-Flash via the DeepSeek API
  (`deepseek/deepseek-flash`), including model metadata and the `#no-thinking`,
  `#thinking`, `#low`, `#high` and `#max` parameters to control its thinking mode.
  `#no-thinking` and `#thinking` send `thinking.type: disabled`/`enabled` respectively,
  while `#low`, `#high` and `#max` set DeepSeek's `reasoning_effort` and leave thinking
  on. Since thinking is enabled by default, the bare model ID is treated as a reasoning
  model. The `deepseek/` prefix is required, so that open-weight deployments of DeepSeek
  models (e.g. via vLLM, Ollama or OpenRouter) are not treated as the DeepSeek API and
  thus don't get its DeepSeek-API-specific parameter shaping. This was contributed by
  @mathiasesn ✨

### Changed

- DeepSeek API model IDs now use the `deepseek/` provider prefix without being
  rewritten for custom API endpoints, and all such models link to DeepSeek's pricing
  documentation on generated leaderboards.
- Generative benchmarking now defaults to automatic shot selection: local
  instruction-tuned and reasoning models run zero-shot and few-shot evaluations, base
  models run few-shot, and API-backed models run zero-shot. The explicit `--few-shot`
  and `--zero-shot` flags remain available as single-mode overrides.
- Known parameter adjustments are now applied before and after the internal
  test request in the LiteLLM module, so a new dataset no longer re-triggers
  known errors and the returned kwargs are always consistent. This was contributed by
  @mathiasesn ✨

### Fixed

- Fixed generative classification prompts across LiteLLM and vLLM to put mapped JSON
  objects in the existing localised choice sentence, use scalar `label` objects for
  base-model few-shot answers, and preserve label logprob scoring for overlapping and
  Unicode labels (#2197). Variable-choice multiple-choice classifications also receive
  JSON prompts and open string schemas when the dataset has no fixed label list (#2201).
- Benchmark results for `convaiinnovations/laya-multilingual` and
  `convaiinnovations/laya` now include their verified licensing, openness and
  pretrained-backbone metadata in both ordinary and contamination-canary evaluations.
- LiteLLM contamination-canary collection now probes API capabilities with one request,
  preserves the six-token output bound across token-limit fallbacks and reused-model
  parameter adjustments, and reports collection status and failure reasons without
  aborting ordinary benchmarks.
- Encoder contamination-canary runs now emit the required not-applicable evidence
  without loading the virtual text-to-text task, while preserving model metadata in
  standalone and mixed runs.
- LiteLLM generation now records model-level parameter adjustments learned by the
  error handlers (e.g. "no JSON schema" or "use `max_tokens`") as a set of
  `ParameterAdjustment` capabilities and re-applies them conditionally to the
  freshly built kwargs of every batch and dataset, instead of rebuilding the kwargs
  from scratch and re-triggering the same error. Each adjustment only touches
  parameters that are actually present, so one dataset's
  `max_completion_tokens`/`response_format` never leaks into another after
  `update_dataset_config()`. Service errors and transient messages (such as the
  temporary logprobs quota message) are never persisted. Disabling logprobs no
  longer removes `response_format` from later datasets, and error messages that
  complain about a specific schema or request (e.g. a malformed JSON schema, a
  `maxItems` constraint or empty outputs) are only handled for the current request
  rather than persisted as model-wide capabilities. This was contributed by
  @mathiasesn ✨
- The `NO_TOP_LOGPROBS` parameter adjustment is now applied before the
  `LOGPROBS_MUST_BE_BOOLEAN` one, so that a model with both adjustments no longer
  sends an invalid integer `logprobs` value to the provider on the first application.
  This was contributed by @mathiasesn ✨
- The LiteLLM module now recognises the DeepSeek API's "This response_format type is
  unavailable now" error and falls back from JSON schemas to plain JSON output. This
  was contributed by @mathiasesn ✨
- First-label-token mapping for chat models now isolates label tokens via a
  chat-template diff (with encode-label fallback) instead of scanning the full templated
  conversation. This prevents system-prompt tokens such as ``p`` / ``n`` from being
  mistaken for classification label prefixes (e.g. ``positif`` → ``p``). This was
  contributed by @djstrong ✨
- Suppressed a harmless vLLM Metal tokeniser compatibility warning during startup when
  the optional vLLM tokeniser registry is unavailable.
- vLLM text-only evaluations no longer initialise multimodal processors just to
  resolve a chat template, avoiding spurious Transformers processor validation errors.
- LiteLLM now retries custom OpenAI-compatible APIs that reject `max_tokens` without
  sending the unsupported parameter.
- Classification label-token cleanup now preserves Unicode letters while removing
  tokenizer markers and punctuation at token edges.

## [v18.1.0] - 2026-09-11

### Added

- Datasets from Hugging Face repositories with an `eval.yaml` declaring several
  configurations now expand into one benchmark per task entry, so `--dataset repo`
  evaluates all of them instead of loading a single one, `--dataset repo::split`
  narrows the run down to one split across all configurations, and
  `--dataset repo::config::split` names a single subset. Configurations are no longer
  selected with `--language`, which now conflicts with `--dataset` in the same way
  `--task` does.
- Added model release dates to benchmark result metadata for Hugging Face Hub and API
  models.
- Added release-date metadata for GPT-6 Astra, Claude Fable 5.1, Claude Mythos 5.1,
  and Gemini 3.8 Flash.
- Added the unofficial Belarusian Word-in-Context dataset `bewic`, based on the BeWiC
  dataset from BelarusianGLUE.
- Added the unofficial Belarusian linguistic acceptability dataset `belacola`, based on
  the BelaCoLA dataset from BelarusianGLUE.
- Added five unofficial Slovak datasets derived from SKLEP: SKLEP NLI, SKLEP RTE,
  SK-QuAD, WikiGoldSK and Reviews3.
- Added the unofficial Belarusian BeRTE-WD binary natural language inference dataset.
- Added support for Inspect AI `eval.yaml` files using the `math` scorer, which are
  now loaded as the `math` task with exact-match scoring of the `\boxed{...}` answer.
  Answers are compared as mathematical values, so `\frac{1}{2}` matches `0.5` and `2\pi`
  matches `6.283185307179586`; this evaluates with SymPy, which is declared as a
  dependency but is already installed through torch. Templates from `prompt_template`
  solvers are used as EuroEval instruction prompts.
  An answer boxed as an equation, such as `\boxed{x = 5}`, scores the value it names.
- Added the unofficial Danish knowledge dataset `danish-similarity-outlier`, part of the
  [Danish Semantic Reasoning
  Benchmark](https://github.com/kuhumcst/danish-semantic-reasoning-benchmark), where the
  model has to pick the semantically least similar word from six options. This was
  contributed by @Mr-Neutr0n ✨

### Changed

- Swapped official dataset for Belarusian: `scala-be` → `belacola`.
- Upgraded the vLLM dependency to version 0.27.1 or newer.
- Promoted the unofficial dataset `berte-wd` to official.

### Fixed

- Fixed RobBERT-family question-answering predictions losing the first character of
  word-initial answers because of their tokeniser offset mappings. This was
  contributed by @jaideeppyne ✨
- Restored backwards-compatible `Language(code, name)` construction while retaining
  ISO 639-3 and optional ISO 639-1 language codes.
- Fixed expanded `eval.yaml` task identities so entries without declared splits,
  mixed configured and configless entries, and duplicate config/split entries remain
  selectable and round-trip through `--dataset`.
- Language-shaped configurations are now recognised independently of EuroEval support,
  so unsupported language entries are skipped rather than attributed to repository
  languages.
- Fixed subset selectors being silently discarded when a dataset had only an
  `euroeval_config.py`; subset selection now requires an `eval.yaml`.
- Fixed malformed `eval.yaml` files being rejected without the YAML parse error being
  logged.
- If errors occured during evaluations that required zero-shot or test-set splits, then
  subsequent evaluations would also require that rather than reverting to the default
  few-shot and validation splits. This has been fixed.
- Fixed leaderboard deduplication treating malformed model release dates as valid
  metadata.
- Fixed model release dates being missing for most models: a rate-limited Hub request
  was stored as "no release date" and never asked again, and models without a recorded
  Hugging Face URL were looked up as API models, which do not know them.
- Fixed Hugging Face Router model IDs being rewritten with an unwanted `openai/` prefix
  when using a custom API base.
- Fixed an infinite loop in token-classification few-shot example selection when the
  training split runs out of entity-bearing examples before `num_few_shots` is reached,
  including when the labels contain case variants of the same entity (e.g. `b-per` and
  `B-PER`).
- Fixed `#no-thinking` LiteLLM evaluations when providers reject a zero thinking budget
  and require an explicit `thinking.type` of `disabled`.
- An unsupported language code in the language metadata of a Hugging Face dataset
  repository, such as `zh`, no longer blocks the rest of its `eval.yaml` from loading.
- The logical-reasoning task is now restricted to instruction-tuned and
  reasoning models, excluding base models.
- Combining `--dataset` with `--task` or `--language` now results in a CLI usage error
  rather than an unhandled `ValueError` traceback. The options are mutually exclusive,
  as `--dataset` fully specifies which datasets, configurations and splits to benchmark.
- Math scoring now safely bounds chained assignments and handles decimal overflow in
  adversarial predictions.

## [v18.0.0] - 2026-08-14

### Added

- Added support for evaluating encoder models on multiple-choice tasks using the native
  `AutoModelForMultipleChoice` head (with `DataCollatorForMultipleChoice`). Encoder
  models are now enabled on knowledge, multiple-choice-reading-comprehension,
  common-sense-reasoning, european-values, multiple-choice-stereotype-bias, and
  multiple-choice tasks. This was contributed by @pariidanDKE ✨
- Added the unofficial Faroese knowledge dataset `faroese-semantic-relations`, from the
  paper "Of Words and Meaning: A Grammatical and Semantic Benchmark for Faroese LLM
  Understanding", where the model has to pick the antonym of a given Faroese word from
  six options. This was contributed by @Biorrith ✨
- Added the unofficial Faroese knowledge dataset `faroese-metaphorical-explanations`,
  from the paper "Of Words and Meaning: A Grammatical and Semantic Benchmark for
  Faroese LLM Understanding", where the model has to pick the correct explanation of a
  Faroese idiom from four options. This was contributed by @Biorrith ✨
- Added a new grammatical error correction (GEC) task, where the model is given a
  sentence containing grammatical errors and has to generate a corrected version of it,
  evaluated with exact match. A corresponding exact match metric fitting the
  text-to-text task group was added.
- Added the unofficial Faroese grammatical error correction dataset
  `faroese-grammatical-correctness`, from the paper "Of Words and Meaning: A
  Grammatical and Semantic Benchmark for Faroese LLM Understanding", consisting of
  minimal pairs of ungrammatical and corrected sentences compiled from high school
  essays.
- Added the knowledge datasets `eu-mmlu-cs`, `eu-mmlu-de`, `eu-mmlu-el`, `eu-mmlu-fr`,
  `eu-mmlu-hr`, `eu-mmlu-hu`, `eu-mmlu-it`, `eu-mmlu-lt`, `eu-mmlu-nl`, `eu-mmlu-pl`,
  `eu-mmlu-pt`, `eu-mmlu-ro`, `eu-mmlu-sk` and `eu-mmlu-sl`, based on the
  [EU-MMLU dataset](https://huggingface.co/datasets/EC-DGT-AI/EU-MMLU). Unlike the
  existing `mmlu-*` and `global-mmlu-*` datasets, these were translated by professional
  translators at the European Commission's Directorate-General for Translation and by
  students from the European Master's in Translation network, rather than by machine
  translation. They are marked as `unofficial` for now. This was added by @Rijgersberg
  ✨
- Added a built-in `dummy` model backend (`--model dummy`) for debugging EuroEval
  setups without downloading or running any real model. For tasks with a fixed set
  of possible answers (e.g. classification, multiple-choice), it predicts a uniform
  probability across all of them, for named entity recognition it predicts no
  entities, for everything else it returns a generic placeholder answer. Either way,
  failures point to dataset/task code rather than the model or inference framework. This
  was added by @viggo-gascou ✨
- Added full support for hallucination detection for all languages now, and now marked
  as official.
- Added the unofficial Greek open-ended QA dataset `culturaqa`, based on
  [IMISLab/CulturaQA](https://huggingface.co/datasets/IMISLab/CulturaQA), using
  translation-style text-to-text metrics with original split boundaries preserved and
  split sizes 1,024 / 200 / 500.
- Added bidirectional WMT24++ translation datasets for 25 non-English languages
  (Bulgarian, Catalan, Croatian, Czech, Danish, Dutch, Estonian, Finnish, French,
  German, Greek, Hungarian, Icelandic, Italian, Latvian, Lithuanian, Norwegian, Polish,
  Portuguese, Romanian, Serbian, Slovak, Slovene, Swedish, Ukrainian). Each language now
  has both `wmt24pp-en-{code}` and `wmt24pp-{code}-en` datasets: English-to-local
  datasets are official, while local-to-English datasets are unofficial.
- Added bidirectional FLORES+ translation datasets for all official languages, built
  from the multi-way parallel professional-translation benchmark
  [openlanguagedata/flores_plus](https://huggingface.co/datasets/openlanguagedata/flores_plus).
  Each language has both `flores-en-{code}` and `flores-{code}-en` datasets, with the
  train/validation splits drawn from the FLORES+ `dev` split and the test split from
  `devtest` (128 / 256 / up to 1,024 samples). The English-to-local datasets are
  official, while the local-to-English datasets are unofficial. This applies to both the
  six languages not covered by WMT24++ and the 25 WMT24++ languages.
- Added translation prompt templates for Belarusian, Faroese and Luxembourgish as source
  languages, so that all official languages now have translation prompt templates.
- Added a transliteration engine (`euroeval.transliteration`) and a `multiple_scripts`
  boolean on the `Language` object. When a translation dataset targets a language written
  in multiple scripts (e.g. Serbian, written in both Cyrillic and Latin), the ChrF
  metrics now transliterate both predictions and references to a single canonical script
  before scoring, so a correct translation is no longer penalised for choosing a valid
  script that differs from the reference's. This uses the `cyrtranslit` package and
  currently covers Serbian and Bosnian.
- Added zebra-puzzle logical-reasoning datasets (`zebra-puzzles-easy-*` and
  `zebra-puzzles-hard-*`) for Basque, Western Frisian, Irish, Macedonian, Russian and
  Scots.

### Changed

- Renamed the previous LLM-as-a-judge `open-ended-qa` task to `reference-free-qa`, and
  added a new reference-based `open-ended-qa` task using translation-style text-to-text
  metrics.
- Bumped minimum `transformers` version to 5.14.0 (required for XLMRoberta/Camembert
  `ForMultipleChoice` heads; see huggingface/transformers#47147).
- Swapped official datasets for four languages (all performed by the
  `swap_leaderboard_dataset.py` script, which now automatically updates this changelog):
  - Croatian: `mmlu-hr` → `include-hr`
  - Danish: `danwic`
  - Dutch:
    - `scala-nl` → `dutch-cola`
    - `mmlu-nl` → `include-nl`, `multiloko-nl`
    - `hellaswag-nl` → `winogrande-nl`
  - Faroese:
    - `faroese-semantic-relations`
    - `faroese-metaphorical-explanations`
    - `faroese-grammatical-correctness`
  - Finnish:
    - `hellaswag-fi` → `winogrande-fi`
    - `include-fi`
  - French: `mmlu-fr` → `include-fr`, `multiloko-fr`
  - German:
    - `hellaswag-de` → `winogrande-de`
    - `mmlu-de` → `include-de`, `multiloko-de`
  - Greek:
    - `global-mmlu-el` → `greek-mmlu`
    - `culturaqa`
  - Hungarian: `mmlu-hu` → `include-hu`
  - Icelandic: `scala-is` → `ice-ec`
  - Italian:
    - `hellaswag-it` → `winogrande-it`
    - `mmlu-it` → `include-it`, `multiloko-it`
  - Lithuanian: `include-lt`
  - Portuguese:
    - `mmlu-pt` → `alba-mcq-pt`, `cultura-viva-pt`
    - `goldenswag-pt` → `winogrande-pt`
  - Serbian: `mmlu-sr` → `include-sr`
  - Spanish:
    - `hellaswag-es` → `winogrande-es`
    - `mmlu-es` → `include-es`, `multiloko-es`
  - Swedish:
    - `hellaswag-sv` → `winogrande-sv`
    - `mmlu-sv` → `skolprov`, `swedish-facts`
  - Ukrainian: `global-mmlu-uk` → `include-uk`

### Removed

- Removed the language-identification penalty from the ChrF metrics, along with the
  `lingua-language-detector` dependency and the `metrics.language_detection` module. The
  penalty was a holdover from when translation was scored with BERTScore
  (embedding-based, so it could reward correct content written in the wrong language);
  with character-based ChrF a wrong-language output already scores low on its own. In
  practice the penalty was wrongly zeroing large fractions of correct references (e.g.
  ~58% of gold Croatian and ~24% of gold English), depressing valid scores far more than
  it caught genuine errors.

### Fixed

- Fixed the prompt script for Serbian datasets whose content is written in Cyrillic. The
  `include-sr` knowledge dataset now uses a Cyrillic prompt (overriding the shared Latin
  knowledge template still used by the Latin-script `mmlu-sr`, `mms-sr` and
  `winogrande-sr`), and the Serbian-source translation prompt template is now Cyrillic
  to match the Cyrillic source text of `wmt24pp-sr-en`.
- Fixed `_load_model_from_pretrained` final error message for `KeyError`/`RuntimeError`
  after retry exhaustion. The raised `InvalidModel` now includes the model ID and
  exception repr (e.g. `The model 'EuroBERT/EuroBERT-210m' could not be loaded. The
  error was KeyError('default').`), making it consistent with the `OSError`/`ValueError`
  handling branch.
- Fixed `TypeError` in `setup_model_for_question_answering` when expanding token type
  embeddings from shape (1, ...) to (2, ...) for models like `fresh-xlm-roberta-base`
  that only have a single token type embedding. The bug was caused by passing `tensor=`
  as a keyword argument to `torch.rand_like`, which expects `input` as its first
  positional argument.
- Fixed loading of Mixture-of-Experts models whose expert intermediate size is not a
  multiple of 128 after being sharded across multiple GPUs (e.g.
  `JetBrains/Mellum2-12B-A2.5B-Base` on Blackwell GPUs), which previously crashed vLLM
  with a "second dimension of weights must be a multiple of 128" error during memory
  profiling. EuroEval now reduces the tensor parallel size up front so the per-GPU
  expert intermediate size stays 128-aligned, as the crash originates in a worker
  subprocess and never surfaces to be retried reactively.
- Fixed a model ID error for hallucination detection models.
- Fixed detection of models that report `temperature` as an unsupported parameter via a
  `does not support parameters: [...'temperature'...]` error message. Such models now
  have `temperature` removed and are retried, consistent with the existing handling of
  `stop`, `logprobs` and `top_logprobs`.
- Fixed `ValueError` in `prepare_train_examples` when the CLS token ID is not present
  in tokenised input IDs for certain tokenisers (e.g. Qwen3 embedding models,
  codefuse-ai/F2LLM-v2-0.6B). Falls back to position 0 with a debug log message.
- Fixed debug cache filename collision when running evaluations with different model
  parameters (e.g. `#thinking` vs `#no-thinking`). The cache file now includes the
  parameter in the filename, preventing incorrect cache reuse when using the `--debug`
  flag.
- vLLM model loading now automatically falls back to single-GPU tensor parallelism when
  loading models whose attention head count is not divisible by the default tensor
  parallel size. This fixes evaluation failures for models like SmolLM series (9/15
  heads) on multi-GPU setups, which previously raised errors like "Total number of
  attention heads (X) must be divisible by tensor parallel size (Y)".
- Fixed vLLM RoPE config compatibility for OLMo-3 models across both legacy
  top-level `rope_theta`/`rope_scaling` fields and the nested `rope_parameters`
  format introduced in transformers 5.x. Legacy fields are transcribed into the
  nested structure for an explicit allowlist of confirmed model families, and
  nested `full_attention` contents are flattened with top-level `rope_theta`
  for vLLM compatibility while already-flat `rope_parameters` are preserved.
- Fixed startup verbosity to correctly respect the effective debug value (method
  argument if provided, otherwise initializer default), ensuring the `--verbose` hint
  is suppressed when debug mode is active via either path.

## [v17.7.0] - 2026-07-22

### Added

- Added the unofficial European Portuguese ALBA-MCQ, PT Exams, CulturaVivaPT,
  SAUDADE-PT, and PT-PT Completions datasets. This was contributed by @duarteocarmo ✨
- Evaluation hallucination detection task, reporting a hallucination rate
  (hallucinated_tokens/total_tokens). This includes RAGTruth-based datasets for 30
  European languages (Danish, Albanian, Belarusian, Bosnian, Bulgarian, Catalan,
  Croatian, Czech, Dutch, Estonian, Faroese, Finnish, French, German, Greek, Hungarian,
  Icelandic, Italian, Latvian, Lithuanian, Norwegian, Polish, Portuguese, Romanian,
  Serbian, Slovak, Slovene, Spanish, Swedish, Ukrainian). All are marked `unofficial` as
  the published Hugging Face versions are placeholder test-split-only snapshots awaiting
  full regeneration. This was contributed by @FrejaThoresen ✨
- Added the new MultiIFEval instruction-following datasets, translated and adapted from
  the English IFEval dataset, changing several of the constraints to accomodate
  non-English languages. This was in part contributed by @avalyset ✨
- Added support for Luxembourgish 🇱🇺! This includes the ltzGLUE benchmark datasets for
  headline classification, intent detection, linguistic acceptability (binary and
  multi-class), named entity recognition, textual entailment, sentiment analysis, and
  topic classification. The MultiWikiQA-lb reading comprehension dataset is also
  included.
- Added the `alx/` provider, being the Danish [ALX
  Platform](https://platform.alexandra.dk/).
- Added Faroese prompt templates for multiple-choice tasks, enabling Faroese datasets
  for all tasks in the multiple-choice classification task group (knowledge,
  common-sense reasoning, and more).

### Changed

- Made the Danish linguistic acceptability dataset DaLA the new official such one, over
  the previous ScaLA-da, which has now been demoted to unofficial.
- The DaLA dataset source was moved from `giannor/dala` to `EuroEval/dala` for
  stability.
- Made the Albanian knowledge dataset INCLUDE-sq the new official such one, over the
  previous Global-MMLU-lite-sq , which has now been demoted to unofficial.

### Fixed

- vLLM model loading now unconditionally disables FlashInfer autotuning by passing
  `enable_flashinfer_autotune=False` to `vllm.LLM`. This avoids CUDA kernel compilation
  overhead during model initialisation.
- vLLM's own caches (compiled graphs and the model-info registry) are now stored under
  the euroeval cache directory (`<cache_dir>/vllm`) alongside the downloaded weights,
  instead of the shared `~/.cache/vllm`. This avoids `PermissionError`s on shared
  machines where the default location can be owned by another user. Set an explicit
  `VLLM_CACHE_ROOT` to override.
- Fixed race condition in cache cleanup where `rmtree` would fail with
  `FileNotFoundError` when checkpoint directories were removed concurrently during model
  benchmarking. Now uses `ignore_errors=True` to handle concurrent deletions gracefully.
- Fixed structured output error for the LOGIC task (zebra puzzle datasets). The vLLM
  backend now dynamically creates a Pydantic schema from the dataset structure, enabling
  evaluation of logical reasoning datasets with vLLM models.
- The HF, vLLM and fresh model tokeniser loaders no longer pass `verbose=False` to
  `AutoTokenizer.from_pretrained`, since the `MistralCommonBackend` rejects this
  argument. The vLLM mistral tokeniser fallback is now gated on model identity (model ID
  and/or model config) rather than the error string, which previously matched the
  `MistralCommonBackend` message for unrelated models.

## [v17.6.0] - 2026-06-30

### Added

- Added `download()` method to `PipelineMetric` class
  - Enables offline mode for metrics that use scikit-learn pipelines (e.g., European
    Values metric)
  - Follows the same pattern as `HuggingFaceMetric` by eagerly downloading and caching
    the pipeline
- Added the Danish zebra puzzle dataset
  [zebra_puzzles](https://huggingface.co/datasets/alexandrainst/zebra_puzzles). The
  split is given by 128 / 1,024 samples for train / test, respectively. It is marked as
  `unofficial` for now. This was contributed by @sofiehb ✨

### Fixed

- The (unofficial) MultiLoko datasets had an error in their dataset configs, as they do
  not have a validation split. The configs have now been fixed.
- Fixed the parameter count derived from safetensors metadata when a model has multiple
  dtype entries. The `parameter_count` dict maps each dtype to the number of parameters
  stored in that dtype, so the total is the sum across entries — previously only the
  largest entry was used, undercounting models with weights split across multiple
  dtypes.
- Fixed the finetuning NaN-retry not actually switching to fp32. When NaN values were
  detected under mixed precision, the retry disabled autocast but reloaded the model
  via `get_dtype`, which is hardware-driven and kept returning bf16/fp16 on CUDA — so
  the weights stayed in the same NaN-producing dtype and the retry was a no-op (notably
  for embedding-finetuned encoders like `intfloat/multilingual-e5-large-instruct`,
  whose CUDA fused-attention backward NaNs in bf16). The retry now threads a
  `dtype_override` down to model loading so the weights are genuinely reloaded in fp32.

## [v17.5.0] - 2026-06-19

### Added

- Added `--use-bits-per-character`/`-bpc` flag for base decoder models to enable
  bits-per-character (BPC) scoring on all tasks. For multiple-choice tasks, this uses a
  cloze formulation with question + full answer text. BPC runs are excluded from
  official leaderboards. Only the vLLM backend supports BPC; HF encoder and LiteLLM
  backends raise `InvalidModel`, as do instruction-tuned models in vLLM. Thanks to
  @tvosch for the contribution!
- Added metadata for GPT-5.5, Claude Opus 4.8 and Claude Sonnet 4.6.
- Added the `google-cloud-aiplatform` dependency, as it's required to run
  Gemini-3.1-pro.

### Fixed

- vLLM device out-of-memory errors during generation (common on shared-memory devices
  such as Apple Metal, where the default GPU memory utilization leaves no room for
  per-step allocations) are now caught and reported with clear guidance to re-run with a
  lower `--gpu-memory-utilization`, instead of an opaque crash.
- Fixed vLLM benchmarking crashing or hanging on non-CUDA platforms (e.g. Apple Metal).
  The multiprocessing executor was forced even for a single non-CUDA device, and its
  worker rejected the `mps` device; single non-CUDA devices now use vLLM's in-process
  executor. Additionally, vLLM's engine-core gloo rendezvous defaulted to the host's
  primary IP, which is often unreachable from the host on macOS and hung indefinitely,
  so `VLLM_HOST_IP` is now pinned to loopback for these devices (unless explicitly set).
- Fixed a single failing iteration aborting an entire evaluation. When a model refuses
  to answer in a way that produces no valid label (e.g. on the European Values task,
  which doesn't allow invalid model outputs), that iteration is now skipped and the
  scores of the remaining successful iterations are reported. The evaluation only fails
  if every iteration fails.
- Fixed vLLM benchmarking crashing on models whose context window is too small to fit
  both the prompt and the dataset's full generation budget (e.g. a 2,048-token model on
  IFEval, which reserves 2,048 generation tokens). Previously the prompt budget
  collapsed to a single token and truncation raised "Truncation of prompts failed". The
  generation budget is now shrunk (down to half the context) so the prompt retains room,
  and zero-shot instruction-tuned prompts that still don't fit are hard-truncated as a
  last resort instead of failing the benchmark.
- Fixed `BenchmarkResult.append_to_results` writing records with a leading newline and
  no trailing newline, which left results files without a final newline and could glue
  two records onto a single line. Records are now written self-terminated, with a
  separating newline added first if the existing file doesn't already end in one.
- Added `download()` method to `PipelineMetric` class
  - Enables offline mode for metrics that use scikit-learn pipelines (e.g., European
    Values metric)
  - Follows the same pattern as `HuggingFaceMetric` by eagerly downloading and
      caching the pipeline
- Fixed `BenchmarkResult.from_dict()` failing to parse legacy results from Hugging Face
  bucket where `results.raw` contained nested dicts (e.g. `{"test": [{"mcc": 0.5}]}`)
  instead of flattened format (`{"test_mcc": 0.5}`)
- Fixed offline benchmarking on air-gapped systems (e.g. supercomputers):
  - `get_hf_token` now catches `httpx.ConnectError` to gracefully degrade when token
    validation fails offline
  - `load_hf_model_config` returns a minimal config when files aren't fully cached
    instead of raising `InvalidModel`
  - `snapshot_download` now checks for existing cached weights before downloading,
    avoiding redundant downloads in `--download-only` mode
- Fixed `resolve_model_path` to prefer actual commit snapshots over stale `model_files`
  symlink directories, preventing broken symlink errors when cache has multiple
  snapshots
- Fixed orthogonal benchmark failures (e.g. `european-values`) being counted as
  "errored" instead of "skipped" in the summary
- Fixed an error with GPT-5.5 regarding it's requirement to use temperature 1.0. The
  error was due to OpenAI having changed their error messages.
- Fixed an error with Claude Opus 4.8 as it disallows changing the temperature argument.
  The error was due to Anthropic having changed their error messages.

### Security

- Raised the minimum `litellm` version to 1.83.7 due to a vulnerability.
- Raised the minimum `ray` version to 2.55.0 due to a vulnerability.

## [v17.4.0] - 2026-06-12

### Changed

- Raised the minimum `transformers` version from 5.5.0 to 5.10.1, to support the latest
  model architectures and tokenisers.

### Fixed

- Fixed a bug where evaluating on AngryTweets sentiment classification raised
  `Sequences and scores must have the same length` when the model returned no choices
  for some samples. The `_create_model_output` method now appends an empty score list
  alongside the empty sequence to keep both lists in sync.
- Fixed deprecation warnings from `transformers` v5.2+:
  - Replaced deprecated `warmup_ratio` with dynamic `warmup_steps` calculation (1% of
    `max_steps`, minimum 1 step).
  - Replaced `self.tokenizer` with `self.processing_class` in `QuestionAnsweringTrainer`
    to match the renamed attribute in the `Trainer` base class.
- Fixed validation errors when loading legacy benchmark results missing required fields
  (`task`, `languages`, `results`, `num_model_parameters`, `max_sequence_length`,
  `vocabulary_size`). These fields are now populated with sensible defaults when absent.
- Fixed validation error when loading benchmark results with `languages` field stored as
  a JSON-encoded string (e.g. `'"bg"'` instead of `["bg"]`). This occurred when mixing
  EEE format results with legacy format results.
- Fixed model loading failures (e.g., shape mismatches, CUDA errors) incorrectly being
  counted as "skipped" benchmarks instead of "errored". The queue processor now
  correctly detects these as failures and applies the `evaluation-failed` label to
  GitHub issues.
- Fixed tokenizer loading failures for XLM-RoBERTa variant models (e.g.
  `EMBEDDIA/litlat-bert`) that raised
  `TypeError: argument 'vocab': 'dict' object cannot be converted to 'Sequence'`. The
  tokenizer loader now falls back to `use_fast=False` when this error occurs.

## [v17.3.0] - 2026-05-31

### Added

- Added the "Dutch Proverbs" dataset. The dataset consists of brief scenarios and two
  possible proverbs for the LLM to select from. The dataset was created manually and
  reviewed by native Dutch speakers. This was contributed by @lswiers ✨

### Changed

- Bumped the minimum vLLM version on Linux from v0.14.1 to v0.22.0, for both Linux and
  MacOS, and updated `vllm-metal` to `v0.2.0-20260531-071330`.
- Now ignores the language detection logging for Norwegian ('no'), since it's covered by
  Norwegian Bokmål ('nb') and Norwegian Nynorsk ('nn').

### Fixed

- Running with `HF_HUB_OFFLINE=1` no longer crashes when loading a local custom dataset
  whose id happens to look like a Hub repo. The Hub existence check now treats an
  offline-mode error as "not reachable, so not present" and lets the caller fall back to
  the local config. This was contributed by @Touzen ✨
- Added an architecture alias remapping `Gemma4TextForCausalLM` to `Gemma4ForCausalLM`
  so that text-only Gemma 4 fine-tunes can be loaded with vLLM versions that only
  register the multimodal class. This was contributed by @lardinator ✨
- Raised the default vLLM worker RPC timeouts (`VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` and
  `VLLM_ENGINE_ITERATION_TIMEOUT_S`) from 300s to 1800s so that large models on slow
  hardware no longer crash mid-evaluation with
  `EngineDeadError: RPC call to sample_tokens timed out`. The engine-dead case is also
  now caught and reported as an `InvalidBenchmark` error instead of an opaque crash.
- Fixed a bug where `load_custom_datasets_module` would attempt to load a module spec
  from the current working directory when an empty path was passed as the custom
  datasets file, emitting a spurious "Could not load the spec for the custom datasets
  file" error. It now requires the path to point at an actual file.

## [v17.2.0] - 2026-04-17

### Changed

- Now overrides vLLM's pinned `transformers<5` dependency with `transformers>=5.5.0`, to
  allow compatibility with the latest models.
- If evaluating a dataset on the Hugging Face Hub with both a YAML config and a Python
  config, we first try the YAML one, and then try the Python one if the YAML one failed.
  Previously the evaluation failed if the YAML config was invalid.

### Fixed

- Fixed a bug when evaluating a generative task that uses logprobs with partial
  completions. The issue was that the first label token mapping wasn't updated
  immediately after the dataset config changed, which has been fixed now.
- Fixed a bug related to evaluating gated datasets on the Hugging Face Hub.
- We now automatically detect if a dataset doesn't have a training split and force
  zero-shot evaluation if so.
- Fixed an issue when the label column of multiple choice datasets contains the full
  choice text, rather than the a/b/c/d labels. We now convert such labels to the single
  letters.
- Updated vLLM from v0.14.1 to v0.18.1 on macOS Apple Silicon, enabling structured
  output support for tasks such as sequence classification and multiple choice.

## [v17.1.0] - 2026-03-24

### Added

- Added the SICK-NL Dutch Entailment Dataset (`sick-nl`). It is marked as unofficial for
  now. This was added by @Rijgersberg ✨
- Allow 'none' reasoning effort with GPT-5\* models.

### Changed

- Language penalization for ChrF metrics used in translation and summarization tasks:
  each per-sentence score is multiplied by a binary language confidence penalty (1.0 if
  the prediction is in the correct language, 0.0 otherwise) before averaging, using the
  new `lingua-language-detector` dependency. For datasets with Danish or Norwegian
  variants (Bokmål/Nynorsk), the confidence scores are summed across all accepted
  languages before applying the threshold.
- `get_correct_language_codes` has been moved from `benchmark_config_factory.py` to
  `languages.py`.

### Fixed

- Fixed a logging bug when evaluating models on the tool calling task.
- vLLM has been upgraded from v0.11.0 to v0.14.1 on macOS arm64, fixing generation
  hanging indefinitely. `vLLM` and `vllm-metal` are now both installed from their git
  sources rather than PyPI (when on MacOS), as there are no wheels for macOS available
  for `vLLM` and `vllm-metal` PyPI releases lag behind. Note that this means that we no
  longer support macOS x86_64 (Intel Macs).
- Now correctly detects models with the new `any-to-any` HF pipeline tag as generative.

### Security

- Disallow installing LiteLLM versions 1.82.7 and 1.82.8, as these were victims of a
  [credential exploit](https://github.com/BerriAI/litellm/issues/24512).

## [v17.0.0] - 2026-03-16

### Added

- Benchmark results written to `euroeval_benchmark_results.jsonl` now conform to the
  [Every Eval Ever (EEE) JSON schema v0.2.1](https://github.com/evaleval/every_eval_ever/blob/main/eval.schema.json).
  The new format structures results into standardised sections (`source_metadata`,
  `model_info`, `eval_library`, `evaluation_results`) and supports lossless round-trips
  via `BenchmarkResult.from_dict()`.
- - Added the new grammatical error detection task and the Germanic Verb Placement Error
    Detection datasets for Danish (`gerlangmod-da`), Dutch (`gerlangmod-nl`), Faroese
    (`gerlangmod-fo`), German (`gerlangmod-de`), Icelandic (`gerlangmod-is`), Norwegian
    Bokmål (`gerlangmod-nb`), Norwegian Nynorsk (`gerlangmod-nn`), and Swedish
    (`gerlangmod-sv`), based on the [GerLangMod](https://github.com/noahmanu/gerlangmod)
    collection. All datasets are marked as unofficial for now.
- Added the Italian Word-in-Context dataset WiC-ITA, from
  [Evalita 2023](https://www.evalita.it/campaigns/evalita-2023/). The train and
  validation splits (1,024 / 256 samples) are sampled from the original training split,
  stratified on label, and the test split (1,000 samples) is the concatenation of the
  original development and test splits. It is marked as `unofficial` for now.
- Added the English Word in Context dataset [WiC](https://aclanthology.org/N19-1128/),
  based on the SuperGLUE benchmark. The split is given by 1,024 / 256 / 638 samples for
  train / val / test, respectively. The train and val splits are stratified subsets of
  the original SuperGLUE training split, and the test split is the original SuperGLUE
  validation split. It is marked as `unofficial` for now.
- Added the Danish metaphor interpretation dataset DAMETA, part of the
  [Danish Semantic Reasoning Benchmark](https://github.com/kuhumcst/danish-semantic-reasoning-benchmark).
  The split is given by 64 / 128 / 723 samples for train / val / test, respectively. It
  is marked as `unofficial` for now.
- Added the Icelandic standardised tests datasets icelandic-lang-tests and
  icelandic-math-tests, based on old Icelandic primary school standardised tests
  (2013–2017) from mms.is, covering Icelandic language and mathematics, respectively.
  Both are marked as `unofficial` for now.
- Added support for the Aya thinking tokens `<|START_THINKING|>` and `<|END_THINKING|>`.
- If a LiteLLM model uses `reasoning_content` then we automatically mark it as a
  reasoning model. This is for instance useful when using a custom vLLM inference server
  with `--reasoning-parser` set.

### Changed

- The DanWiC dataset previously only contained the polysemous samples. We now include
  both the monosemous samples and the polysemous samples, resulting in 1,024 / 256 / 916
  samples for train / val / test, respectively.

### Fixed

- Evaluation on AMD/ROCm hardware (e.g., LUMI) was broken due to two NVIDIA-specific
  checks being applied unconditionally. The `flash_attn` conflict check no longer
  triggers `sys.exit` on ROCm, and the `nvcc` presence check is now skipped on ROCm
  hardware since AMD uses HIP tooling instead.
- Fixed a `ValueError` when evaluating models like Qwen3.5 whose tokeniser returns a
  `BatchEncoding` from `apply_chat_template(..., tokenise=True)`. The
  `get_first_label_token_mapping` function now extracts `input_ids` from the
  `BatchEncoding` before passing it to `convert_ids_to_tokens`.
- Fixed a `TypeError` in the vLLM `generate()` method when a model's tokeniser has
  `bos_token = None` (e.g., `Qwen/Qwen3.5-2B`). The prompt truncation logic for
  instruction-tuned and reasoning models now guards the `str.replace()` call with a
  `None` check.
- Removed the `save_safetensors` argument when initialising `TrainingArguments` in
  `finetuning.py`, as this has been removed from `transformers` and thus causes an error
  if set.

### Removed

- Removed the deprecated `Benchmarker.__call__` function. Use
  `Benchmarker(...).benchmark()` instead.
- Removed the deprecated `DatasetConfig` arguments starting with an underscore, such as
  `_labels`. Use the corresponding argument without the underscore instead, such as
  `labels`.
- Removed the deprecated `--model-language` and `--dataset-language` CLI arguments
  (`model_language` and `dataset_language` in `Benchmarker`). Use the `--language`
  argument instead, or `language` in `Benchmarker` instead.
- Removed the deprecated `--batch-size` argument (`batch_size` in `Benchmarker`). Use
  `--finetuning-batch-size` instead, or `finetuning_batch_size` in `Benchmarker`
  instead.

## [v16.17.0] - 2026-03-09

### Added

- A new tool calling task has been added to the framework, including the English
  Berkeley Function Calling Leaderboard benchmark - benchmark it with the ID `bfcl-v2`.
  This was added by @harderj ✨
- Added the new Danish linguistic acceptability dataset DaLA. It's marked as unofficial
  for now. This was added by @N-essuno ✨
- It is now possible to benchmark datasets on the Hugging Face Hub using the `eval.yaml`
  configuration files, fully compatible with the Inspect AI format.
- Added the Norwegian summarisation datasets NorSumm-nb and NorSumm-nn, based on the
  [NorSumm dataset](https://github.com/SamiaTouileb/NorSumm). The splits are given by 8
  samples for train and the remaining articles for test, with no validation split. Both
  datasets are marked as `unofficial` for now.
- Added the Norwegian dialect classification dataset NorDial. The split is given by 848
  / 106 / 110 samples for train / val / test, respectively. It is marked as `unofficial`
  for now.
- Added the English knowledge dataset MMLU-Pro, marked as unofficial. This is a more
  robust and challenging version of MMLU with 10 answer options per question.
- Added the MultiNRC knowledge dataset for French and Spanish. These are marked as
  `unofficial` for now.
- Added the Greek knowledge dataset GreekMMLU. The split is given by 1,024 / 256 / 2,048
  samples for train / val / test, respectively. It is marked as `unofficial` for now.
- Added the MultiLoKo multilingual local knowledge benchmark datasets for Dutch,
  English, French, German, Italian, Portuguese, Spanish and Swedish. All datasets are
  marked as `unofficial` for now.
- Added the Schibsted front-page title and SEO title datasets, sourced from single
  newsrooms: `vg-front-title` features front-page titles from VG (Norwegian), and
  `svd-seo-title` features SEO titles from Svenska Dagbladet (Swedish). Both datasets
  are marked as `unofficial` for now.
- A new natural language inference task has been added, including the Danish Entailment
  Dataset (ID is `danish-entailment`) and the Danish Lexical Inference Dataset (ID is
  `danish-lexical-inference`). It is marked as unofficial for now.
- Added a new Word-in-Context task, and added the new Danish Word in Context dataset
  DanWiC (ID is `danwic`). It is marked as unofficial for now.
- Added the [INCLUDE](https://huggingface.co/datasets/CohereLabs/include-base-44)
  knowledge dataset for 17 languages: Albanian, Bulgarian, Croatian, Dutch, Estonian,
  Finnish, French, German, Greek, Hungarian, Italian, Lithuanian, Polish, Portuguese,
  Serbian, Spanish, and Ukrainian. All are marked as unofficial for now.
- Added the new Danish Sentiment in Context dataset, part of the
  [Danish Semantic Reasoning Benchmark](https://github.com/kuhumcst/danish-semantic-reasoning-benchmark).
  It measures the sentiment of individual words in context (ID is
  `danish-sentiment-in-context`). It's marked as unofficial for now.
- Failed generative model instances are now tracked and included in
  `euroeval_benchmark_results.jsonl`.
- Added `--max-context-length` and `--vocabulary-size` CLI options (and corresponding
  `max_context_length` and `vocabulary_size` arguments to `Benchmarker`) to allow
  overriding the model metadata values that are inferred automatically from the model.
  This is useful when the model does not have the metadata specified, or has it
  specified incorrectly.
- We now allow preprocessing on-the-fly when creating new dataset configs. This includes
  setting different column names (via the `input_column`, `target_column` and
  `choices_column` arguments), or alternatively any preprocessing function can be added
  via the `preprocessing_func` argument. This is either-or: you cannot set both
  different column names and also specify a custom preprocessing function.

### Changed

- Changed the primary summarisation metric from BERTScore to ChrF3++, as it has better
  correlation with human judgements, and has the upside of being model-agnostic,
  reducing potential biases against low-resource languages.
- Changed the translation metric from BERTScore to ChrF3++, to align with the
  summarisation task and provide consistent evaluation across text-to-text tasks.
- We now default to selecting vLLM's default attention backend for the given model,
  since it now automatically selects the most efficient backend for the given model. It
  is still possible to override this by setting the `--attention-backend` CLI option or
  the `attention_backend` argument to `Benchmarker`.
- We now do not explicitly set the vLLM V1 engine via the `VLLM_USE_V1` environment
  variable, as it is now always set by default.

### Fixed

- Models that predict an out-of-range choice index for a European Values question no
  longer crash the evaluation. The invalid prediction is now logged as a warning and
  defaults to the first valid index instead.
- There was an issue with caching of answers by generative models when evaluating them
  on NER tasks - this has now been fixed. This was fixed by @Rijgersberg ✨
- Evaluating older OpenAI models, such as `gpt-3.5-turbo-1106`, crashed the evaluation
  due to them not supporting structured generation - this is handled gracefully now.
  This was fixed by @Rijgersberg ✨
- The documentation incorrectly stated that the primary metric for the Reading
  Comprehension task is the Exact Match score. This has been corrected to the
  character-level F1-score. This was fixed by @Rijgersberg ✨

## [v16.16.1] - 2026-02-25

### Fixed

- LLM-as-a-judge outputs were not cached correctly - this has now been fixed.

## [v16.16.0] - 2026-02-25

### Added

- We now add all metadata (including ground truth labels, if applicable) to the model
  cache when debug mode is enabled (with `--debug` or `debug=True`). We have added a
  [section in the documentation](https://euroeval.com/python-package/#analysing-the-results)
  on how to use this feature.
- When evaluating community evaluation datasets from the Hugging Face Hub, we now
  require that the user actively set `--trust-remote-code` (or `trust_remote_code=True`
  if running with the `Benchmarker` class). This is to prevent accidental execution of
  malicious code.

### Fixed

- v16.15.0 introduced an error related to the parsing of safetensors metadata from
  adapter models. This has now been fixed.
- LiteLLM's structured output support check was failing for custom API URLs, as it can
  only reliably verify official providers. This check is now skipped for custom
  endpoints, and we assume they support structured outputs. This was added by
  @viggo-gascou ✨
- Fixed issue when evaluating models on custom inference APIs that the model ID would be
  assigned the `openai/openai/` prefix. This should only happen if the model ID starts
  with `openai/`, such as `openai/gpt-oss-20b`, for instance (this is because LiteLLM
  attaches a special meaning to the `openai/` prefix). This has been fixed now.
- When evaluating models on a custom inference API with a task that uses LLM-as-a-judge
  metrics, an error caused the same model to be the judge. We now disallow judges to run
  on custom inference APIs to solve this. Support for running local judges in this sense
  could be supported in the future.

## [v16.15.0] - 2026-02-18

### Added

- Added a new `translation` task. This uses BERTScore and ROUGE-L as metrics, just like
  the `summarization` task. This was added by @oliverkinch ✨
- Added 25 translation datasets from the WMT24++ dataset. These all translate from
  English to the target language. It's added as unofficial for now.
- Now supports the `detectable_format:constrained_response_with_argument` IFEval
  constraint, being the same as `detectable_format:constrained_response` but with a list
  of options to check for, rather than a hardcoded list of English options.

### Fixed

- The `huggingface_hub` safetensors API has changed, so we did not fetch the number of
  model parameters correctly - this has now been fixed.
- For the French, Spanish and Catalan instruction-following datasets, the
  `detectable_format:constrained_response` constraint was not being applied correctly,
  so this has now been fixed.

## [v16.14.0] - 2026-02-13

### Added

- Added new instruction-following task! This was added by @slowwavesleep ✨
- Added instruction-following datasets for English and Estonian. This was added by
  @slowwavesleep ✨
- Added instruction-following datasets for Catalan, Danish, German, Italian, Greek,
  Spanish, Finnish, French, Portuguese, Swedish and Ukrainian.
- Now also logs the number of skipped and errored benchmarks at the end of the
  benchmarking.
- Now logs a suggested dataset/task name if a user specified a dataset/task that is not
  found, but one exists with a similar name.

## [v16.13.0] - 2026-02-06

### Added

- Added support for Belarusian 🇧🇾! This includes the sentiment classification dataset,
  the linguistic acceptability dataset ScaLA-be, the named entity recognition dataset
  WikiANN-be, the reading comprehension dataset MultiWikiQA-be, and the common-sense
  reasoning dataset BE-WSC. This was added by @oliverkinch ✨
- Added support for evaluating Hugging Face dataset repos directly, if they have a
  `euroeval_config.py` file. We plan to allow support for a JSON/YAML config file in the
  future, for simpler datasets.

### Changed

- Replaced all `DatasetConfig` arguments starting with underscores with their
  non-underscored version (e.g., `_labels` -> `labels`), as this caused some confusion
  when defining custom datasets. We still maintain the underscored versions for
  backwards compatibility, but raise a warning when using them.
- Now logs when the model inference service is temporarily unavailable, even when the
  verbose flag is not set.
- When evaluating local models, we now automatically add the "/v1" suffix to the API
  base URL if not present and required by the API.

### Fixed

- Now allows all attention backends compatible with vLLM to be used, through the
  `--attention-backend` CLI option. This was already possible through the Python API,
  but was artificially restricted in the CLI.
- When intialising a custom `Task` object, we now default the `default_labels` argument
  to an empty list.

### Deprecated

- All underscored versions of `DatasetConfig` arguments are deprecated. Please use their
  non-underscored version instead.

## [v16.12.0] - 2026-02-02

### Added

- Added the bias detection task (`multiple-choice-stereotype-bias`) along with the Dutch
  dataset MBBQ-NL. This was added by @caldaibis ✨
- Added support for vLLM Metal, so that generative models can now be evaluated on Apple
  Silicon. Note that this currently does not support structured generation, which means
  that classification and named entity recognitions tasks unfortunately won't work yet.
  This is due to
  [this xgrammar issue](https://github.com/vllm-project/vllm/issues/31901).

### Changed

- Replaced deprecated `VLLM_ATTENTION_BACKEND` environment variable with vLLM's
  `AttentionConfig` API. Added `--attention-backend` CLI option to configure the
  attention backend. Defaults to FLASHINFER. This was added by @SwekeR-463 ✨
- Now requires Python >=3.12, as Python 3.11 does not support some dependencies.
- We now up the vLLM maximum context length for reasoning models, from 8,192 to 16,384,
  to accommodate for reasoning tokens for some datasets that have long documents.
- We opened up the pinned vLLM version now, now set to version `>=0.14.1`.
- Made changes to the codebase that makes it compatible with Transformers 5.0, for when
  vLLM starts supporting it.

### Fixed

- Fixed an issue where a model was incorrectly classified as an encoder model if it had
  no pipeline tag on the Hugging Face Hub and it relied on a custom implementation that
  isn't integrated into the `transformers` library.
- Fixed an issue when a model config had no `pad_token_id` and/or `eos_token_id`.
- There was an error when evaluating local adapter models, which has been fixed now.
- Now ensures that the vLLM argument `max_num_batched_tokens` is at least as large as
  the maximum context length of the model, which gave errors with models that had a
  maximum context length of less than 8,192.

## [v16.11.0] - 2026-01-21

### Added

- Added model metadata for GPT 5.2.
- Added better support for unofficial inference providers, allowing model prefixes even
  if they're not in LiteLLM's official list of providers. Currently this only works with
  the "ordbogen/" prefix for models available on ordbogen.dk.

### Changed

- LLM-as-a-Judge metrics now support batch scoring across multiple judge outputs.
- When evaluating datasets with no validation split, we now set the `validation_split`
  in the resulting JSONL file to `null` rather than `True`, to avoid confusion.
  Likewise, if a task requires zero-shot evaluation, we set `few_shot` to null rather
  than a Boolean value.
- When evaluating a reasoning model on a sequence classification task, if the model
  outputs an answer that starts with one of candidate labels, we now use that label as
  the predicted label. Previously, we would have conducted a word edit distance search
  to find the closest candidate label, which was almost always correct, but not in all
  cases.

### Fixed

- Quantized models in vLLM now have their dtype inferred automatically, removing
  explicit dtype casting based on GPU compute capability. This was contributed by
  @tvosch ✨
- Evaluation of local vLLM models when no internet connection was available did not work
  correctly; this has been fixed now. This was contributed by @Touzen ✨
- More robust detection and handling of errors related to too long inputs for vLLM
  models.
- Some API models need the `logprobs` argument to be a Boolean rather than an integer.
  This has been fixed now.
- Better handling of rate limits when evaluating API models, by backing off more
  aggressively when hitting rate limits.
- Now truncates prompts for instruction-following models in a smarter way, by removing
  few-shot examples one by one until the prompt is short enough, rather than just
  truncating the prompt to the maximum length. This only affects models whose maximum
  model length is quite small (roughly 5,000 tokens or less).

## [v16.10.1] - 2026-01-02

### Changed

- Now set the `duidelijke-taal` dataset as official for Dutch simplification, as it is
  now included on the leaderboards now. It will thus automatically be run when
  evaluating any generative model in Dutch.

### Fixed

- Nynorsk datasets were incorrectly not included when evaluating models in Norwegian.
  This has been fixed now.

## [v16.10.0] - 2025-12-30

### Added

- Added support for Albanian 🇦🇱! This includes the sentiment classification dataset
  MMS-sq, the linguistic acceptability dataset ScaLA-sq, the named entity recognition
  dataset WikiANN-sq, the reading comprehension dataset MultiWikiQA-sq, the
  summarisation dataset LR-Sum-sq, the knowledge dataset Global-MMLU-Lite-sq, and the
  common-sense reasoning dataset Winogrande-sq. This was contributed by @oliverkinch ✨
- Added the Dutch common sense reasoning dataset COPA-NL, which is part of the Dutch
  [DUMB benchmark](https://github.com/wietsedv/dumb). This was contributed by @tvosch ✨
- Added new task for simplification and Dutch simplification dataset
  [Duidelijke Taal](http://hdl.handle.net/10032/tm-a2-y8). dataset. This was contributed
  by @simonevanbruggen ✨
- Added multi-node support with Ray as a backend in this case. This was contributed by
  @tvosch ✨
- Added metadata for the Gemini-3 models.

### Fixed

- Fixed an issue with evaluations of LiteLLM models where asyncio event loops weren't
  closed properly, leading to a buildup of file descriptors and eventually a "too many
  open files" error.

## [v16.9.0] - 2025-12-16

### Added

- Added the Swedish factual knowledge dataset SwedishFacts, which is based on the
  [liu-nlp/swedish-facts-v1](https://huggingface.co/datasets/liu-nlp/swedish-facts-v1)
  dataset. This was contributed by @oliverkinch ✨

### Changed

- When benchmarking generative models, we now use their generation parameters as
  specified in the `generation_config.json` file in the model repository on the Hugging
  Face Hub, if it exists. We log this to the user if verbose mode is enabled.

### Fixed

- When a model has registered the number of parameters wrongly within their safetensors
  files, we collect all the potential parameter counts from the safetensors file and
  pick the largest one.
- We now pinned vLLM to v0.11.0, as all future versions (up to and including v0.12.0)
  have breaking changes regarding loading of Mistral models. We aim to unpin this when a
  new vLLM version fixes this.
- Removed mentions of `hf_transfer` and the associated environment variable
  `HF_HUB_ENABLE_HF_TRANSFER`, since this has been removed from the `transformers`
  library now.
- Marked the `PleIAs/Pleias-3b-Preview` as requiring the `TRITON_ATTN` backend over the
  default `FLASHINFER` backend, as the model architecture is currently not supported by
  the default backend.

## [v16.8.0] - 2025-11-25

### Added

- Added support for Romanian 🇷🇴! This includes the sentiment classification dataset
  RoSent, the linguistic acceptability dataset ScaLA-ro, the named entity recognition
  dataset RoNEC, the reading comprehension dataset MultiWikiQA-ro, the summarisation
  dataset SumO-Ro, the knowledge dataset Global-MMLU-ro, and the common-sense reasoning
  dataset Winogrande-ro. This was contributed by @oliverkinch ✨
- Added support for Hungarian 🇭🇺! This includes the sentiment classification dataset
  HuSST, the linguistic acceptability dataset ScaLA-hu, the named entity recognition
  dataset SzegedNER, the reading comprehension dataset MultiWikiQA-hu, the summarisation
  dataset HunSum, the knowledge dataset MMLU-hu, and the common-sense reasoning dataset
  Winogrande-hu. This was contributed by @oliverkinch ✨
- Added support for Catalan! This includes the sentiment classification dataset GuiaCat,
  the linguistic acceptability dataset ScaLA-ca, the named entity recognition dataset
  WikiANN-ca, the reading comprehension dataset MultiWikiQA-ca, the summarisation
  dataset DACSA-ca, the knowledge dataset MMLU-ca, and the common-sense reasoning
  dataset Winogrande-ca. This was contributed by @oliverkinch ✨
- Added Spanish summarisation dataset DACSA-es as an unofficial dataset.
- Added Lithuanian sentiment classification dataset Atsiliepimai to replace the now
  unofficial Lithuanian Emotions dataset. This was contributed by @oliverkinch ✨
- Added new `--custom-datasets-file` (`custom_datasets_file` in the `Benchmarker` API)
  argument, which can be used to specify a custom Python file containing custom dataset
  definitions. It defaults to `custom_datasets.py` in the current working directory.

### Changed

- When evaluating models with the `--debug` flag (`debug=True` in the `Benchmarker`
  API), we now include the full model inputs and outputs in the JSON file stored to the
  current working directory, where we previously only included the model outputs.

### Fixed

- When encountering rate limits for API inference models, we ended up waiting 10 seconds
  for each request, which was unnecessarily long. We now only wait 10 seconds for each
  batch of requests.
- Uses the `FLASH_ATTN` backend with vLLM for Gemma-3-1b and Gemma-3n models now and the
  `TRITON_ATTN` with the other Gemma-3 models, as their architecture is currently not
  supported by the default `FLASHINFER` backend. Note that this can always be changed
  manually with the `VLLM_ATTENTION_BACKEND` environment variable.

## [v16.7.1] - 2025-11-18

### Fixed

- The `--no-progress-bar` argument (`progress_bar=False` in the `Benchmarker` API) was
  not hiding all the progress bars for generative models. This has been fixed now.
- Now respects the revision when loading tokenizers with vLLM models. I.e., if
  evaluating a model `<model_id>@<revision>` then we also load the tokenizer from the
  `<revision>` branch.

## [v16.7.0] - 2025-11-10

### Added

- Added support for Bosnian 🇧🇦! This includes the sentiment classification dataset
  MMS-bs, the named entity recognition dataset WikiANN-bs, the reading comprehension
  dataset MultiWikiQA-bs, and the summarisation dataset LR-Sum-bs. This was contributed
  by @oliverkinch ✨
- Now allows the 'low', 'medium' and 'high' reasoning effort parameters for the GPT-OSS
  models, which can be set by appending `#low`, `#medium` or `#high` to the model ID.

### Changed

- Improved the support for evaluating models on custom inference API servers. This
  includes the following:
  - We now dynamically reduce the number of concurrent connections if we run into issues
    with too many requests.
  - When benchmarking models on custom servers, we now automatically add the LiteLLM
    prefix `openai/` to the model ID if no prefix is given, as LiteLLM requires this.
  - We don't require the API key to be given if the server does not require it.
  - We added a more detailed documentation on how to evaluate models on custom inference
    APIs in the readme.
- Now always truncates prompts to fit within the model's maximum context length when
  evaluating vLLM models. Previously we only did this when catching the associated
  error, but we cannot do this anymore as vLLM only returns generic errors now.
- Marked OpenAI's GPT-OSS models as reasoning models when benchmarking them on a custom
  inference server.

### Fixed

- When evaluating encoder models on reading comprehension datasets, we now also truncate
  the question in case the model's maximum context length is very small.
- Now correctly detects the reasoning tokens of the GPT-OSS models.

### Deprecated

- Deprecated the `--model-language`, `--dataset-language`, and `--batch-size` arguments
  (and the equivalent ones in the `Benchmarker` API). We now only use the `--language`
  argument for languages, and now use `--finetuning-batch-size` for the batch size. We
  chose this renaming of the batch size argument as it is only used during finetuning,
  and this caused confusion when evaluating generative models.

## [v16.6.0] - 2025-11-04

### Added

- Added support for Croatian 🇭🇷! This includes the sentiment classification dataset
  MMS-hr, the linguistic acceptability dataset ScaLA-hr, the named entity recognition
  dataset WikiANN-hr, the reading comprehension dataset MultiWikiQA-hr, the knowledge
  dataset MMLU-hr, and the common-sense reasoning dataset Winogrande-hr. This was
  contributed by @oliverkinch ✨
- Added a system dependency check for `nvcc` in the `VLLMModel.__init__` method to
  ensure the CUDA Toolkit is installed. Raises an error with installation instructions
  if NVCC is not available in the system PATH.

### Changed

- Removed the `--custom-datasets-file` argument, which is now always
  `custom_datasets.py` in the current working directory. This enables us to auto-read
  this file, making it possible to evaluate custom datasets by name only when using the
  `Benchmarker` API.

### Fixed

- Now disabled structured generation for classification tasks if we're disabling
  logprobs, to force evaluation using raw outputs and word edit distance instead.

## [v16.5.0] - 2025-10-28

### Added

- Added better support for evaluating on custom datasets, by allowing `DatasetConfig`
  objects directly in the `Benchmarker.benchmark` method. We also support custom
  datasets with the CLI, by simply defining the desired `DatasetConfig`s in a
  `custom_datasets.py` file (path can be changed with the `--custom-datasets-file`
  argument. In the `DatasetConfig`s we also support loading datasets from CSVs directly,
  with the new `source` argument. This argument can both be the Hugging Face Hub ID of
  the dataset or a dictionary with 'train', 'val' and 'test', and values the paths to
  the CSV files.
- Added support for Slovene 🇸🇮! This includes the sentiment classification dataset
  Sentinews, the linguistic acceptability dataset ScaLA-sl, the named entity recognition
  dataset ssj500k-NER, the reading comprehension dataset MultiWikiQA-sl, the knowledge
  dataset MMLU-sl, and the common-sense reasoning dataset Winogrande-sl. This was
  contributed by @oliverkinch ✨
- Added support for Serbian 🇷🇸! This includes the sentiment classification dataset
  MMS-sr, the linguistic acceptability dataset ScaLA-sr, the named entity recognition
  dataset UNER-sr, the reading comprehension dataset MultiWikiQA-sr, the summarisation
  dataset LR-Sum-sr, the knowledge dataset MMLU-sr, and the common-sense reasoning
  dataset Winogrande-sr. This was contributed by @oliverkinch ✨
- Added support for Bulgarian 🇧🇬! This includes the sentiment classification dataset
  Cinexio, the linguistic acceptability dataset ScaLA-bg, the named entity recognition
  dataset BG-NER-BSNLP, the reading comprehension dataset MultiWikiQA-bg, the knowledge
  dataset Exams-bg, and the common-sense reasoning dataset Winogrande-bg. This was
  contributed by @oliverkinch ✨
- Added support for Greek 🇬🇷! This includes the binary sentiment classification dataset
  Greek-SA, the linguistic acceptability dataset ScaLA-el, the named entity recognition
  dataset elNER, the reading comprehension dataset MultiWikiQA-el, the summarisation
  dataset Greek-Wikipedia, the knowledge dataset Global-MMLU-el, and the common-sense
  reasoning dataset Winogrande-el. This was contributed by @oliverkinch ✨
- Added support for Ukrainian 🇺🇦! This includes the sentiment classification dataset
  Cross-Domain UK Reviews, the linguistic acceptability dataset ScaLA-uk, the named
  entity recognition dataset NER-uk, the reading comprehension dataset MultiWikiQA-uk,
  the summarisation dataset LR-Sum-uk, and the knowledge dataset Global-MMLU-uk. This
  was contributed by @oliverkinch ✨

### Changed

- Now returns all the desired results from the `Benchmarker.benchmark` method, rather
  than only the ones that were newly computed (so we load all previous results from disk
  as well).

### Fixed

- Fixed the "double option" problem in Winogrande datasets across all languages.
  Previously, option labels were duplicated for multiple languages (e.g.,
  "Svarmuligheder:\na. Valgmulighed A: Natalie\nb. Valgmulighed B: Betty" instead of
  just "Svarmuligheder:\na. Natalie\nb. Betty").
- The previous fix to close arrow writers in metrics did not work as intended, as the
  "too many open files" error still occurred. We now ensure that the writers are closed
  properly after each metric computation to avoid this issue.
- Now correctly allows specifying inference provider API keys with the `--api-key`
  argument. Previously, this conflicted with the Hugging Face API key.
- Fixed an issue where some pretrained generative models required prefix spaces in the
  labels for classification tasks, which resulted in faulty structured choice
  generation. We now correctly take this into account, which significantly increases the
  classification performance of these models.

## [v16.4.0] - 2025-10-21

### Added

- Added support for Slovak 🇸🇰! This includes the sentiment classification dataset
  CSFD-sentiment-sk, the linguistic acceptability dataset ScaLA-sk, the named entity
  recognition dataset UNER-sk, the reading comprehension dataset MultiWikiQA-sk, the
  multiple-choice classification dataset MMLU-sk, and the common-sense reasoning dataset
  Winogrande-sk. This was contributed by @oliverkinch ✨
- Added support for Czech 🇨🇿! This includes the sentiment classification dataset
  CSFD-sentiment, the linguistic acceptability dataset ScaLA-cs, the linguistic
  acceptability dataset CS-GEC, the named entity recognition dataset PONER, the reading
  comprehension dataset SQAD, the summarization dataset Czech News, the common-sense
  reasoning dataset HellaSwag-cs, and the knowledge dataset Umimeto-qa. This was
  contributed by @oliverkinch ✨
- Added the Lithuanian summarisation dataset Lrytas based on the Lithuanian public media
  news portal [Lrytas.lt](https://www.lrytas.lt/). This was contributed by @oliverkinch
  ✨
- Added the Estonian translation of MMLU, `mmlu-et`, as an unofficial knowledge dataset.

### Changed

- Updated vLLM to `>=0.11.0`, which features several breaking changes, so we had to
  force the minimum version. This also features support for multiple new models, such as
  Qwen3-Next and OLMo3.
- Now uses MultiWikiQA-da and MultiWikiQA-sv as the official Danish and Swedish reading
  comprehension datasets, respectively, as the quality is substantially better than
  ScandiQA-da and ScandiQA-sv.
- Used 128 of the test samples from the Winogrande datasets for validation, as we
  previously did not use a validation split. This is done for all languages except
  Icelandic and Estonian, as these are manually translated and corrected splits from a
  different source. Most of these are unofficial datasets and thus won't affect the
  leaderboard rankings. The only languages for which these are official are Lithuanian
  and Polish, which do not have official leaderboards yet - so no leaderboards are
  affected by this change.
- In the same vein as the above, we now use 32 samples for validation for the Lithuanian
  LT-history dataset and the Swedish Skolprov dataset.
- Changed logging styling.

### Fixed

- If a generative model consistently does not adhere to a given JSON schema, we disable
  structured generation for that model. This was triggered by Claude models not
  supporting Literal types in JSON schemas.
- Removed "e" options from the Skolprov multiple-choice dataset, as this inconsistency
  in number of options caused issues when evaluating models on it.
- Fixed an issue where an uninformative logging message was shown when a model
  configuration could not be loaded from the Hugging Face Hub, when the model was gated.
  We now show that this is due to the gatedness, indicating that the user should log in
  or provide a Hugging Face Hub access token to evaluate the model.
- Now caches functions related to loading repo info or fetching model configs from the
  Hugging Face Hub, to avoid repeated calls to the Hub, resulting in rate limits.
- When running an evaluation that required the test split (e.g., European values
  evaluation) as the last benchmark for a given model, then subsequent models would
  continue to be evaluated on the test split, even if the user requested to use the
  validation split. We now reset this not just after each dataset, but also after each
  model, so that this does not happen.
- Now catches more errors when evaluating LiteLLM models, which were related to some
  generation parameters not being supported (such as stop sequences) for some models.
- We now clean up metric writers when we're done with them, which prevents a "too many
  open files" error when evaluating many models and datasets in a single run.

## [v16.3.0] - 2025-09-23

### Added

- Added support for Lithuanian 🇱🇹! This includes the sentiment classification dataset
  Lithuanian Emotions, the linguistic acceptability dataset ScaLA-lt (unofficial), the
  reading comprehension dataset MultiWikiQA-lt, the named entity recognition dataset
  WikiANN-lt, the the history knowledge dataset LT-History, and the common-sense
  reasoning dataset Winogrande-lt. This was contributed by @oliverkinch ✨
- Added "slow-tokenizer" model parameter, which can be used to force the use of a slow
  tokenizer when loading it. Use this by replacing your model ID with
  `<model-id>#slow-tokenizer`.
- Now gives a warning when a reasoning model does not get to finish its reasoning due to
  running out of the 8,192 reasoning tokens. In this case, we use an empty string as the
  model output, which will lead to lower scores.
- Now allows changing the attention backend with vLLM, with the `VLLM_ATTENTION_BACKEND`
  environment variable, which was previously hardcoded. Only relevant for generative
  models running with vLLM.

### Changed

- Changed the default value of `gpu_memory_utilization` from 0.9 to 0.8, to have a bit
  more buffer memory, avoiding OOM errors. This can always be changed with the
  `--gpu-memory-utilization` argument (or `gpu_memory_utilization` in the `Benchmarker`
  API).

### Fixed

- We now take invalid (model, dataset) combinations into account when computing the
  total number of benchmarks to run. This only affects logging.
- We now correctly skip evaluations if the model's generative type (base decoder,
  instruction-tuned decoder, reasoning decoder) is not allowed for the given dataset.
- Correct the the titles for Estonian and Finnic scatter plots.
- Fixed an issue related to European values evaluation, when the model predicts an
  invalid option.
- Previously we did not detect that a model was already evaluated on a dataset if the
  dataset did not have a validation split (such as the European values dataset). This
  has been fixed now.
- We're now allowing generative models to output empty dictionaries for the NER task, as
  this is a valid output (no entities found). Previously this caused an error.

## [v16.2.2] - 2025-09-15

### Fixed

- Added missing benchmark arguments to the `Benchmarker.benchmark` method.
- Fixed another issue related to the `download_only` mode, causing model evaluations to
  fail, as it could not find the model locally. This has been fixed now.

## [v16.2.1] - 2025-09-15

### Fixed

- Some of the `download_only` arguments were missing in the code, and have now been
  added.

## [v16.2.0] - 2025-09-15

### Added

- Now supports evaluating models in an offline environment. This is done by first
  downloading all necessary models, datasets, metrics and other artifacts while online,
  using the new `--download-only` flag (or `download_only=True` in the `Benchmarker`
  API). Then you can safely disable internet access and run the evaluation as normal,
  and it will use the cached models, datasets and metrics. This was contributed by
  @viggo-gascou ✨
- Added the `timm` package to the set of `generative` extra dependencies, as it is
  required to load some multimodal models, such as Gemma-3n.

### Changed

- Now does not benchmark encoder models on multiple-choice classification tasks, as they
  get near-random performance and these scores are not used in the leaderboards. We can
  change this in the future if we find a way to make encoder models work better on these
  tasks.
- For generative vLLM models that can swap between reasoning and non-reasoning modes, we
  previously defaulted to reasoning. We now default to what the model uses by default,
  which is non-reasoning for most models.

### Fixed

- Fixed an issue where old evaluation records could not be loaded, as the format had
  changed. We are now able to load old records again.
- Fixed some grammatical errors in the Icelandic prompts.
- Now stores model IDs with parameters (e.g., `o3#low`) correctly in the benchmark
  results, rather than just the base model ID (e.g., `o3`).

## [v16.1.1] - 2025-09-12

### Fixed

- Fixed an issue from v16.1.0, where reasoning models were not using the tokeniser's
  chat template.
- Fixed an issue with some of the prompts for base decoders, that the list of possible
  labels for sequence classification tasks was not included in the prompt.

## [v16.1.0] - 2025-09-11

### Added

- Added support for Polish 🇵🇱! This includes the reading comprehension dataset PoQuAD,
  the sentiment classification dataset PolEmo 2.0, the linguistic acceptability dataset
  ScaLA-pl, the named entity recognition dataset KPWr-NER, the summarisation dataset
  PSC, the knowledge dataset LLMzSzŁ and the common-sense reasoning dataset
  Winogrande-pl. Also added MultiWikiQA-pl and GoldenSwag-pl as unofficial reading
  comprehension and common-sense reasoning datasets, respectively. This was contributed
  by @oliverkinch ✨
- Added the Swedish knowledge dataset Skolprov. It is unofficial for now. This was
  contributed by @oliverkinch ✨
- Added the knowledge dataset Trivia-et for Estonian. The dataset contains 800 trivia
  questions about Estonia. In this version we rearrange the examples in 240 / 60 / 500
  samples for training, validation and test splits, respectively. This replaces Exam-et
  as the official Estonian knowledge dataset. This was contributed by @slowwavesleep ✨
- Added the English and German versions of XQuAD as unofficial reading comprehension
  datasets.
- Added the English common-sense reasoning dataset Winogrande and its translated
  versions of Winogrande for Danish, German, Spanish, Finnish, French, Italian, Latvian,
  Dutch, Norwegian, Polish, Portuguese and Swedish. These are unofficial for now.
- Added new `--generative-type` argument, which can be used to override the automatic
  detection of the generative type (base decoder, instruction-tuned decoder, or
  reasoning decoder) of a decoder model. This can be useful if the automatic detection
  fails for a specific model.
- Now supports evaluating base decoders on inference servers. This requires the
  `--generative-type base` argument to be set, as the automatic detection will not work
  for these models.

### Changed

- Changed the model ID syntax, where we now use `#` to indicate parameters and still use
  `@` to indicate revision. For instance, `o3#low` indicates the `o3` model with the low
  reasoning effort, and `tencent/Hunyuan-1.8B-Instruct@v1#no-thinking` indicates the
  Hunyuan model from the `v1` branch and with the `enable_thinking=False` parameter set.
  This is fully backwards compatible, in the sense that API models still support using
  `@` for parameters as well, just like previously, but you will get a warning that this
  syntax is deprecated.
- Added `thinking` and `no-thinking` parameters for all open-weight models now. Of
  course, it only makes a difference for models that supports this flag.
- Reduced the number of tokens used for reasoning models from 32,768 to 8,192, as models
  reaching the full 32,768 tokens were because they ended up repeating themselves,
  making the evaluation slower without any benefit.

### Fixed

- Some generative models consistently generated empty dictionaries when using structured
  generation. We now catch this and retry the evaluation without structured generation.

## [v16.0.1] - 2025-09-07

### Fixed

- Fixed a bug causing encoders to fail when evaluating on the Exam-et dataset.
- Previously we would abort an evaluation completely if the model outputted a single
  invalid output on a classification task. As individual samples rarely have a great
  influence on the overall score, we now just assign the closest label to the sample and
  continue the evaluation. This will be logged to the user, so that they are aware of
  this. Some tasks are more sensitive to individual samples, such as European values,
  where we still abort the evaluation if a single sample is invalid.
- Fixed a bug where logprobs were not used for classification tasks when evaluating
  generative models, due to the fact that we raised the number of generated tokens to 10
  for such tasks. This did not affect the results, but it meant that some evaluations
  failed.
- Now includes FlashInfer as a dependency, as it is required by vLLM.
- Changed the choices in European values to use letters, like the other multiple choice
  tasks, rather than numbers. Aside from ensuring consistency, we also avoid the issue
  where '10' and '1' often both have the same first token ('1'), causing us not to be
  able to use logprobs to determine the answer.

## [v16.0.0] - 2025-09-05

### Added

- Added support for Latvian 🇱🇻! This includes the sentiment classification dataset
  Latvian Twitter Sentiment, the linguistic acceptability dataset ScaLA-lv, the named
  entity recognition datasets FullStack-NER-lv and WikiANN-lv, the reading comprehension
  dataset MultiWikiQA, the knowledge dataset MMLU-lv, the common-sense reasoning dataset
  COPA-lv, and the summarisation dataset LSM.
- Added support for Estonian 🇪🇪! It includes the sentiment classification dataset
  Estonian Valence, the linguistic acceptability datasets Grammar-et and ScaLA-et, the
  named entity recognition dataset EstNER, the reading comprehension dataset
  MultiWikiQA-et, the summarisation dataset ERRNews, the knowledge dataset Exam-et, and
  the common-sense reasoning dataset Winogrande-et. This was contributed by
  @slowwavesleep ✨
- It is now possible to evaluate how much a model adhere to European values! 🇪🇺 This
  probes 53 questions from the European values survey, which have been chosen based on
  an optimisation procedure that maximises agreement across the EU. We then measure how
  well the model's answers align with the distribution of answers across the EU, using a
  tree-based kernel density estimation. This can only be used zero-shot, and only with
  instruction-based decoder models (including reasoning models).

### Changed

- When evaluating classification tasks, we now force the model to output one of the
  labels. This is done directly with open models, and done via a JSON schema for API
  models. This won't change the results for existing tasks, as logprobs are used, but
  this was required to measure the European values.
- Updated `vllm` dependency to `>=0.10.1`, which includes GPT-OSS support.
- Updated `numpy` dependency to `>=2.0.0`, as the previous clash is not applicable
- Updated `transformers` dependency to `>=4.56.0`, which includes support for more
  models.
- Now requires Python >=3.11, as Python 3.10 does not support structured generation with
  a dynamic set of choices (Literal[*list_of_choices] is not supported)

### Fixed

- Enable support to evaluate Mistral models with their custom `mistral-common`
  tokeniser, which includes all recent Mistral models. Note that we currently assume
  that all of these models are instruction-tuned decoder models (which _is_ true
  currently), which can lead to errors in case they publish different types of models in
  the future.
- Now disables the `seed` parameter if the API inference model does not support it,
  which prevented evaluating some models.
- Now correctly detects an API inference model as non-existing, even if LiteLLM _does_
  see it as existing. We have an additional check during evaluation to ensure this now.
- Catch an `ImportError` error that sometimes happens when finishing the evaluation of a
  vLLM model, during shutdown.
- Now uses `litellm>=1.75.6`, which fixes an issue related to evaluation of GPT-5 models
  using Ollama.
- Now always uses the `multiprocessing` backend when evaluating vLLM models, rather than
  reverting to `ray` when using multiple GPUs, as `ray` led to evaluations of several
  models freezing.
- Now does not require the user to be logged in to Hugging Face to benchmark models on
  the Hugging Face Hub, if the models are public.

### Removed

- Removed support for human evaluation, as it was not actively maintained and not used.

## [v15.16.0] - 2025-08-12

### Added

- Added metadata for GPT-5 models.

### Changed

- Updated `transformers` dependency to `>=4.55.0`.

### Fixed

- If the model uses 'mxfp4' quantisation then we allow the dtype to be bfloat16, rather
  than forcing float16. This caused issues with the new GPT-OSS models.
- Prevent multiple `Model <model-id> does not exist` logs when evaluating a model that
  does not exist - now only logs this once.
- Cleaner error message when attempting to benchmark a generative model without having a
  GPU available.
- Now raises error if an inference API is used with a parameter that is not supported.

## [v15.15.0] - 2025-08-06

### Added

- Added the common-sense reasoning dataset GoldenSwag for the following languages:
  Danish, German, Spanish, Finnish, French, Italian, Dutch, Swedish. The datasets are
  unofficial for now. This was contributed by @oliverkinch ✨

### Changed

- Now allows metadata to be included in metrics, allowing more flexibility when
  implementing custom metrics. This is not used in any task yet.
- Changed structured decoding backend from Outlines to XGrammar, as the latter was more
  robust and now supports all the JSON features we need.
- Updated vLLM to `>=0.10.0`, which includes the updated XGrammar version.
- Now uses the V1 engine of vLLM, as we only used the V0 engine because XGrammar did not
  support all the JSON features we needed.

### Fixed

- Now sets `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` to ignore the vLLM error that happens when
  vLLM cannot determine the maximum context length of a model correctly, so that it
  thinks that the model's maximum context length is smaller than the amount that we
  allow it to generate. This is basically since we're doing a more thorough check
  through the config than vLLM does, so we can safely ignore this error.

## [v15.14.0] - 2025-07-30

### Changed

- Now runs a "test run" for API inference models with a single conversation to check for
  generation arguments that need changing, for instance if the model does not support
  logprobs or requires a specific temperature. This was done previously in the first
  batch, resulting in slower evaluation and many erroneous API calls. It is now
  significantly faster and faces fewer rate limits.
- Now also uses LiteLLM's `supports_reasoning` function to check if a model supports
  reasoning. This check is done on top of all the previous checks, for robustness.

### Fixed

- Disabling thinking (with the `@no-thinking` suffix) did not work properly for
  Anthropic models, as they don't support the `budget_tokens` parameter when thinking is
  disabled. This has been fixed now, so that the `@no-thinking` suffix now works
  properly for all models that support it.

## [v15.13.0] - 2025-07-21

### Added

- Added the new MultiWikiQA reading comprehension dataset for all languages, which is
  based on Wikipedia articles along with questions and answers generated by
  Gemini-1.5-pro. It has been set as unofficial for all languages except Portuguese,
  which did not have an official reading comprehension dataset previously.

### Fixed

- Updated lower bound version of the `accelerate` dependency to `1.9.0`, as this is
  required to evaluate some ModernBERT models.

## [v15.12.0] - 2025-07-19

### Added

- Added support for European Portuguese 🇵🇹 It includes 3 gold standard datasets and 4
  machine translated ones. The gold standard datasets include the named entity
  recognition dataset HAREM, the summarisation dataset Publico, and the linguistic
  acceptability dataset ScaLA-pt. The machine translated ones include the sentiment
  classification dataset SST-2, the multiple choice reading comprehension dataset BoolQ,
  the knowledge dataset MMLU, and the common-sense reasoning dataset GoldenSwag. This
  was contributed by @duarteocarmo ✨
- Added `--gpu-memory-utilization` argument (`gpu_memory_utilization` in the
  `Benchmarker` API), which can be lowered in case the user is experiencing OOM errors
  when evaluating models. The default is 0.9 (same as previously), which means that vLLM
  will reserve 90% of the GPU memory for itself, and leave 10% free for other processes.

### Fixed

- There was a breaking change in `datasets`, where feature indexing of datasets resulted
  in a `Column` instance, rather than a `list` as previously. We now detect this and
  convert the `Column` instance to a `list` before using it.
- Revert `enable_thinking` argument to `apply_chat_template` back to the default value,
  as this depends on the individual model implementation. In v15.11.0, this was
  explicitly set to `True`, which caused some inconsistencies when comparing models.

## [v15.11.0] - 2025-07-15

### Added

- Added the English knowledge dataset Life in the UK, which has been added as an
  official dataset, replacing the existing English knowledge dataset MMLU, which in turn
  has been marked as unofficial now. This was contributed by @oliverkinch ✨
- Added the Norwegian knowledge dataset Idioms-no, which is a multiple-choice question
  dataset where the alternative answers have been generated using GPT-4o. This has been
  added as an official dataset, and was contributed by @oliverkinch ✨
- Added new `LLMAsAJudgeMetric`, which allows evaluating the performance of a model with
  another judge model. This is useful for evaluating models in a reference-free manner,
  or if the metric is sufficiently complex. It is currently not used in any task, but
  the functionality is there for future use.
- Add `no-thinking` and `thinking` options for Gemini-2.5-flash and
  Gemini-2.5-flash-lite, which allows disabling and enabling the reasoning mode for
  these models, respectively. Note that the former model has reasoning enabled by
  default and the latter has it disabled by default (see the defaults in the
  [Gemini-2.5 docs](https://ai.google.dev/gemini-api/docs/thinking#set-budget)).

### Fixed

- Evaluating freshly initialised encoder models on multiple-choice classification tasks
  caused an error, as the id-to-label mapping was not set up correctly. This has been
  fixed now.
- Now dynamically lowers the maximum amount of reasoning tokens for LiteLLM models if
  they do not support the full 32,768 tokens.

## [v15.10.1] - 2025-06-20

### Fixed

- Fixed an issue when benchmarking encoder models on reading comprehension tasks, where
  we sometimes would truncate the model outputs when they should not have been.

## [v15.10.0] - 2025-06-17

### Changed

- Updated `vllm` to `>=0.9.1`.
- Updated `litellm` to `>=1.72.2`.
- Updated `ollama` to `>=0.5.1`.
- Better detecmtion of instruction-tuned models.

### Fixed

- Fixed an issue where the EOS token would be included in the vLLM generation output,
  leading to incorrect evaluation results. We now manually remove all stop tokens from
  the generation output, which fixes this issue.
- Now correctly detects reasoning models for Ollama models and enables their new "think"
  parameter whenever a reasoning model is detected.
- Added a cap on the number of concurrent connections when evaluating API models, to
  avoid running into errors related to too many open file descriptors. In case this
  error _still_ occurs, we now give the user an informative error message on how to
  increase the maximum number of open file descriptors on their system.
- Catch requests.ConnectionError when loading datasets.
- When benchmarking encoder models on reading comprehension tasks, we allow the model
  outputs to have more than two elements (start and end position logits), where we
  instead just use the first two elements and ignore the rest.
- When an encoder model outputs additional tensors aside from the logits, we now remove
  these tensors from the output dictionary via the `preprocess_logits_for_metrics`
  argument to `Trainer`.

## [v15.9.2] - 2025-06-04

### Fixed

- Allow a model to not have any BOS and EOS tokens.
- Improved detection of beginning-of-reasoning tokens for models.
- Improves detection of reasoning tokens, by having a more strict list of possible such
  tokens.

## [v15.9.1] - 2025-06-01

### Fixed

- Now shows an informative message to remove `flash_attn` if it is installed, as it is
  now built into other dependencies and conflicts with the other implementations.

## [v15.9.0] - 2025-05-31

### Changed

- Updated `vllm` to `>=0.9.0`, as the bug in `v0.8.5` has been fixed.
- Removed the `--use-flash-attention` flag as well as the corresponding warning, as
  flash attention is now built-in to vLLM and is used by default.

### Fixed

- When truncating prompts with vLLM models, we now correctly truncate them down below
  the `MAX_CONTEXT_LENGTH` (set to 5,000 tokens). We have already ensured that all
  prompts have less than 5,000 Gemma-3 tokens, but sometimes tokenizers add a few more
  tokens.
- Fixed an issue regarding model existence check when benchmarking models on custom
  inference API servers.
- Fixed an issue with Phi-4 models, as they output multiple end-of-reasoning tokens, and
  it was previously cutting off at the first one, yielding faulty final answers. We now
  cut off at the last end-of-reasoning token, which is the correct one.

## [v15.8.2] - 2025-05-12

### Fixed

- Catch error when caching generative model outputs, when the number of model inputs and
  outputs do not match.
- Disallow vLLM >=0.8.5, as it breaks generation output for several models.

## [v15.8.1] - 2025-05-08

### Fixed

- NER labels were included twice in the prompt templates (which was due to there being
  both, e.g., `B-ORG` and `I-ORG`). This caused models not using structured generation,
  such as reasoning models, to sometimes output the wrong labels. This has been fixed
  now.
- If a model outputs a `\boxed{}` answer, we now extract and use that, rather than the
  full generated answer.

## [v15.8.0] - 2025-05-07

### Added

- Added the BeleBele datasets for Finnish, Italian and Spanish. They are listed as
  unofficial for now. This was contributed by @oliverkinch ✨

### Changed

- Now uses asyncronous requests when dealing with API models, speeding up the generation
  immensely. This was contributed by @mathiasesn ✨

### Fixed

- Add HellaSwag-fi back in, as the issue with the labels in the test split has been
  fixed.
- Now uses `eval_accumulation_steps` (set to 32) when evaluating encoder models, to
  avoid running out of memory during evaluation.
- Now also looks for `<|startoftext|>` as BOS token if the BOS token is not set in the
  model's config.

## [v15.7.2] - 2025-05-02

### Fixed

- Now does not check if a model exists if it has already been evaluated. This is an
  issue when evaluating Ollama models, if the Ollama server is not running.
- When evaluating instruction-tuned models on text classification tasks, the chat
  template sometimes ends with special symbols, such as a newline, which can change the
  tokenisation of the generated label. When we are evaluating the model using logprobs
  we are thus looking for the wrong label in these cases. We now take this into account,
  and log it to the user if the labels are not found, to avoid confusion.
- Finnish datasets were not included in the default "all" dataset list, which is the
  default used when no datasets are specified. This has been fixed now.
- Temporarily disabled HellaSwag-fi, as there is an issue with the labels in the test
  split, causing errors during evaluation. We will re-enable in a future release, when
  this has been fixed.

## [v15.7.1] - 2025-04-29

### Changed

- Marked the DBRD Dutch sentiment classification as official, as the quality is
  substantially better than the previous Dutch Social.

### Fixed

- Fixed an issue with NER evaluation of instruction-tuned models, which was caused by
  the "O" label mistakenly being included in the prompt template, causing an error
  during evaluation. No evaluations were affected by this, only that some evaluations
  could not be run.

## [v15.7.0] - 2025-04-28

### Added

- Added support for Finnish 🇫🇮! This includes the Finnish part of the reading
  comprehension dataset
  [TydiQA-fi](https://huggingface.co/datasets/google-research-datasets/tydiqa/viewer/secondary_task?views%5B%5D=secondary_task_train),
  the Finnish part of the binary sentiment classification dataset
  [ScandiSent](https://github.com/timpal0l/ScandiSent), the linguistic acceptability
  dataset ScaLA with the
  [Finnish Universal Dependencies](https://github.com/UniversalDependencies/UD_Finnish-TDT),
  the NER dataset [Turku NER](https://aclanthology.org/2020.lrec-1.567/), the
  summarisation dataset [XL-Sum-fi](https://huggingface.co/datasets/TurkuNLP/xlsum-fi),
  and the common-sense reasoning dataset
  [HellaSwag-fi](https://huggingface.co/datasets/Finnish-NLP/hellaswag-fi-google-translate).
  This was contributed by @oliverkinch ✨
- Added metadata for GPT-4.1 and Grok-3 models.
- Marked Gemini-2.5-flash and Grok-3-mini as reasoning models, giving them more tokens
  to think.

### Changed

- Updated `datasets` to `>=3.5.0`, as the previous versions were incompatible with the
  newer versions of `huggingface_hub`.
- Increase the number of allowed reasoning tokens from 8,192 to 32,768 for reasoning
  models. This is done as several models did not stop reasoning before running out of
  tokens, yielding a blank output.
- API models now use JSON schemas for the NER task if they support it, and if not then
  they resort to standard JSON mode (which does not enforce a specific schema, just that
  the output is JSON).

### Fixed

- If we fail to extract labels using a generative model's logprobs, we now fall back to
  using word edit distance between the outputted text and the labels instead of throwing
  an error.
- Fixed a bug where we could not use the `thinking` parameter with `claude-3-7-sonnet`,
  due to a typo. This has been fixed now.
- Now catches the error when an API model requires setting temperature to 1.0, and
  retries the evaluation with temperature set to 1.0.
- When benchmarking a model with a revision (i.e., of the form `<model-id>@<revision>`),
  we now correctly store this full model ID to the benchmark results on disk, including
  the revision.
- Fixed a GPU memory error while computing the BERTScore for the summarisation task,
  resulting in a memory crash. We have now reduced the batch size to 1 for this task,
  making it slightly slower but more memory efficient.
- Disabled structured outputs and logprobs for reasoning models, to ensure that they are
  allowed to output reasoning tokens before they output their answer.
- Do not supply stop sequences to API models if they do not support it.
- If a `SystemError` happens during LiteLLM generation then we now retry the generation.
- Handle if a LiteLLM model does not support specifying maxItems in the JSON schema
  during structured generation.
- Truncate prompts to decoder model's maximum sequence length if the model's maximum
  sequence length is smaller than 5,000 tokens.

## [v15.6.1] - 2025-04-14

### Changed

- Added more info about SQuAD-nl in the documentation. This was contributed by
  @Rijgersberg ✨

### Fixed

- The "E" option for the Norwegian NorCommonSenseQA dataset was not included in the
  refactor in v15.6.0, leading to evaluation errors. This has been fixed now.
- The number of few-shot examples for FoSent was not reduced to 5 again during the
  refactor in v15.6.0, leading to evaluation errors. This has been fixed now.

## [v15.6.0] - 2025-04-13

### Added

- We now support specifying custom inference providers when benchmarking via the Hugging
  Face inference APIs. This can be done by specifying the model as
  `huggingface/<inference-provider>/<organisation>/<model>`, as described in
  [these LiteLLM docs](https://docs.litellm.ai/docs/providers/huggingface).

### Changed

- Updated `transformers` to `>=4.51.0`, which includes support for Llama-4, Phi-4,
  Deepseek-v3 and Qwen3. This also includes the `image-text-to-text` pipeline tag
  properly, so that we do not have to use a custom fix for it anymore.
- Updated `vllm` to `>=0.8.3`, which includes support for Llama-4.
- Set the maximum amount of logprobs for generative models to 8, as that is the upper
  bound for xAI models.
- When benchmarking Ollama models, if the model is not found, we now also check if the
  model exists if prefixed with 'hf.co/'.
- Uniformised the prompt templates used for each task, so that they are more consistent
  across tasks. Evaluation tests across different model types and sizes show no
  significant performance difference between the new and old templates. This was
  contributed by @viggo-gascou ✨

### Fixed

- Avoid duplicate error messages when a rate limit occurs.
- ModernBERT models cannot be used on a CPU, which caused an error in our check for
  maximal context length. In this case we simply skip this check and use the reported
  maximal context length as-is.
- Fixed issue with benchmarking multiple generative models in the same evaluation
  command. This was caused by vLLM and Ray not being able to release GPU memory
  properly, but this seems to be released properly now.
- Now only logs when encoder models are being benchmarked on generative tasks if the
  `--verbose` flag is set (or `verbose=True` in the `Benchmarker` API).
- All Spanish NER datasets were mistakenly marked as unofficial. The `conll-es` is now
  marked as official.

## [v15.5.0] - 2025-04-07

### Added

- Now allows supplying a parameter to API models, which is done by using
  `<model-id>@<parameter>` as the model ID (only a single parameter is supported). The
  parameters allowed are "low" and "high" for OpenAI models (which is the reasoning
  effort of the model, supported by the o1- and o3-series, default is "medium"), and
  "thinking" for Anthropic models, to enable thinking mode (supported for
  Claude-Sonnet-3.7+). These will appear in the leaderboards as
  `<model-id>@<parameter>`.
- Added metadata for Google Gemini and xAI Grok models.
- Allows all vLLM versions from v0.8.0 again, as the issue with the generation output
  has been resolved.
- Added overall progress indicator during evaluation. This was contributed by
  @mathiasesn ✨

### Changed

- Now does not use logprobs in text classification tasks with Google VertexAI models, as
  they heavily rate limit logprobs usage. This shouldn't affect the scores significantly
  in any case, as the models are very confident in their predictions.
- Updated `litellm` to `>=1.63.0`, allowing better support for reasoning models.

### Fixed

- The Gemini-2.5-pro model uses different error messages than the other Gemini models,
  which caused an error when evaluating it. This has been fixed now.
- Now registers the Gemini-2.5-pro model series as reasoning models, as otherwise they
  did not generate any text as they were just generating reasoning tokens.
- Previously, if there were multiple labels whose first tokens were identical and that
  the (generative) model did not output the label as the first output token, we would
  randomly choose one of the labels, resulting in an evaluation error. This is very
  rare, but _does_ happen for very particular (model, dataset) pairs. If we are in this
  case, we now resort to choosing the label with closest word edit distance instead of
  relying on logprobs of the first token.
- Now defaults to BF16 if the model is registered as using FP32, assuming that BF16 is
  supported by the GPU.
- Improved model existence pipeline for Ollama model IDs with multiple forward slashes
  in the name, which caused some models to not be detected as existing.

## [v15.4.2] - 2025-03-31

### Added

- Now added version metadata to results, to easier track which versions of the various
  dependencies were used when evaluating a model. This currently includes
  `transformers`, `torch`, `vllm` and `outlines`.

### Changed

- Changed the name of the German 'mlsum' summarisation dataset to 'mlsum-de', to reflect
  that it is the German version of the dataset, and to avoid confusion with the Spanish
  'mlsum-es' dataset.

### Fixed

- Now uses `fp16` instead of `bf16` when evaluating decoder models on GPUs with CUDA
  compatibility < 8.0. This was contributed by @marksverdhei ✨
- Corrected the name of the French sentiment dataset AlloCiné. This was contributed by
  @Alkarex ✨
- Evaluating a specific model revision did not work for adapter models, as there was a
  confusion between the revision of the adapter and the revision of the base model. We
  now use the revision for the adapter and use the latest revision for the base model.
- In the (very unlikely) scenario that the model's tokeniser has the same first token
  for two different labels in a text classification task, we now also use the second
  token to ensure that we determine the correct label. If this is not possible, then we
  warn the user.
- Now catches `TypeError` when trying to generate with vLLM, and retries 3 times before
  giving up on evaluating the dataset.
- A bug in `transformers` caused models with the `image-text-to-text` pipeline tag to
  not be detected as generative models. This has been patched now, and will be fixed
  properly when
  [this transformers PR](https://github.com/huggingface/transformers/pull/37107) has
  been merged.
- Force `vllm` v0.8.0 for now, as the severe degradation in generation output of some
  models has not been resolved in versions v0.8.2 and v0.8.3.
- Only accepts the local labels for text classification tasks when evaluating decoder
  models now, where we before accepted both the local and English labels. The reason is
  that this caused a confusion mat times when there was a unique local label starting
  with a particular letter, but a different English label starting with the same letter,
  causing some models to be evaluated on the wrong label.
- When fetching the model information from the Hugging Face API we now attempt 3 times,
  as the API sometimes fails. If it still fails after 3 attempts, we raise the
  `HuggingFaceHubDown` exception.
- Now uses `fp16` instead of `bf16` when evaluating decoder models on GPUs with CUDA
  compatibility < 8.0. This was contributed by @marksverdhei ✨
- Fixed docs for ScandiQA-da and ScandiQA-sv, where it was incorrectly stated that the
  splits were made by considering the original train/validation/test splits.

## [v15.4.1] - 2025-03-25

### Fixed

- Disallow `vllm` v0.8.1, as it causes severe degradation in generation output of some
  models, resulting in artificially low scores.
- Fixed an issue with text classification tasks if the first token of multiple labels
  are identical, when tokenising with the model's tokeniser.

## [v15.4.0] - 2025-03-24

### Added

- Added support for Spanish! 🇪🇸This includes two reading comprehension datasets:
  [XQuAD-es](https://huggingface.co/datasets/google/xquad/viewer/xquad.es) and
  [MLQA-es](https://huggingface.co/datasets/facebook/mlqa/viewer/mlqa.es.es),
  [SentimentHeadlines-es](https://huggingface.co/datasets/pysentimiento/spanish-targeted-sentiment-headlines),
  the linguistic acceptability dataset ScaLA with the
  [Spanish Universal Dependencies](https://github.com/UniversalDependencies/UD_Spanish-AnCora),
  [MLSum-es](https://huggingface.co/datasets/reciTAL/mlsum), the knowledge dataset
  [MMLU-es](https://hf.co/datasets/alexandrainst/m_mmlu), the common-sense reasoning
  dataset [HellaSwag-es](https://hf.co/datasets/alexandrainst/m_hellaswag), and the
  named entity recognition dataset [CoNLL-es](https://aclanthology.org/W02-2024/). This
  was contributed by @oliverkinch ✨
- Now extracts number of parameters and context length for Ollama models, using the
  `ollama` package. Vocabulary size is currently not available available in the `ollama`
  package, so this is not extracted for Ollama models. For this reason, the `ollama`
  package has been added to the core dependencies, as it is very small (~10 KB)
- Now downloads Ollama models when evaluating them.

### Fixed

- When models output nested JSON dictionaries and structured generation isn't available,
  we use the inner-most dictionary. This caused issues with Anthropic models, since they
  do not support structured generation, and their output are always {"input": actual
  dictionary}. This has been fixed now.
- Now handles `ReadTimeout`s when loading datasets, rather than aborting evaluations.
- Benchmark configurations specified when calling `Benchmarker.benchmark` did not
  properly override the default configurations set during initialisation when
  benchmarking generative models. This has been fixed now.
- Now sets the `VLLM_WORKER_MULTIPROC_METHOD` environment variable to `spawn`, to avoid
  a `RuntimeError` when using newer versions of vLLM with multiple GPUs.
- Now also detects reasoning tokens specified in the prompt rather than in the
  completion, which is for instance the case for the QwQ reasoning model.
- Now recognises models with the pipeline tags `image-text-to-text`,
  `audio-text-to-text` and `video-text-to-text` as generative models, which mistakenly
  were detected as encoder models before.

### Changed

- Update `vllm` to `>=0.8.0`, `transformers` to `>=4.50.0` and `torch` to `>=2.6.0`.
- Moved the `demjson3` dependency from the `generative` extra to the main dependencies,
  to allow benchmarking API-based models without any extras.
- Now does not include the speed benchmark by default, as it is not used in the official
  leaderboards. It can still be used by including `--task speed` when benchmarking a
  model, or by using the `task` argument if using the `Benchmarker` API.
- Do not use sliding window sizes as candidates for maximum context length anymore, as
  this is no longer needed.

## [v15.3.1] - 2025-03-13

### Fixed

- Now handles `ConnectionError`s when loading datasets, rather than aborting
  evaluations.

## [v15.3.0] - 2025-03-12

### Added

- Added support for evaluating Italian 🇮🇹! This includes the reading comprehension
  dataset [SQuAD-it](https://hf.co/datasets/crux82/squad_it), the summarization dataset
  [IlPost](https://hf.co/datasets/ARTeLab/ilpost), the sentiment classification
  [Sentipolc-16](https://hf.co/datasets/cardiffnlp/tweet_sentiment_multilingual), the
  common-sense reasoning dataset
  [HellaSwag-it](https://hf.co/datasets/alexandrainst/m_hellaswag), the linguistic
  acceptability dataset ScaLA with the
  [Italian Universal Dependencies treebank](https://github.com/UniversalDependencies/UD_Italian-ISDT),
  the knowledge dataset [MMLU-it](https://hf.co/datasets/alexandrainst/m_mmlu), and the
  named entity recognition dataset
  [MultiNERD IT](https://hf.co/datasets/Babelscape/multinerd) (and unofficially
  [WikiNEuRal IT](https://hf.co/datasets/Babelscape/wikineural)). This was contributed
  by @viggo-gascou ✨
- Added the new Norwegian knowledge dataset NRK-Quiz-QA, consisting of quizzes on the
  Norwegian language and culture, in both Bokmål and Nynorsk. The dataset has been split
  into 635 / 256 / 2,048 samples for train, val, and test, respectively. This replaces
  the old MMLU-no as the official Norwegian knowledge dataset.
- Added the new Norwegian common-sense reasoning dataset NorCommonSenseQA, which is a
  manually translated and localised version of the English CommonsenseQA dataset, in
  both Bokmål and Nynorsk. The dataset has been split into 128 / 128 / 787 samples for
  train, val, and test, respectively. This replaces the old HellaSwag-no as the official
  Norwegian common-sense reasoning dataset.
- Added the Norwegian linguistic acceptability dataset NoCoLA, which is based on the
  annotated language learner corpus ASK. The dataset has been split into 1,024 / 256 /
  2,048 samples and converted into a binary correct/incorrect dataset, but stratified
  across the error categories.

### Changed

- Updated the Danish Citizen Tests dataset to include the newer 2024 tests, Further,
  rather than splitting the dataset randomly, we include all the citizenship tests in
  the test split, and prioritise the newer permanent residence tests in the test and
  validation splits.
- Changed the IcelandicKnowledge dataset to be the new official Icelandic knowledge
  dataset, as it is more specific to Icelandic culture and history than the previous
  machine translated ARC-is dataset. It has also been improved, as some of the generated
  alternative answers were formatted incorrectly.

### Fixed

- A bug caused fresh encoder models to not be benchmarkable on the speed benchmark -
  this has been fixed now.
- Some encoder models were not able to be evaluated on reading comprehensions, if their
  tokenizers were not subclassing `PreTrainedTokenizer`. This has been relaxed to
  `PreTrainedTokenizerBase` instead.
- Newer versions of the `transformers` package changed the model output format, causing
  errors when evaluating encoder models on some tasks. This has been fixed now.
- Added `setuptools` to the dependencies, as it is required for the package to be
  installed correctly.

## [v15.2.0] - 2025-02-28

### Changed

- Changed the name of the benchmark to `EuroEval`, to reflect the fact that the
  benchmark is not only for Scandinavian languages anymore. This is fully backwards
  compatible, however: you can still install the `scandeval` package, 'scandeval.com'
  redirects to the new 'euroeval.com' website, and the `scandeval` command line
  interface is still available.
- Update `litellm` to the stable version v1.16.13.

### Fixed

- If a tokenizer has not specified BOS and/or EOS token in its config, we now extract
  this manually.

### Deprecated

- Deprecated the ability to call the `Benchmarker` objects directly. Instead, please use
  the `benchmark` method.

## [v15.1.0] - 2025-02-12

### Added

- Added new `--only-allow-safetensors` flag, which disallows evaluating models from the
  Hugging Face Hub if they are not stored as safetensors. This ensures a high level of
  security on the system running the evaluations, if this is necessary. This was
  contributed by @Mikeriess ✨

### Fixed

- Regex mismatch caused the wrong sequence length for GPT-4o models. This has been fixed
  now.
- Fixed a truncation issue when evaluating encoder models on some knowledge datasets,
  which caused the evaluation to fail. This has been fixed now.
- A bug occurred when locating a model's end of reasoning token (e.g., `</think>`) if
  the model's tokenizer had no BOS token. This has been fixed now.
- Fixed an issue with the loading of freshly initialised models, caused by attempting to
  load the Hugging Face model configuration from the Hugging Face Hub instead of
  manually creating it.

## [v15.0.0] - 2025-02-02

### Added

- Added support for evaluating generative reasoning models, such as OpenAI o1 and
  Deepseek R1. This is done by upping the maximal sequence length to 8,192 tokens, and
  removing the reasoning part afterwards, to get the final answer.
- Added `generative_type` to the output dictionaries, which can currently be either
  'base', 'instruction_tuned' or 'reasoning'. This is now used in the leaderboards.
- Added `merge` to the output dictionaries, on whether the model is the result of a
  merge with other models.
- Added the summarisation dataset
  [personal-sum](https://github.com/SmartmediaAI/PersonalSum). It has been split into
  121 / 64 / 256 samples for train / validation / test, respectively, and is set to
  `unofficial` for now. This was contributed by @oliverkinch ✨
- Added the Jentoft dataset - a linguistic acceptability dataset which was published in
  [this Master's thesis](https://www.duo.uio.no/handle/10852/103885) by Matias Jentoft.
  The original dataset consists of 85,771 / 10,827 / 10487 samples for training,
  validation and test, respectively. We use a split of 1,024 / 256 / 2,048 samples for
  training, validation and test, respectively. In each split, the distribution of
  `correct` and `incorrect` is 50/50. This dataset has been set to `unofficial` for now.
  This was contributed by @oliverkinch ✨
- Added the dataset icelandic-knowledge, which is derived from the IcelandicQA dataset,
  reformatted as a knowledge dataset with GPT-4o generated candidate answers. The split
  is given by 845 / 128 / 1024 for train, val, and test, respectively. It is marked as
  `unofficial` for now. This was contributed by @oliverkinch ✨

### Changed

- Changed the instruction prompts to all text classification tasks by specifying that
  only the labels are allowed to be generated. This caused an issue with some of the
  reasoning models, as they tended to output a more verbose answer.

### Fixed

- Only use double newlines as stop tokens for base decoder models, and not instruction
  tuned models, as we only use the double newlines to separate the few-shot examples in
  the base case.
- A bug caused structured generation to not be used for generative models on named
  entity recognition tasks. This affects models evaluated from v14.2.0.
- Fixed an issue where some API models did not allow `logprobs`, `top_logprobs`,
  `max_tokens` and/or `temperature`.

### Removed

- Removed support for JAX/Flax models to simplify the code, as they are incredibly rare,
  and they usually have a PyTorch/Safetensors version available.

## [v14.4.0] - 2025-01-22

### Added

- Added support for French! 🇫🇷This includes the sentiment classification dataset
  [AlloCiné](https://hf.co/datasets/tblard/allocine), the linguistic acceptability
  dataset ScaLA with the
  [French Universal Dependencies](https://github.com/UniversalDependencies/UD_French-GSD),
  the reading comprehension dataset [FQuAD](https://hf.co/datasets/illuin/fquad) (and
  unofficially [Belebele-fr](https://hf.co/datasets/facebook/belebele)), the named
  entity recognition dataset
  [ELTeC](https://dspace-clarin-it.ilc.cnr.it/repository/xmlui/handle/20.500.11752/OPEN-986),
  the knowledge dataset [MMLU-fr](https://hf.co/datasets/alexandrainst/m_mmlu), the
  common-sense reasoning dataset
  [HellaSwag-fr](https://hf.co/datasets/alexandrainst/m_hellaswag) and the summarization
  dataset [OrangeSum](https://hf.co/datasets/EdinburghNLP/orange_sum).
- Added support for evaluating local models again, which supports models stored in the
  Hugging Face format with a Hugging Face model configuration file (`config.json`) in
  the model directory. This was contributed by @rlrs and @peter-sk ✨

### Changed

- Changed the Belebele splits, as there were too few training splits for evaluation on
  encoder models to make sense. We now use 256 samples for training, 64 for validation
  and the rest (580) for testing.
- Changed the prompting of Danske Talemåder dataset slightly, to only use the word
  "expression" (da. "udtryk") in the prompt, rather than mention idiom (da. "talemåde")
  directly.
- Changed the instruction prompts to multiple choice tasks by specifying that only 'a',
  'b', 'c' or 'd' should be used. This caused a mix-up with Claude models, since they do
  not support logprobs.

### Fixed

- Better error message when trying to benchmark a non-generative model on a generative
  task.
- Fixed an issue where NER datasets without `text` features could not be evaluated with
  generative models.
- Encoder models were not able to be evaluated on multiple choice classification tasks,
  such as Belebele, as it differs from other multiple choice datasets by having both a
  context and a question. This has been fixed now.
- Fixed an issue when generative models in gated repos caused an error message when both
  of the environment variables `HUGGINGFACE_API_KEY` and `HF_TOKEN` were not set.
- Sometimes the generative model cache becomes corrupt and cannot be stored to disk.
  Rather than raising an error we now reset the model cache and carry on.

## [v14.3.0] - 2025-01-14

### Added

- Added the Dutch sentiment classification dataset DBRD. This dataset only has positive
  and negative samples, but has a better quality than the existing Dutch Social dataset.
  We set it to unofficial for now, but it might eventually replace the Dutch Social
  dataset as the official Dutch sentiment classification dataset.

### Changed

- Updated the Dutch reading comprehension dataset SQuAD-nl, being a machine translated
  version of the English SQuAD dataset. Previously we used the `yhavinga/squad_v2_dutch`
  version, but this has been changed to `GroNLP/squad-nl-v2.0`, following
  [this evaluation showing that the latter is of higher quality](https://huggingface.co/datasets/yhavinga/squad_v2_dutch/discussions/2#6763ed4c42436c7f7005f4b4).
- Moved the label definition from the task-level to dataset-level, which now allows
  specifying dataset-specific labels that differ from other datasets in the same task.

### Fixed

- Fixed a bug when benchmarking base decoder models on reading comprehension tasks,
  where it was not checked if the prompts should be stripped or not. This caused a
  severe performance degradation on these tasks. This affects base decoder models
  benchmarked on reading comprehension tasks from v14.0.0.
- The `trust_remote_code` argument was not supplied when loading the Hugging Face
  configuration in some places, which caused an unnecessary dialogue with the user when
  evaluating models. This correctly now uses the `--trust-remote-code` argument as
  supplied by the user.
- If the model cache is corrupted, we now log this and re-initialise it, rather than
  raising an error.
- Some models were detected as API models when they were not, due to the fact that they
  _were_ available in LiteLLM. We now default to using vLLM for these models, as this is
  the default backend for ScandEval.
- Now correctly displays a message to the user when access to a model is contingent on
  approval from the repository authors, rather than raising an error.
- Fixed issue while determining the maximal sequence length of encoder models on CUDA
  devices, which caused an error when evaluating some models. We now move the model to
  CPU temporarily to determine the maximal sequence length.
- If a model configuration does not specify `architectures` then we assume that it is an
  older architecture and that it is an encoder model.
- Block unnecessary logging from `huggingface_hub`.

## [v14.2.0] - 2025-01-11

### Added

- Now supports evaluation of encoder models on the multiple choice tasks knowledge and
  common-sense reasoning. This is done by splitting the individual choices into separate
  inputs during training (framing it as a binary classification task), and then at test
  time we take the option with the highest probability as the answer. This is the same
  way that encoders were evaluated in the original HellaSwag paper.

### Changed

- Updated the Danish knowledge dataset Danske Talemåder, as a new professional version
  has been released, made by the Danish Language and Literature Society. This features
  1,000 examples in total, where we use a 808 samples in the test split. All the false
  options have been created manually.
- We now use the `architectures` parameter in the Hugging Face model configuration to
  determine whether a model is generative or not, as this is more reliable than the
  previous method of checking the model repository's tags. The downside of this is that
  the model config must be downloaded, but the overhead is minor.

## [v14.1.2] - 2025-01-07

### Fixed

- The labels were not displayed correctly in the few-shot examples for base generative
  models, when benchmarking text classification tasks, which negatively affected scores
  of the linguistic acceptability task, and to a lesser extent the sentiment
  classification task. This has been fixed now. The models benchmarked from v14.0.0 are
  affected and should be re-benchmarked.

## [v14.1.1] - 2025-01-06

### Fixed

- Downgraded `vllm` down to `>=0.6.3,<0.6.5`, as the later versions of vLLM uses a newer
  version of outlines, which causes memory errors. This will be updated when this is
  resolved.
  [Relevant `outlines` issue](https://github.com/dottxt-ai/outlines/issues/1351).
- Display initial "Benchmarking X on Y" logging for all datasets being benchmarked,
  instead of just the first one.
- Removed the `--load-in-4bit` argument, as it is not used anymore, since it was only
  used when loaded generative models with the `transformers` backend, but we now only
  use vLLM for generative models.

## [v14.1.0] - 2025-01-02

### Changed

- Updated `vllm` from `>=0.6.3` to `>=0.6.6` and `transformers` from `4.45.0` to
  `4.47.0`, to support more model architectures.

### Fixed

- Now automatically uses the environment variable `HUGGINGFACE_API_KEY` when loading
  models from the Hugging Face Hub, so that the `--api-key` argument isn't needed in
  that case.
- Added a `Tekstur:` prefix to the prompt template of the `foqa` dataset.
- Changed the instruction template prefix of `danske-talemaader` from `Spørgsmål:` to
  `Hvad er betydningen af følgende talemåde:`.
- Add `fbgemm-gpu` to `generative` dependencies, as it is required to load newer Llama
  models.
- When a generative model isn't stored as safetensors, we now report an unknown number
  of parameters, and log a warning to the user on how to fix this.
- When benchmarking encoder models, we now correctly use the attention mask when
  checking the model's maximum sequence length.

## [v14.0.4] - 2024-12-17

### Fixed

- Model cache was not working properly with zero-shot models, meaning that redundant
  generations were made. This has been fixed now, which also makes the zero-shot
  evaluation much faster.
- Use `ray` as distributed executor backend for vLLM if more than one GPU is available,
  which fixes an error when using multiple GPUs with vLLM.
- Do not re-initialise generative models after each dataset. This both makes evaluation
  a bit faster as well as avoids an error that occurs when finishing a (model, dataset)
  evaluation with multiple GPUs. Note that the same error still happens when
  benchmarking multiple models in the same `scandeval` run when using multiple GPUs, as
  this is a `ray` issue.

## [v14.0.3] - 2024-12-14

### Fixed

- Enforce `scikit-learn<1.6.0`, since 1.6.0 is incompatible with `evaluate`. This bound
  will be removed when
  [this `evaluate` issue](https://github.com/huggingface/evaluate/issues/655) has been
  fixed.

## [v14.0.2] - 2024-12-13

### Fixed

- Fixed a bug with the speed benchmark for vLLM models, when the model is instruction
  tuned.
- LiteLLM models now uses the instruction prompt, also when few-shot evaluating, just
  like all vLLM models.
- Now catches more LiteLLM exceptions when evaluating API models, and retries the
  evaluation after a short delay if the exception is due to a temporary issue.

## [v14.0.1] - 2024-12-11

### Added

- Added the `api_version` argument, mimicking the LiteLLM API.

### Changed

- Changed the `base_url` argument to `api_base`, to mimic the LiteLLM API.

### Fixed

- Now correctly uses the `api_base` argument when evaluating models with the LiteLLM
  API.

## [v14.0.0] - 2024-12-11

### Added

- Added support for [LiteLLM](https://docs.litellm.ai/), meaning that all LLMs on 100+
  APIs can now be benchmarked! This includes OpenAI, Anthropic, Google, Mistral AI,
  Cohere, Ollama, LM Studio, vLLM servers, and Hugging Face inference endpoints. Check
  out the full list of LiteLLM providers [here](https://docs.litellm.ai/docs/providers).
- Added new `--base-url` argument, which allows you to specify the base URL of your
  model, if you are using an OpenAI-compatible inference API.

### Changed

- No more tokenisation for generation tasks, resulting in faster preprocessing times.
- Now evaluates models on the validation split by default, to avoid overfitting to the
  test set. The test set can be evaluated on using the new `--evaluate-test-split` flag.
- Now evaluates instruction tuned models with their chat template. Further, if a
  tokeniser has multiple chat templates, then we use the one corresponding to the ISO
  639-1 language code of the dataset, if available (e.g., "en" for English, "is" for
  Icelandic and so on) - otherwise we will just use the default chat template of the
  tokeniser.

### Removed

- Removed the option to evaluate on the training split, as this is not a common use case
  and simplified the codebase. If you find that this should be re-added, please open an
  issue in the GitHub repository.
- All generative on-premises models are now evaluated with vLLM and thus does not use
  the `transformers` backend as a backup, as this was not used in practice, and
  simplified the codebase. If you find that this should be re-added, please open an
  issue in the GitHub repository.
- Removed the `--only-validation-split` flag, as this is now the default behaviour. If
  you find that this should be re-added, please open an issue in the GitHub repository.
- Removed the option to benchmark local models, as this was not used in practice, and
  simplified the codebase. If you find that this should be re-added, please open an
  issue in the GitHub repository.

### Fixed

- Better handling of adapter models. The Hugging Face model configuration and the
  tokeniser will now be attempted to be loaded from the base model ID, if available.
- Now uses EOS token as the PAD token if a generative model has neither PAD nor BOS
  token available.
- If a generative model has not defined its pad token ID then we now manually check the
  candidate tokens `<pad>`, `[pad]`, `<|endoftext|>`, `<|im_end|>`, and upper case
  versions of these tokens.

## [v13.3.0] - 2024-11-29

### Added

- Added the question answering part of the Norwegian NorGLM multi-task human annotated
  dataset NO-Multi-QA-Sum (norglm-multi-qa). This dataset is part of the NLEBench
  Norwegian benchmarks. The answers from the original dataset have been rephrased with
  gpt-4o to contain the answer from the context. It has been marked as `unofficial` for
  now. This was contributed by @viggo-gascou ✨
- Added the sentiment classification part of the Icelandic dataset Hotter and Colder,
  being a gold standard dataset. As no Icelandic sentiment classification dataset was
  included in the benchmark previously, this is now the official Icelandic sentiment
  classification dataset.
- Added the Faroese sentiment classification dataset FoSent, being a gold standard
  dataset. Note that this dataset is very small (74 train, 35 val, 283 test samples).
  The dataset consists of manually annotated Faroese news articles as well as individual
  sentences from the news articles. In creating the splits we ensure that there is no
  overlap between the news articles in the train, validation and test sets. As no
  Faroese sentiment classification dataset was included in the benchmark previously,
  this is now the official Icelandic sentiment classification dataset.

## [v13.2.0] - 2024-11-14

### Added

- Added the summarisation part of the Norwegian NorGLM multi-task human annotated
  dataset NO-Multi-QA-Sum (`norglm-multi-sum`). This dataset is part of the NLEBench
  Norwegian benchmarks. It has been marked as `unofficial` for now. This was contributed
  by @viggo-gascou ✨
- Added `ice-linguistic` a linguistic acceptability dataset which is a subset of the
  Icelandic Linguistic Benchmarks dataset. It is a small dataset with 94 train samples,
  32 validation samples, and 256 test samples, and has been marked as `unofficial` for
  now. This was contributed by @oliverkinch ✨
- Added `icelandic-qa`, an Icelandic question answering dataset about Icelandic culture
  and history. The original dataset has 2000 samples, but only 375 of the samples have
  answers that are found in the context (exact match). An LLM has therefore been used to
  rephrase the answers and we now have 1683 samples where the answers are found in the
  context (531 train, 128 val, 1024 test). It has been set to `unofficial` for now. This
  was contributed by @oliverkinch ✨

### Fixed

- Small typo in prefix prompt used for few-shot evaluation of the English sentiment
  classification dataset SST5.
- If a model cannot be benchmarked with vLLM then we now properly load the model with
  the `transformers` backend.

## [v13.1.0] - 2024-10-31

- Added `ice-ec` (a subset of the dataset) and `ice-ec-full` (the full dataset), an
  Icelandic linguistic acceptability dataset. It has been set to `unofficial` for now.
  This was contributed by @oliverkinch ✨
- Added the Schibsted summarisation dataset, which contains summaries of published
  articles from Schibsted Media's Norwegian and Swedish newsrooms. The dataset has been
  split into two separate small datasets, `schibsted-sv` for Swedish and `schibsted-no`
  for Norwegian. Note that both of these datasets are really small (89 and 374 test
  samples in `schibsted-sv` and `schibsted-no`, respectively), and have been set to
  `unofficial` for now. This was contributed by @oliverkinch ✨
- Added the Icelandic summarisation dataset IceSum. IceSum is a collection of 1,000
  Icelandic news articles from mbl.is, which have been manually annotated with
  summaries. The dataset has been marked as unofficial, meaning that it will not be
  automatically included when benchmarking models, but can be included by specifying the
  dataset explicitly using the --dataset argument (or dataset argument if using the
  Benchmarker API). This was contributed by @viggo-gascou ✨
- Added the new Faroese reading comprehension dataset FoQA. This is now the default
  Faroese reading comprehension benchmark, as there was none previously.
- Now supports evaluation of models with adapters. This requires that the model
  repository has an `adapter_config.json` file, but no additional setup is needed.

### Fixed

- If a model does not use attention mask then we now do not supply it. This caused
  errors when evaluating state space models.
- Now limits the maximum sequence length when loading HF models (as opposed to vLLM
  models) to 5,000 tokens, just like we do with vLLM (no prompts are larger than that).
  This avoids OOM issues.
- Adds GPT-4o and GPT-4o-mini to the list of cached OpenAI model IDs, to correctly
  determine if the model exists, without needing an OpenAI API key.
- If a model has set its EOS token ID to multiple tokens and hasn't set the padding
  token ID, we use the first EOS token ID as the padding token ID.
- Fixed a bug related to the loading of some encoder models by updating `accelerate` to
  `>=0.34.2` and `transformers` to `>=4.45.0`.
- We now ensure that stop tokens in vLLM can't be empty, as this caused errors when
  evaluating some models.
- If the end-of-chat-token for a model only consists of whitespace and/or newlines then
  we ignore it, as this caused errors when evaluating some models and makes no
  difference to the evaluation of the model, since we are stripping the output anyway.
- Now identifies more models correctly as generative models.

## [v13.0.0] - 2024-07-31

### Added

- Evaluation of instruction tuned models is now possible! This is done by setting the
  `--zero-shot` flag when benchmarking a model (or `zero_shot=True` if using the
  `Benchmarker` API). This will evaluate the model using an instruction prompt and
  without any in-context examples. Furthermore, the chat template of the model will be
  used. This is to mimic the behaviour of the model when it is used in a user-facing
  setting.
- Debug mode for generative models is now possible now, which can be used to validate a
  model's output manually. This will log the predictions, and store all the inputs and
  predictions to a JSON file in the current working directory. This can be enabled by
  setting the `--debug` flag when benchmarking a model (or `debug=True` if using the
  `Benchmarker` API).
- Added the Dutch linguistic acceptability dataset `dutch-cola`. It has been set to
  `unofficial` for now, but it might eventually replace ScaLA-nl as the official Dutch
  linguistic acceptability dataset. For now, you can benchmark models on it by
  explicitly setting the dataset using the `--dataset` argument (or `dataset` argument
  if using the `Benchmarker` API). If you would prefer to run the full dataset, then you
  can benchmark models on `dutch-cola-full` as well - note that this evaluation will be
  significantly slower than the `dutch-cola` evaluation.
- Added the Belebele dataset, being a multilingual multiple-choice reading comprehension
  dataset. This has been added as a separate `multiple-choice-reading-comprehension`
  task, and is available in all supported languages except Faroese. The dataset has been
  marked as unofficial, meaning that it will not be automatically included when
  benchmarking models, but can be included by specifying the dataset explicitly using
  the `--dataset` argument (or `dataset` argument if using the `Benchmarker` API).

### Fixed

- Set upper bound on Python versions to `<4.0` from `<3.12`, to avoid installation
  issues.
- Removed the use of `ModelFilter` from the `huggingface_hub`, as it was removed from
  version `0.24.0` onwards. For the same reason, we now require `>=0.24.0` for the
  `huggingface_hub` dependency.
- Now checks the `sliding_window` and `sliding_window_size` config attributes when
  determining the vLLM context length. This would result in errors when the sliding
  window is less than 5,000, which for instance is the case with the Gemma 2 models.

### Changed

- Added `gpt-4o-mini` metadata, to correctly display maximum sequence length and
  vocabulary size.
- Changed the name of the `question-answering` task to the more descriptive name
  `reading-comprehension`.
- Update `vllm` to `>=0.5.3` and `transformers` to `>=4.43.0`, which now allows
  evaluation of Gemma 2 and Llama-3.1 models.
- Removed the `quantization` extra and instead prompt the user to manually install any
  missing quantisation packages when evaluating quantised models. This is due to several
  dependency clashes with `optimum` and `transformers`.

## [v12.11.0] - 2024-07-03

### Added

- Updated the `arc-is` dataset to a Claude translated version of ARC-challenge, from the
  dataset `mideind/icelandic-arc-challenge`. This has substantially higher translation
  quality than the previous `arc-is` and the current `mmlu-is` datasets. For this
  reason, the new `arc-is` dataset is now the official Icelandic dataset for the
  knowledge task.

## [v12.10.8] - 2024-06-21

### Fixed

- An import error caused `openai` to be installed for any evaluations to be done, which
  has now been fixed.

## [v12.10.7] - 2024-06-19

### Fixed

- Require `numpy` to be of version `1.x.x`, as the new `2.0.0` clashes with `outlines`.

## [v12.10.6] - 2024-06-19

### Fixed

- Updated `optimum` to `>=1.20.0` as `1.19.x` is incompatible with newer `transformers`
  versions.
- Updated `outlines` to `>=0.44.0` as this fixes an error in evaluating NorwAI models.

## [v12.10.5] - 2024-06-12

### Changed

- Remove almost all upper version bounds on dependencies. This makes it easier to be
  compatible with the `scandeval` package, with the risk of potentially introducing bugs
  when new dependency versions appear. We will monitor this risk and see if this is the
  way to go.

### Fixed

- Update `vllm` to `>=0.5.0`, `outlines` to `>=0.0.37` and `tiktoken` to `>=0.7.0`,
  which now resolves the dependency clash between the three of them.
- When detecting the `outlines` version we expected it to consist of integers, but we
  now accept strings as well (for development versions, say).

## [v12.10.4] - 2024-06-03

### Fixed

- Access to the evaluation datasets were shut down by Hugging Face again. It has now
  been restored.

## [v12.10.3] - 2024-06-03

### Fixed

- Access to the evaluation datasets were shut down by Hugging Face. It has now been
  restored.

## [v12.10.2] - 2024-05-30

### Fixed

- Correctly update logits processors and prefix allowed functions tokens functions for
  NER datasets when starting generation.
- We now use logprobs for OpenAI models, as this is supported by the chat models now.
  This is used for all sequence classification based tasks, which currently comprise of
  sentiment classification, linguistic acceptability, knowledge and common-sense
  reasoning. This fixes some incorrect evaluations of the newer GPT-4-turbo and GPT-4o
  models, as they tend to output things like "Sentiment: positive" rather than simply
  "positive".

## [v12.10.1] - 2024-05-28

### Fixed

- Now recognises the metadata for the new GPT-4o models correctly. Currently there is a
  version clash between `vllm` and `tiktoken`, meaning that one needs to manually
  upgrade `tiktoken` to evaluate GPT-4o - an informative error message notes this to the
  user now in that case.
- Number of generated tokens for sequence classification tasks has been changed back to
  1 (from 3). This makes no difference to open source models, as we only use the
  logprobs from the first token anyway, but this makes a big difference on multiple
  choice QA tasks for OpenAI models, as some of them might output things like "a is
  correct" rather than simply "a". Since we're using word edit distance to the labels,
  this might accidentally cause the final prediction to be different from "a".
- An error in `outlines<=0.0.36` meant that NER evaluations were near-random.
  Unfortunately, due to a strict `outlines` requirement in `vllm`, we cannot enforce
  `outlines>0.0.37` (see
  [this vLLM PR for a future fix](https://github.com/vllm-project/vllm/pull/4109)). For
  now, to prevent faulty evaluations, we raise an error, asking the user to manually
  upgrade `outlines` if they have an old version.

## [v12.10.0] - 2024-05-08

### Changed

- Update `autoawq` to `>=0.2.5,<0.3.0`, as it now doesn't have a dependency clash with
  `transformers`.
- Update `vllm` to `>=0.4.2,<0.5.0`, to support new models (such as Phi-3).
- Update `torch` to `>=2.3.0,<3.0.0`, as this is required by `vllm`.

### Fixed

- When overriding benchmark configuration parameters in `Benchmarker.benchmark` then
  these overridden parameters are now correctly used when building datasets.
- When a generative model was benchmarked on a NER task followed by another task, the
  structured generation wasn't set up correctly, as we're not re-initialising the model
  since v12.8.0. We now ensure that the logits processors are re-built for every
  dataset.

## [v12.9.1] - 2024-04-30

### Fixed

- Disables the prefix caching of vLLMs, as it has not been implemented with sliding
  window attention yet, causing re-initialisation errors.
- Updates `vllm` to `>=0.4.1,<0.5.0`, as this fixes an issue with benchmarking freezing.

## [v12.9.0] - 2024-04-26

### Changed

- Update `optimum` dependency to `>=1.19.1,<2.0.0`, as it is now compatible with
  `transformers>=4.40.0,<4.41.0`.

### Fixed

- Pin `vllm` to `v0.4.0`, since `v0.4.1` has breaking changes and is causing issues with
  flash attention.
- Catch vLLM error when prefix caching is set for models with sliding window attention,
  as this is not supported yet in vLLM.

## [v12.8.0] - 2024-04-23

### Changed

- Updated `vllm` to `>=0.4.0,<0.5.0`, which both fixes an issue with multi-gpu
  benchmarking as well as supporting more models.
- Updated `transformers` to `>=4.40.0,<4.41.0`, to support more models.
- Removed the `olmo` extra, as it is now included in `transformers`.
- Downgraded `outlines` to `v0.0.34` as any newer version is currently incompatible with
  `vllm`. This will be changed back to newer versions when
  [this vLLM PR](https://github.com/vllm-project/vllm/pull/4109) has been merged and
  released.

### Fixed

- Now does not reload generative models between each evaluation. This both saves some
  evaluation time, but it also prevents a bug when using multiple GPUs.
- Handle the change from having `float` logprobs in vLLM to the new `Logprob` objects.

## [v12.7.0] - 2024-04-19

### Added

- Added a script to evaluate human performance on datasets. This is a Gradio app which
  can be run using the command `human_evaluate --annotator-id <id>`, where
  `annotator-id` is the ID of the human annotator (from 0 to 10, inclusive). They will
  then annotate their answers for validation splits from the iteration corresponding to
  their annotator ID. All of the annotated results will be stored to
  `scandeval_benchmark_results.jsonl`, as usual - note here that this will create a
  single `human` entry, where multiple annotators will count as multiple iterations for
  the same `human` model.

### Fixed

- If a model has a very small maximal context length in its tokeniser configuration then
  we ignore this value and instead use the default value.
- When a model is generative then we use default context length to be 32,768.
- Now ensures that we use mixed precision when CUDA is available, as this is required by
  Flash Attention.
- By default we only use flash attention for generative models, as it leads to errors
  with several encoder models.
- Add missing OpenAI models to the model cache, to checking model existence when no
  OpenAI key is specified.
- Only imports from the `openai` package if it has been installed.
- Improved detection of the end-of-chat tokens for instruction tuned models, which
  previously caused errors when evaluating some instruction tuned models.
- Loading of a pretrained model configuration from the Hugging Face Hub failed when the
  model is gated and when the `cache_dir` is specified in `AutoConfig.from_pretrained`.
  We now do not set that argument if the model is gated, as a temporary fix.

## [v12.6.1] - 2024-04-11

### Fixed

- Changed vLLM inference parameters to limit the GPU memory usage during evaluation,
  which makes it possible to evaluate larger models on the same hardware as previously.
  Concretely, the `gpu_memory_utilization` has been raised from 0.9 to 0.95,
  `enforce_eager` is set to True, the `max_model_len` has been reduced from (at most)
  10,000 to (at most) 5,000. See
  [this issue](https://github.com/ScandEval/ScandEval/issues/383) for an overview of
  maximum amount of tokens in each dataset (as of v12.6.0 of ScandEval).
- Removed 1 sample from the Swedish sentiment classification dataset SweReC which was
  abnormally long, to keep the maximum amount of tokens in the samples below 5,000.
  Replaced the outlier sample with a new one.
- The number of allowed generated tokens for the Danish summarisation dataset
  Nordjylland News was mistakenly set to 128, compared to 256 for all other
  summarisation datasets. This has been fixed now.
- Now correctly detects if `autoawq` should be installed, when evaluating an AWQ model.
- Reduced `transformers` dependency to `4.38.x` again, as `autoawq` requires this.
- Do not use BitsAndBytes quantisation if the model is already quantised.

## [v12.6.0] - 2024-04-10

### Changed

- Updated `transformers` dependency to `>=4.39.3,<4.40.0`.

### Fixed

- Updated cached OpenAI model metadata.
- When loading local models we now more robustly detect the task of the model (i.e.,
  whether it is a generative model, encoder model or sequence-to-sequence model). This
  previously prevented evaluation of some local models.
- When detecting whether a local model exists, we now also look for the existence of
  `*.safetensors` files.

## [v12.5.3] - 2024-04-05

### Fixed

- The speed benchmark for OpenAI models was extremely slow, due to an issue with the
  tokenizer. This has been fixed now.

## [v12.5.2] - 2024-04-04

### Fixed

- Now using the same label order in the NER task as is in the dataset configuration.
  From v12.1.0 and onwards these were updated to sorting the labels, but this has
  resulted in significantly worse performance.
- Added GPT-4-turbo name variations to cached OpenAI model IDs. This means that we'll be
  able to see if a model ID should be an OpenAI model, without an OpenAI API key.

## [v12.5.1] - 2024-04-03

### Security

- Now uses an access token to access datasets, allowing the datasets to not be publicly
  available on the Hugging Face Hub.

## [v12.5.0] - 2024-04-02

### Added

- We now support evaluation of quantised models, such as GPTQ and AWQ, when the vLLM
  backend is being used (the default).

### Fixed

- Move tensor to the correct device when benchmarking seq-to-seq models (#363). Thanks
  to @ThomasKluiters for this contribution! :tada:
- Deals with the case where an instruction tuned model does not use any special token at
  the end of the chat, such as `<|im_end|>`. This holds for, e.g., Qwen models.
- Better auto-detection of pipeline tag for models on the Hugging Face Hub, in case the
  tag is not manually set.

## [v12.4.0] - 2024-03-27

### Added

- Support for Azure OpenAI models! These can now be benchmarked as with any other model,
  where either the environment variables `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`
  and `AZURE_OPENAI_API_VERSION` need to have been set, or alternatively through the
  `--azure-openai-api-key`, `--azure-openai-endpoint` and `--azure-openai-api-version`
  arguments. Thanks to @BramVanroy for all the help regarding the implementation of this
  :tada:
- We now use the new JSON mode for newer OpenAI models for the NER task, to ensure
  better JSON generation.
- If an error is thrown during generation with an OpenAI model, which for instance
  happens when the prompt is caught by the content filter, then we simply return a blank
  string instead.

### Changed

- Updated `outlines` dependency to v0.0.37, which can now correctly deal with a larger
  batch size when integrated with vLLM. This results in faster NER evaluation.

### Fixed

- Move models to the device before running any inference with it, as this causes issues
  when flash attention is enabled.
- When benchmarking instruction tuned models, we now ensure that generation stops when
  the end-of-chat token is reached (such as `<|im_end|>` and `[/INST]`). This had a
  negative performance impact on question answering and summarization, but the remaining
  tasks were not affected.

## [v12.3.2] - 2024-03-19

### Fixed

- There is an issue with the underlying `outlines` package that we use for structured
  generation, where many of the generations stop prematurely when the batch is too
  large. We fix this temporarily by lowering the batch size from the entire dataset to
  the standard 32 when vLLM is used for NER tasks. This will be changed back when the
  bug is fixed. Follow the progress in
  [this `outlines` issue](https://github.com/outlines-dev/outlines/issues/757).
- Issue when checking if the `openai` extra needed to be installed, or when the
  `OPENAI_API_KEY` needs to be set.
- Setting `add_prefix_space=False` caused an error during the loading of some
  tokenizers. To fix this, we only supply the `add_prefix_space` keyword argument during
  the loading of the tokenizer if it is True.

## [v12.3.1] - 2024-03-13

### Fixed

- An issue with Pydantic typing, causing initialisation of `Benchmarker` to throw an
  error.

## [v12.3.0] - 2024-03-13

### Changed

- Updated `outlines` dependency to `>=0.0.36,<0.1`. This fixes a race condition caused
  during evaluation of NER datasets and also includes integration with the
  `transformers` library. The existing hardcoded integration has now been removed in
  favour of the integration in that package.

## [v12.2.1] - 2024-03-12

### Fixed

- Now includes the `transformers` integration with `outlines` directly in the code,
  which caused issues as they weren't part of the newest `outlines` release. When it
  does get included then we will import these as before.
- When evaluating OpenAI models we now do not perform any structured generation, as we
  do not have access to the logits.

## [v12.2.0] - 2024-03-11

### Added

- Added the Icelandic common sense reasoning dataset Winogrande-is, being a manually
  translated version of the English Winogrande dataset. This also means that the
  HellaSwag-is dataset has been marked as unofficial, and will thus not automatically be
  included when benchmarking models on the Icelandic common sense reasoning task.

### Changed

- Updated `vllm` dependency to `>=0.3.3,<0.4.0`, which allows the benchmarking of the
  new Gemma and OLMO models, without the bug from vLLM v0.3.2.

### Fixed

- Do not show message regarding missing flash attention if CUDA is not available.
- Only use bfloat16 as quantisation compute type if it is available and that
  `torch_dtype` is set to "bfloat16" in the Hugging Face configuration - otherwise we
  use float16.
- Since flash attention is now enabled by default, some models couldn't be loaded due to
  them not supporting it. For these models, flash attention will now be disabled during
  model loading.
- Now uses a single GPU when finetuning, as previously evaluation would just freeze in
  this case. In the future we might support multi-GPU finetuning, but since encoder
  models usually doesn't require multiple GPUs, this is currently not prioritised.

## [v12.1.0] - 2024-02-29

### Changed

- Flash attention will now default to being used if `flash_attn` has been installed. If
  the `--use-flash-attention/no-use-flash-attention` hasn't been set and the
  `flash_attn` package hasn't been installed, then a logging message will be displayed,
  informing the user.
- Changed backend structured generation framework to `outlines` from
  `lm-format-enforcer`.

### Fixed

- Evaluating models on NER tasks used excessive amounts of memory and took very long.
  This was due to a bug in vLLM v0.3.2, and will be fixed in vLLM v0.3.3. We thus forbid
  v0.3.2, making it fast again, and we'll remain compatible with the new v0.3.3 when it
  is released.
- A name clash has been fixed, which caused the MMLU-no dataset to not be run when
  running all Norwegian datasets.

## [v12.0.0] - 2024-02-26

### Added

- Now automatically uses multiple GPUs when evaluating generative models with vLLM.
- Now allows "unofficial" datasets, which are datasets which are not included on the
  official leaderboards and models will only be benchmarked on them if they have been
  explicitly set using the `--dataset` argument (or `dataset` argument if using the
  `Benchmarker` API). This allows the inclusion of more datasets, without bloating the
  evaluation time of "official" evaluations, as well as removing the need to remove old
  datasets when they are replaced by newer ones.
- The following datasets have been added as unofficial, all datasets that used to be
  part of ScandEval but has since been replaced:
  1. ARC-da
  2. ARC-no
  3. ARC-sv
  4. ARC-is
  5. ARC-de
  6. ARC-nl
  7. ARC
  8. DaNE
  9. WikiANN-fo
- A more informative error message is now being thrown if additional arguments need to
  be supplied to evaluate the model, such as
  `--trust-remote-code`/`trust_remote_code=True`.
- When determining a model's maximum sequence length, we now also look at the
  `max_sequence_length` attribute of the Hugging Face model configuration.

### Changed

- Computation of the BERTScore metric for summarisation tasks are now using the device
  stated in the benchmark config, making the metric computation significantly faster if
  a GPU is being used. This defaults to processing 32 samples at a time, which is
  reduced if OOM errors occur. If OOM errors occur with a batch size of 1 then the
  scores are computed on CPU, as before.
- Updated `transformers` dependency to `>=4.38.1,<4.39.0`, and `vllm` dependency to
  `>=0.3.2,<0.4.0`. This allows the benchmarking of the new Gemma and OLMO models.
- When using the `Benchmarker` API, the `save_results` argument now defaults to True.
- The `Benchmarker.benchmark` method now only returns the list of benchmark results from
  the given run, rather than all historic benchmark results as well.
- The framework now defaults to using a Hugging Face Hub token when accessing models, if
  available.

## [v11.0.0] - 2024-02-16

### Added

- Added arguments to `Benchmarker.benchmark` (or simply `Benchmarker.__call_`),
  corresponding to the same arguments during initialisation. The idea here is that the
  default parameters are set during initialisation, and then any of these can be changed
  if needed when performing a concrete evaluation, without having to re-initialise the
  `Benchmarker`.
- Added the Danish knowledge datasets `danske-talemaader` and `danish-citizen-tests`.
  Both are multiple choice datasets, where the first one tests knowledge about Danish
  idioms, and the second one tests knowledge about the Danish society. These replace the
  machine translated MMLU-da dataset.
- Added a `--num-iterations` flag (`num_iterations` in the Python CLI), which controls
  the number of times each model should be evaluated, defaulting to the usual 10
  iterations. This is only meant to be changed for power users, and if it is changed
  then the resulting scores will not be included in the leaderboards.

### Changed

- The default value of the languages are now all languages, rather than only Danish,
  Swedish and Norwegian.
- Changed all summarisation datasets to use one few-shot example (some were set to 2),
  and increased the maximum amount of generated tokens to 256 rather than the previous
  128, since many of the gold standard summaries are around 200 tokens.

### Fixed

- There was an error caused if an old version of the `openai` package was installed and
  if the `scandeval` package was checking if a model exists as an OpenAI model. Now an
  informative error is thrown if the model is not found on any available platforms, as
  well as noting the extras that are missing, which prevents the package from checking
  existence on those platforms.
- Changed the prompt for the English sentiment classification dataset SST5, where it
  previously stated that the documents were tweets - these have now been renamed to
  "texts".
- Correctly assess whether the `openai` extra should be used, which made it impossible
  to benchmark OpenAI models.
- Disabled `lmformatenforcer` logging, which happens in the rare case when we're
  few-shot evaluating a model on NER and there are no JSON-valid tokens to generate.

### Removed

- Removed all machine translated ARC datasets, as they had a near 100% correlation with
  the machine translated version of the MMLU datasets.

## [v10.0.1] - 2024-02-12

### Fixed

- A prefix space was added to labels in sequence classification tasks that automatically
  adds a prefix space (such as Mistral). We now check for this and ensure to only
  manually add prefix space to models that don't automatically do this (such as the Yi
  models).

## [v10.0.0] - 2024-02-12

### Added

- Now throws a more informative error when attempting to benchmark a non-generative
  model on a generative task.

### Changed

- Many dependencies are now optional, to make the package less bloated. These extras are
  `jax`, for models based on the JAX framework, `generative` for evaluating generative
  models, `olmo` for models based on the OLMO architecture, `openai` for evaluating
  OpenAI models, and `all` to install all of them.
- Updated many dependencies. In particular now uses `openai` version 1.x.x, which
  required some changes to the code base as they changed their API.
- Changed the `--dataset-task` CLI argument (`dataset_task` in the Python API) to
  `--task` (`task`). This is now the preferred way to choose what to benchmark a model
  on, rather than remembering all the names of the datasets. E.g., to benchmark a model
  on all Danish question-answering datasets, we call
  `scandeval -m <model_id> -l da -t question-answering`. All the names of the tasks is
  shown in `scandeval --help`.
- Renamed the `--no-ignore-duplicates` to `--force` (shorthand: `-f`), which _forces_
  the evaluation, meaning that it evaluates the model even if it has previously been
  evaluated.
- Renamed the `--model-id` to `--model`.

### Fixed

- Error when encoding a batch of size 1 with OpenAI models.
- Error when benchmarking OpenAI models on MacOS due to the `tiktoken.Encoding` object
  not being picklable.
- Fixed an issue with OOM errors when changing from benchmarking one generative model to
  another.
- Now allows loading tokenisers that require remote code, if `--trust-remote-code` has
  been set.
- Fixed an issue where the `max_sequence_length` parameter in the Hugging Face model
  configuration wasn't used to determine the `max_model_len` parameter in the `vllm.LLM`
  initialisation, causing some models not being loaded in vLLM.
- An error occured if a tokenizer had no defined BOS token, which happens for some
  generative models. It is now set to be equal to the EOS token in that case.
- Fixed error related to the extraction of predicted labels in sequence classification
  tasks for generative models, which unfairly evaluated generative models that require a
  prefix space on the labels (which are most of them currently).

### Removed

- Removed the `-d` shorthand for `--dataset` in the CLI, to encourage the use of `-t`
  (`--task`) and `-l` (`--language`) instead.

## [v9.3.2] - 2024-02-05

### Fixed

- Using model revisions did not work with vLLM models - this has now been fixed. These
  revisions are specified using the '@' operator in the model ID, e.g.,
  `scandeval -m gpt2@main`.

## [v9.3.1] - 2024-01-31

### Fixed

- The prompts were not stripped correctly, causing bad evaluations for sequence
  classification tasks.

## [v9.3.0] - 2024-01-29

### Changed

- Now requires `transformers` versions `4.37.x`. As they often introduce breaking
  changes in minor versions, we now only allow a patch version difference and manually
  update to `4.38.x` when it comes out.
- Swapped primary/secondary metrics for the multiple choice tasks, where we now set MCC
  as the primary metric and accuracy and secondary. This is due to the fact that MCC
  handles class imbalance better.
- Removed speculative ngram sampling again, as `transformers` now requires the batch
  size to be 1, which doesn't make it any faster than normal.
- Swapped primary/secondary metrics for the multiple choice tasks, where we now set MCC
  as the primary metric and accuracy and secondary. This is due to the fact that MCC
  handles class imbalance better.
- Number of generated tokens for sequence classification tasks has been changed back to
  3 (from 1). This makes no difference to open source models, as we only use the
  logprobs from the first token anyway, but it _does_ make a difference to closed source
  models where the logprobs are not available (like OpenAI's chat models), as we're
  instead calculating word edit distance to the labels.

### Fixed

- Prevents FP16 overflow by using -1e3 instead of -1e9 for ~0% probability logprobs
  during generation with vLLM.
- Avoids excessive disk usage by not caching processed datasets to disk, as we are never
  using the cached versions anyway.
- We now only strip the prompts if the model's tokenizer includes a prefix space when
  tokenizing the labels.
- When testing a model's maximum sequence length, we put dummy inputs into them. This
  causes errors if the dummy inputs are one of the special tokens. Since the special
  tokens have not always been set up in the tokenizer, we instead rely on a heuristic
  that the 100th token ID is not a special token.
- An import depended on `vllm`, which is not installed on non-Linux devices, causing an
  `ImportError`. This has now been removed.
- Fixed an issue where structured generation wasn't triggered when vLLM wasn't
  available.

## [v9.2.0] - 2024-01-24

### Added

- Added (the English) datasets MMLU, ARC and HellaSwag, as well as Norwegian and
  Icelandic translations of it. Now the `knowledge` and `common-sense-reasoning` tasks
  are covered in all supported languages except Faroese (i.e., da, sv, no, is, de, nl &
  en).
- Now uses speculative ngram sampling for text generation when vLLM is not available.
  This has no effect on performance and increases evaluation speed by 3x on generation
  heavy tasks like NER and summarization.
- Added structured generation for the NER task, which enables the models to (almost)
  always output correct JSON, separating the NER capabilities from the JSON
  capabilities. JSON can be tested separately in a (future) coding benchmark.
- Now adds `scandeval_version` to the output JSONL results, to make it easier to
  determine when outdated results need re-benchmarking.

### Changed

- Swapped primary/secondary metrics for the NER task, as the `MISC` tag varies too much
  from dataset to dataset to be meaningful as a primary metric. Now uses micro-average
  F1-score across all tags except the `MISC` tag as a primary metric.

### Fixed

- There was a bug where all models were removed from disk prior to benchmarking. This
  will now only happen if the `--clear-model-cache` flag is set.
- The `vllm` package cannot be installed when CUDA is not available - this is now
  neither installed nor used when this is the case, and generative few-shot evaluation
  is done using the `transformers` package rather than `vllm`.
- Previously `temperature` was wrongly not set for vLLM and OpenAI models, instead
  defaulting to their 1.0 values. This was due to the fact that this is set in
  `transformers` using the `do_sample=False` argument, which doesn't transfer to the
  other libraries. This has now been set to 0.0.
- Now catches OpenAI `InvalidRequestError`s.
- Removed overly long or repetitive samples in the multiple choice datasets, which
  caused errors when evaluating OpenAI models on them.
- Now sets the `top_k` parameter in the vLLM `SamplingParams` based on the value it has
  in the `GenerationConfig`. This caused a discrepancy, as vLLM defaulted to -1 and
  `transformers` to 50.
- When loading a model using `transformers` then the quantized compute dtype is now
  correctly set to either `bfloat16` or `float16`, depending on the GPU available,
  rather than the previous `float32`. This does not affect generation performance.
- Fixed formatting of summarization metrics.
- Removed print output from `bert_score` during summarization metric computation.
- Now clears GPU memory properly after finishing the benchmark of a generative model
  with vLLM.

## [v9.1.2] - 2024-01-16

### Fixed

- When checking if a model has already been benchmarked, we only care about the
  `few_shot` parameter if the model is generative.

## [v9.1.1] - 2024-01-15

### Fixed

- Now adds a `generative` key to the logged results, to enable parsing few-shot
  evaluated models correctly when building leaderboards.

## [v9.1.0] - 2024-01-14

### Changed

- Now only stores the top-10 log probabilities of generated tokens when the generation
  length is less than 8 tokens. Also now keeps separate caches for each (model, dataset)
  combination, where it previously had a single cache for each model. Both of these help
  reduce the memory usage of the model output cache.
- Optimised cache saving/loading a bit, making the waiting time in between iterations
  slightly shorter.
- Removes the model output cache for a (model, dataset) combination when the
  benchmarking of the model on the dataset finishes successfully. Also removed indents
  in model output cache JSON files. Both of these help reducing the disk space used on
  caching.

### Fixed

- Only require generative models to output logprobs if the dataset is of a task that
  requires it. This caused the benchmarking to use excessive memory when benchmarking
  datasets that require long generative outputs, such as NER.

### Removed

- Removed some vLLM logging.

## [v9.0.0] - 2024-01-12

### Added

- Now caches the completions of open source generative models, which effectively makes
  benchmarking of these ~33% faster. We cannot store all logits for storage reasons (it
  quickly gets >100GB in that case), so we instead store the top-100 logits for each
  generated token, but only if the generated sequence is shorter than 50 tokens. We thus
  assume that (a) these are the only logits needed, and (b) that the generations don't
  change. We argue that (a) is the case since we only use the logits in classification
  tasks, in which case we only use the first token anyway. Further, since we're using a
  temperature of 0 anyway, the generations will be as close to deterministic as possible
  (up to small rounding fluctuations of logits, which is negligible). This is a breaking
  change, since it is not compatible with the previous way we cached OpenAI model
  outputs.
- Added a new `--clear-model-cache` flag, which removes the cached models after
  finishing the benchmarking of each model, to save disk space. This doesn't remove the
  cached model outputs or datasets.
- Added the following new datasets:
  - `fone`, a Faroese NER dataset, which replaces the previous `wikiann-fo` dataset.
  - `dansk`, a Danish NER dataset, which replaces the previous `dane` dataset.
  - `norquad`, a Norwegian question answering dataset, which replaces the previous
    `scandiqa-no` dataset.
  - Danish, Swedish, German and Dutch versions of the MMLU, ARC and HellaSwag datasets,
    testing knowledge and common sense reasoning of generative models. These have been
    machine translated by the University of Oregon using GPT-3.5-turbo. Machine
    translation is not adequate, of course, so see this as a first version of these
    kinds of evaluations, to get some benchmarks going asap.
  - `squad-nl`, a Dutch extract question answering dataset, which is a machine
    translated version of SQuAD-v2. As with the datasets mentioned above, this is meant
    as a first version of a Dutch QA dataset, until we have a better one available.
- Added `--only-validation-split` flag, which only benchmarks the model on the
  validation split, which is 5-10x smaller than the test split (depending on the
  dataset). This is especially useful with paid models like OpenAI models. The value of
  this flag is stored in the benchmark results, so this will be visible on leaderboards.
- Now uses vLLM as the underlying engine for few-shot evaluating generative models,
  which drastically improves the evaluation speed, as well as requiring less GPU memory.

### Changed

- Now compatible with`transformers >= 4.36.2`, and this is required now as they have
  changed their generation API in a breaking manner.
- Now removes all newlines from texts in the summarization task, where previously these
  were merely "squashed" to single newlines. This makes the separation of few-shot
  examples for generative models easier.
- Also removes newlines from the NER task, where these were not removed at all
  previously.
- Now doesn't force ASCII characters in the NER task for generative models, making the
  target JSON dictionary more consistent with the input text.
- If a model is stored in the Safetensors format on Hugging Face Hub, then we read out
  the number of parameters directly from those files. This results in more accurate
  parameter counts as opposed to loading in the model in 4-bit and counting manually.
- Samples with excessively short or long texts have been removed.
- Adjusted number of few-shot examples in datasets to ensure that the resulting prompt
  is at most ~3000 tokens long.
- When timeout errors occur when loading a model then we will try again at most 5 times
  now, where previously we would attempt to re-load it indefinitely.

### Fixed

- Removed `text2text-generation` temporarily from the tags defining generative models,
  since we do not support the benchmarking of these yet. This will be added back in as
  soon as we support them.
- Now catches `OSError`s when loading Hugging Face model configurations, which happen
  when there is no `config.json` file in the model repo.
- When sampling few-shot examples for question answering tasks we previously sampled
  among examples with context length less than 1024 characters, to keep the prompt
  short. This is too small for some datasets, so now we dynamically set this threshold
  based on the dataset itself, starting from 512 and doubling until we have at least the
  number of desired few-shot examples to choose from.
- Now only sets `torch_dtype` is CUDA is available, as otherwise errors are caused.
- Previously text generation in a batch would be stopped if any of the samples in the
  batch reached the stopping criteria, causing a lot of incomplete completions. Now the
  model continues to generate text until the entire batch is complete, and the excess
  generation is removed afterwards.
- When benchmarking encoder models on QA tasks the contexts are split up if they exceed
  the model's context length. The stride value used caused errors in rare cases where
  the model's maximum context length was really small (128). This has been fixed now.
- Now sets `ignore_mismatched_sizes` when loading models if the model cannot be loaded
  otherwise. This previously caused some issues when loading certain models.
- Fixed bug where some encoder models did not work properly when loaded in with FP16
  mixed precision due to overflow. We now load in models with BF16 as these have a
  larger range, but fall back to FP16 if BF16 is not available. If both lead to overflow
  then we attempt again with full FP32, and lastly throw an informative error and block
  evaluation if the overflow persists.
- When few-shot evaluating models on NER tasks, we are now more lenient towards the
  generated model output. Instead of taking the output as-is, we are now extracting the
  first dictionary (enclosed in curly brackets), as well as replacing all single
  apostrophes (') with double ones (").
- If a model is already pre-quantized then we will not attempt to quantize it as well.

## [v8.2.1] - 2023-12-20

### Fixed

- Removed the non-existent IsReC, FoReC and FoQA datasets.

## [v8.2.0] - 2023-12-20

### Added

- Added the following new datasets:
  - `sb10k`, a German sentiment classification dataset.
  - `dutch-social`, a Dutch sentiment classification dataset.
  - `sst5`, an English sentiment classification dataset.
  - `germeval`, a German NER dataset.
  - `conll-nl`, a Dutch NER dataset.
  - `conll-en`, an English NER dataset.
  - `scala-de`, a German linguistic acceptability dataset.
  - `scala-nl`, a Dutch linguistic acceptability dataset.
  - `scala-en`, an English linguistic acceptability dataset.
  - `nqii`, an Icelandic extractive question answering dataset.
  - `germanquad`, a German extractive question answering dataset.
  - `squad`, an English extractive question answering dataset.
  - `cnn-dailymail`, an English summarization dataset.

### Fixed

- Fixed bug with question answering benchmarking when the answer was a proper subset of
  the first token in the context, causing errors when benchmarking some models.
- Some models have been stored in mixed precision as well as containing an
  implementation of layer normalisation which is incompatible with such mixed precision.
  When loading models we now only load in mixed precision if `torch_dtype` has been
  specified in the Hugging Face model configuration (as with the Mistral model, for
  instance).
- When sampling examples to use in few-shot prompts in a sequence classification, we
  previously required that the samples are stratified with respect to the labels. This
  caused an issue if the dataset did not contain all labels, so now we only stratify
  with respect to the labels present in the dataset.
- When few-shot benchmarking on question answering datasets we previously only used the
  samples whose contexts were at most 512 characters long. This turns out to be too few
  for `germeval`, so this has been upped to 1024.

## [v8.1.0] - 2023-12-04

### Added

- Now added support for text-to-text tasks, which include tasks such as abstractive
  summarization, abstractive question-answering and translation. These can only be
  benchmarked with generative models. In this release, this includes the following
  datasets:
  - `nordjylland-news`, a Danish summarization dataset based on news articles.
  - `swedn`, a Swedish summarization dataset based on news articles.
  - `no-sammendrag`, a Norwegian summarization dataset based on news articles.
  - `rrn`, an Icelandic summarization dataset based on news articles.
  - `mlsum`, a German summarization dataset based on news articles.
  - `wiki-lingua-nl`, a Dutch summarization dataset based on WikiHow articles. These are
    all of the task `summarization`, meaning that they can also all be run using
    `scandeval --dataset-task summarization --model-id <model_id>`.
- A `--use-flash-attention` flag has been added, which enables Flash Attention 2.0,
  which is required by some models, such as Mistral-based ones. If `flash-attn` has not
  been installed then an informative error message will be raised. Thanks to @peter-sk
  for this contribution! :tada:

### Changed

- Now uses 8-bit AdamW whenever CUDA is available, as opposed to regular AdamW.
  Experiments shows that this does not affect benchmarking performance, but reduces
  memory usage and thus allows benchmarking of larger models

### Fixed

- A bug was removed which caused some overlap between the dataset splits of the ScandiQA
  datasets.
- Now allows loading in models in the data type that they were trained in, which
  previously caused errors if they weren't trained in float32.

## [v8.0.0] - 2023-11-29

### Added

- Support for few-shot evaluation of decoder models, both from the Hugging Face Hub and
  OpenAI models. This currently happens automatically when specifying a generative model
  from the Hugging Face Hub, and with all OpenAI models.
- Now stores model caches in separate directories, enabling parallel evaluations. Thanks
  to @KennethEnevoldsen for this contribution! :tada:
- Added `--device` argument to the CLI, which can be used to overwrite the automatic
  detection of device (CPU, CUDA GPU, MPS GPU, TPU) to use.
- Added `--trust-remote-code/--no-trust-remote-code` argument to the CLI, as some models
  require this flag to be loaded. It defaults to `False` for security reasons, however.
- Added `--load-in-4bit/--no-load-in-4bit` argument to the CLI, which can be used to
  overwrite the automatic 4bit loading of models. By default only generative models will
  be loaded in 4bit, and only if a CUDA GPU is available, as this is required by the
  underlying `bitsandbytes` package.
- Now manually adjusts the maximum sequence length of a model to ensure that the
  reported maximum length is correct.

### Changed

- Now only supports Python 3.10 and above.
- Changed the variation in the speed benchmark. Rather than using a fixed length
  document and computing iterations per second, it now uses varied length documents and
  computes tokens per second. This also has the added benefit of being able to better
  compare models with varying level of maximum sequence lengths. Further, it now uses
  GPU rather than CPU to accomodate 4-bit models, as these cannot be run on CPU.
- Changed the `--model-framework` argument to `--framework`.
- Changed the `--use-auth-token` and `--auth-token` arguments to `--use-token` and
  `--token`, reflecting the same change in the `transformers` package.
- Now reports all model parameters, rather than just the trainable ones.
- Now uses 8-bit AdamW optimizer when CUDA is available rather than the default AdamW,
  to save memory when working with larger models.

### Removed

- Previously generative models had their maximum sequence length altered by subtracting
  their padding token ID. This is not needed anymore and have been removed.

### Fixed

- Handles timeouts better now, when fetching models from the Hugging Face Hub. Instead
  of simply throwing the error, cancelling the benchmarking process, it simply tries
  again until the connection is up again.
- Some models output both logits and hidden states, which caused unnecessary
  out-of-memory issues. This is now handled using the `preprocess_logits_for_metrics`
  argument in `Trainer`.
- Now catches errors while loading model configurations.

## [v7.1.1] - 2023-07-01

### Fixed

- The feature names of the NER datasets have been changed, so the code have been updated
  to reflect this.

## [v7.1.0] - 2023-05-15

### Added

- Added support for the NorBERT3 models.

## [v7.0.0] - 2023-05-13

### Changed

- Now uses PyTorch 2.0, which (among other things) includes more control over the MPS.
  This means that MPS out of memory errors will now be caught and dealt with like CUDA
  out of memory errors, and we clear the MPS cache in between runs.

### Fixed

- Ensure that `type_vocab_size` is not changed if it was previously set to 0. This
  caused issues for some models when benchmarking question answering tasks.

## [v6.3.0] - 2023-04-12

### Added

- Now added support for benchmarking local models in the Hugging Face format (i.e.,
  saved with the `save_pretrained` method). This automatically detects the framework
  based on the file extension, but can also be set using the new `--model-framework`
  argument. Thanks to @peter-sk for implementing this! :tada:

### Fixed

- Now handles word-token alignment properly with SentencePiece tokenisers, which caused
  some models not being able to be benchmarked on token classification tasks.
- Now handles UNK tokens during word-token alignment, where it locates the word that is
  being tokenised into the UNK token, extracting the original value of the UNK token and
  replacing the token by that value.

## [v6.2.4] - 2023-03-10

### Fixed

- If the Hugging Face Hub is down, throwing a `HfHubHTTPError`, then catch it, wait 30
  seconds, and try again.
- Now always fixes the `model_max_length` attribute of the tokenizer, to prevent index
  errors during finetuning.

### Changed

- Changed `raise-error-on-invalid-model` to `raise-errors`. The flag now raises all
  errors instead of skipping the model evaluations, which can be used for debugging.

## [v6.2.3] - 2023-02-27

### Fixed

- Ensure that the `max_position_embeddings` fix from v6.2.2 only occurs if the tokenizer
  has a padding token, as this is used to set the `model_max_length`.
- If a model only has a JAX model but also has tags on the Hugging Face Hub from another
  framework, then re-try the evaluation with `from_flax` set to `True`.

## [v6.2.2] - 2023-02-25

### Fixed

- If `max_position_embeddings` is smaller than any of the context lengths specified in
  `model_max_length` and `max_model_input_sizes` then we use that as the the
  tokenization max length. This avoids dimension errors related to truncation.

## [v6.2.1] - 2023-02-22

### Fixed

- Now does not include models with the word "finetuned" in their name when benchmarking
  all models. These can still be benchmarked if specified directly.

## [v6.2.0] - 2023-01-09

### Changed

- Does not include by default models which indicate in their name that they're using
  more than a billion parameters, such as `EleutherAI/gpt-j-6B`.

### Fixed

- Now sets the default language for the (upcoming) XMOD models.
- If a model's `token_type_embeddings` layer has size (1, ...) when benchmarking the
  model for question answering, it is expanded to size (2, ...) with the second row
  being randomly initialised. This is required as question answering tasks need a least
  two token type embeddings.
- Now catches `OSError` when loading tokenizers.

## [v6.1.1] - 2023-01-02

### Fixed

- Fixed error where some tokenizers did not have special token IDs registered.
- Now catches `JSONDecodeError` when loading tokenizers.
- Now catches `KeyError` when loading model configurations.

## [v6.1.0] - 2022-12-29

### Added

- Added model inference speed estimation benchmark. This can now be run by setting
  either `task` or `dataset` to "speed". E.g., `scandeval -m <model_id> -d speed` or
  `scandeval -m <model_id> -dt speed`. This runs 10 iterations of 100 model inferences
  on a document of length 2,600 (the document "This is a dummy document. " repeated 100
  times). The inference speed includes tokenization, and is powered by the `pyinfer`
  package.

## [v6.0.1] - 2022-12-28

### Fixed

- Added prefix space to DeBERTa models.
- Now automatically changes a model's `type_vocab_size` to at least 2 when benchmarking
  the model on question-answering tasks. This previously caused an error when a model
  config had it set to 1.

## [v6.0.0] - 2022-12-24

### Added

- Added support for decoder models such as the GPT-series.
- Added new Swedish sentiment classification dataset, SweReC, which is not aspect-based,
  contrary to the previous ABSAbank-Imm dataset. This dataset is a three-way
  classification task into the classical `positive`, `neutral` and `negative` classes,
  thereby establishing uniformity between the sentiment classification datasets in the
  different languages. The dataset comes from reviews from both se.trustpilot.com and
  reco.se, and has been created by Kristoffer Svensson as part of his Bachelor thesis
  "Sentiment Analysis With Convolutional Neural Networks: Classifying sentiment in
  Swedish reviews".
- Added historic BERT models from `dbmdz` as part of the default multilingual list.
- Added the `--batch-size` argument, which can be used to manually select a batch size.
  Must be among 1, 2, 4, 8, 16 and 32.

### Removed

- As SweReC is a drop-in replacement for ABSAbank-Imm, the latter has been removed from
  the ScandEval benchmark.

### Fixed

- Now deals with an issue with DeBERTaV2 models where `pooler_hidden_size` has been set
  to a value different to `hidden_size` in its configuration, which made it impossible
  to do sequence classification with the model. The former is now forced to be the same
  as the latter, fixing the issue.
- Now ensures that tokenizers, model configurations and metrics are cached to the
  ScandEval cache, rather than the default Hugging Face cache.
- Previously, if a model's context length was greater than 1,000 it would be reduced to
  512, since an unset context length results in a very large `model_max_length` value of
  the tokenizer. This conflicted with longformer-style models whose context length
  _actually_ was greater than 1,000, so now this upper bound has been increased to
  100,000.
- Now includes `sacremoses` as a dependency, as this is required by some tokenizers.
- Converted the `id` column in ScandiQA to a string, to avoid integer overflow errors
  during preprocessing.
- If there is a `torch` operation which does not have a deterministic component, then a
  warning will be issued instead of raising an error.

## [v5.0.0] - 2022-11-03

### Added

- A new argument, `ignore_duplicates` (or `--ignore-duplicates/--no-ignore-duplicates`
  in the CLI) further ignores an evaluation if it has previously been evaluated. This
  argument defaults to `True`.
- Now stores the task and the dataset languages to the evaluation file with each
  evaluation.
- Now stores model metadata to the `scandeval_benchmark_results` file. Currently, this
  includes the number of trainable model parameters, the size of the model's vocabulary
  and the model's maximum sequence length.

### Changed

- Evaluation results are now saved in a JSONL file instead of a JSON file, and results
  are appended onto the file after every evaluation.
- You can now specify your Hugging Face authentication token in the `use_auth_token`
  argument of `Benchmarker` rather than manually logging in with
  `huggingface-cli login`. In the CLI an authentication token can also be applied
  directly using the new `--auth-token` argument. If an authentication is provided in
  this way in the CLI, then there is no need to add the `--use-auth-token` flag.
- The "random" models have now been renamed to "fresh", to emphasise that they are not
  random, but instead randomly initialized.
- The fresh models are now task independent, meaning that `fresh-xlmr-base` will now
  adapt to the task at hand, rather than having to benchmark, e.g.,
  `fresh-xlmr-base-sequence-clf` and `fresh-xlmr-base-token-clf` separately.

### Fixed

- ScandEval now works on TPUs.
- Removed `bf16` precision, as it only works for some GPUs.
- Should output less `transformers` logging now.
- Models were previously loaded in twice in the beginning of a benchmark. They are now
  only loaded in once (but re-loaded during each of the 10 iterations to ensure that we
  are starting from the same point).
- Changed the model architecture of the `fresh-xlmr-base` from `Roberta` to
  `XLMRoberta`.
- The `--dataset-task` is now correctly filtering the datasets benchmarked.
- Some tokenizers are not adding special tokens, despite them having registered them.
  These are now manually added, to ensure a proper evaluation of the models.

### Removed

- Removed support for evaluating finetuned models, as the package was primarily used to
  benchmark pretrained models anyway, and the change in datasets means that many
  finetuned models would have been trained on (part of) the test sets, resulting in
  artificially large scores. For evaluation of finetuned models, please check out the
  `aiai_eval` Python package instead.

## [v4.0.2] - 2022-07-22

### Fixed

- Now garbage collects properly, where previously (from v4 onwards) the `model` and
  `model_dict` were not removed from memory after each run, potentially causing a memory
  leak.

### Added

- Added the `HuggingFaceHubDown` and `NoInternetConnection` exceptions, to give more
  information to the user when benchmarking fails.
- Added unit tests.

## [v4.0.1] - 2022-07-14

### Fixed

- Removed temporary printing of scores for each iteration.

## [v4.0.0] - 2022-07-14

### Added

- Compatibility with Apple Silicon. If no CUDA GPU is available then MPS GPUs will
  automatically be used, if available.
- Added the datasets `scala-da`, `scala-sv`, `scala-nb`, `scala-nn`, `scala-is` and
  `scala-fo`. These are all linguistic acceptability datasets, being a binary text
  classification where a sentence has to be marked as grammatically correct or not.
- New randomly initialised ELECTRA-small model available for benchmarking, simply set
  `model-id` to either 'random-electra-small-sequence-clf or
  'random-electra-small-token-clf'. The randomly initialised XLM-RoBERTa-base model is
  still available by replacing 'electra-small' with 'xlmr-base'.
- Added `--raise-error-on-invalid-model` (`-r`) flag which raises an exception if an
  invalid model is specified. By default this is off, meaning that it simply skips the
  model if it is invalid.
- Added `--model-language` (`-ml`) and `--dataset-language` (`-dl`), which can be used
  to specify the model/dataset languages to benchmark. The `--language` (`-l`) argument
  will now be used for both models and datasets, where the `--model-language` and
  `--dataset-language` will override `--language` for models/datasets if specified.
- Added `--use-auth-token`, which is a flag that can be used when evaluating private
  models on Hugging Face Hub. This requires that the user has logged in via the
  `huggingface-cli login` command.
- Added scripts used to create all the datasets used in ScandEval, to ensure full
  transparency.

### Changed

- Models are now evaluated every 30 training steps (corresponding to having processed
  960 training samples) rather than every epoch. This decreases benchmarking time
  significantly, as early stopping kicks in earlier if the model is not learning
  anything.
- All training splits of datasets have been truncated to 1,024 samples. This has
  multiple benefits:
  - Faster benchmarking
  - More reliance on pretraining data
  - Enables consistent comparisons between different languages on the same task.
- Now uses `warmup_ratio` rather than `warmup_steps`, to ensure that 10% of the dataset
  is used to warm up the learning rate.
- All CLI arguments now use hyphens (`-`) rather than underscores (`_`). For instance,
  the `--model_id` argument has now been changed to `--model-id`.
- Text classification datasets are now using Matthew's correlation coefficient as
  metric, following the GLUE custom.
- Now requires PyTorch 1.12.0 or newer, to ensure compatibility with Apple Silicon.
- Renamed the `Benchmark` class to `Benchmarker`.

### Deprecated

- Deprecated support for evaluating finetuned models, as the package was primarily used
  to benchmark pretrained models anyway, and the change in datasets means that many
  finetuned models would have been trained on (part of) the test sets, resulting in
  artificially large scores. For evaluation of finetuned models, please check out the
  `aiai_eval` Python package instead (under development).

### Removed

- Removed support for Python 3.7, as this was incompatible with support for Apple
  Silicon.
- Removed the Danish sentiment analysis datasets `twitter-sent`, `europarl` and `lcc`,
  and instead using only the `angry-tweets` dataset for this task.
- Removed datasets `dkhate`, `nordial` and `dalaj`, to ensure a larger amount of
  benchmark uniformity across languages.
- Removed all part-of-speech datasets from the benchmark, as there was too little
  variance among the scores to differentiate models properly.
- Removed all dependency parsing datasets from the benchmark, both to focus more on the
  semantic tasks as that's closer to what is being used in practice, as well as to
  reduce the benchmarking time, as these datasets took way longer to benchmark than the
  others, due to the high number of labels.
- Removed the `load_dataset` function, as all datasets can now be found on the Hugging
  Face Hub and can thus be loaded using the `datasets` package. All the datasets can be
  found at `https://huggingface.com/ScandEval`.

### Fixed

- Now disables tokenizer progress bars properly, using the
  `datasets.utils.disable_progress_bar` function.
- Many of the datasets contained duplicate entries. These have now all been fixed.
- The `--model-id` now works as intended, where previously one was forced to use the
  shortcut `-m`.
- Now correctly determines whether a NER dataset contains `MISC` tags. Previously this
  required that both `B-MISC` and `I-MISC` tags were present in the dataset, where it
  has now been changed to at least one of them.

## [v3.0.0] - 2022-04-19

### Changed

- During finetuning, the i'th model will only be evaluated on the i'th bootstrapped
  dataset. This ensures that there will always be 10 scores, no matter if we're
  finetuning or purely evaluating, which means that the confidence intervals will be
  more comparable.

### Fixed

- Now sets `seed` in `TrainingArguments` rather than setting it explicitly in PyTorch.
  This has the added bonus of ensuring that the `DataLoader`s used during training also
  uses this seed, ensuring better reproducibility.
- Initialises model parameters with (fixed) different seeds during every iteration, to
  ensure variability and reproducibility.
- Explicitly uses the PyTorch implementation of `AdamW` now, rather than the
  (deprecated) `transformers` implementation.
- Fixed an error when a tokenizer has `max_model_input_sizes` set, but it being empty.
  In this case, the default truncation length is set to 512.

## [v2.3.2] - 2022-02-11

### Fixed

- Fixed a bug where a model's framework and pipeline tag were indistinguishable, as they
  are both using the same `tag-white` tag now.

## [v2.3.1] - 2022-02-11

### Fixed

- Changed the `tag-red`, which referred to the HTML class containing the model
  framework, to `tag-white`. This caused models to not be benchmarkable, as their
  framework could not be determined.

## [v2.3.0] - 2022-01-20

### Added

- Specific branches/commits/tags can now be benchmarked, using the `@` delimiter. For
  instance, `scandeval -m model_id@commit_hash` will benchmark the model with model ID
  `model_id`, stored at commit with hash `commit_hash`. Thanks to @versae for
  contributing! :tada:

## [v2.2.0] - 2022-01-18

### Added

- Added more label synonyms for the DKHate dataset.

## [v2.1.0] - 2022-01-17

### Added

- Added support for `flax` models. Thanks to @versae for contributing! :tada:

## [v2.0.0] - 2022-01-07

### Fixed

- Changed the anonymisation procedure for the tweet datasets `angry-tweets` and
  `twitter-sent`, now replacing user names by @USER and links by [LINK].

## [v1.5.9] - 2021-12-14

### Fixed

- Now removing all empty documents from datasets, as well as catching `KeyError` when
  trying to remove empty documents from dataset.

## [v1.5.8] - 2021-12-13

### Fixed

- Now explicitly removing empty tokenisations from the dataset.

## [v1.5.7] - 2021-12-10

### Fixed

- Now catching _all_ `CUDA error` exceptions and treating them as running out of memory.
  No harm done if this is not the case, however, as the script will simply decrease the
  batch size until it reaches 1, and if CUDA errors persist then it will skip that
  benchmark.

## [v1.5.6] - 2021-12-10

### Fixed

- When benchmarking a token classification dataset with a model whose tokenizer does not
  have a fast variant yet, this raised an error as the `word_ids` method of
  `BatchEncoding` objects only works when the tokenizer is fast. In that case these word
  IDs are now computed manually. This can currently handle WordPiece and SentencePiece
  prefixes (i.e., `##` and `▁`), and will raise an error if the manual alignment of
  words and tokens fail.
- Catch the CUDA error `CUDA error: CUBLAS_STATUS_ALLOC_FAILED`, which in this case is
  due to OOM.

## [v1.5.5] - 2021-12-08

### Fixed

- Deal with CUDA OOM errors when they occur on a replica, when multiple cores are used.

## [v1.5.4] - 2021-12-08

### Fixed

- Remove reference to `trainer` when CUDA OOM error is dealt with.

## [v1.5.3] - 2021-12-08

### Fixed

- Only try to to merge the `id2label` and `label2id` conversions if the model is
  finetuned. This caused some errors when a model was not finetuned but somehow still
  had conversion dictionaries.

## [v1.5.2] - 2021-12-08

### Fixed

- Deal with models with tasks `feature-extraction` or `sentence-similarity` as if they
  were `fill-mask`, meaning assume that they are merely pretrained models, rather than
  finetuned.

## [v1.5.1] - 2021-11-27

### Fixed

- Fixed bug when evaluating a finetuned model.

## [v1.5.0] - 2021-11-26

### Changed

- Added progress bar description when evaluating models without finetuning them first.
- Lowered the package requirements to the earliest possible versions.

### Removed

- Removed support for TensorFlow and Jax models, due to them not working properly
  anyway. They might be included at a later point, properly.

## [v1.4.0] - 2021-11-25

### Changed

- Now also outputting aggregated metrics in the resulting
  `scandeval_benchmark_results.json` file. This `json` file now has keys `raw_metrics`
  and `total`, with `raw_metrics` containing the previous (raw) scores, and the value of
  the new `total` key has aggregated scores (means and standard errors).

## [v1.3.8] - 2021-11-25

### Changed

- All training/evaluation progress bars are now removed when they are finished, and the
  training progress bar has no total anymore, as it was misleading.

## [v1.3.7] - 2021-11-25

### Fixed

- Removed `transformers` logging during evaluation as well.

## [v1.3.6] - 2021-11-25

### Changed

- Now only updating the list of benchmarks in the `Benchmark` during initialisation, and
  also logs it. This should make subsequent calls to the `benchmark` method faster.

### Fixed

- Removed `transformers` logging properly.

## [v1.3.5] - 2021-11-23

### Fixed

- Set the number of warmup steps to be the intended one training set pass, where
  previously it was effectively 8x that amount, due to gradient accumulation.
- Added the NER label synonyms `OBJORG=ORG`, `LOCPRS=LOC`, `LOCORG=LOC` and
  `ORGPRS=ORG`.
- Explicitly added `numpy` to the `install_requires` list. This is normally not a
  problem, as it's a requirement for other required packages, but this depends on the
  order in which the requirements are installed. This avoids such errors caused by
  misordering the requirements.

## [v1.3.4] - 2021-11-11

### Fixed

- Indexing error during synonym setup of finetuned models.

## [v1.3.3] - 2021-11-11

### Fixed

- When a finetuned model has labels which are synonyms of each other, they are now
  properly treated as synonyms, where previously this caused the model to have
  misaligned `id2label` and `label2id` conversion dictionaries.

## [v1.3.2] - 2021-11-11

### Fixed

- Added the NER label synonyms `GPE_LOC=LOC`, `GPE_ORG=ORG`, `LOC/ORG=LOC`,
  `ORG/PRS=ORG`, `OBJ/ORG=ORG`, as Norwegian and Swedish models tend to use these.

## [v1.3.1] - 2021-11-11

### Fixed

- Fixed a bug in label synonyms when benchmarking a finetuned spaCy for NER.

## [v1.3.0] - 2021-11-11

### Added

- Added label synonyms for NER benchmarking, which will enforce a more fair comparison
  of finetuned NER models, if the models have been trained on datasets with different
  labelling (e.g., `Person` instead of `PER`).

## [v1.2.1] - 2021-11-11

### Removed

- Properly removed the Icelandic WikiANN-IS data files. It was removed from the package,
  but the underlying files were still lying in the repository.

## [v1.2.0] - 2021-10-15

### Added

- Added the Icelandic NER dataset MIM-GOLD-NER. This can now be loaded as `mim-gold-ner`
  in the `Benchmark` class and through the CLI.

### Removed

- Removed the Icelandic WikiANN-IS dataset, as this has now been replaced by the
  MIM-GOLD-NER dataset.

## [v1.1.3] - 2021-10-04

### Fixed

- Added truncation and padding when tokenising token classification datasets.

## [v1.1.2] - 2021-09-27

### Fixed

- Missing dependency parsing tags.

## [v1.1.1] - 2021-09-27

### Fixed

- Reduce validation batch size if CUDA runs out of memory, rather than only reducing
  training batch size.

## [v1.1.0] - 2021-09-13

### Added

- Added Icelandic and Faroese translations of the Norwegian `NoReC` sentiment analysis
  dataset. These can be loaded as `norec-is` and `norec-fo`, respectively.

### Changed

- When loading datasets with `load_dataset`, the result is now four dataframes, rather
  than dictionaries. As the data can be accessed in the same way as with dictionaries,
  this maintains backwards compatibility.
- If a finetuned NER model has been trained on NER tags not present amongst the ones in
  the dataset, then these are either converted to `MISC` tags (if these are present in
  the dataset) and otherwise `O` tags. This will make the benchmarking of finetuned
  diverse NER models more fair.

### Fixed

- There was an error when a SpaCy model was benchmarked on a dataset that it was not
  trained on. It now raises an appropriate `InvalidBenchmark` exception, and will be
  skipped in the CLI and with the `Benchmark` class.

## [v1.0.2] - 2021-09-09

### Fixed

- Replaced abbreviations with spaces, such as "o s v" in the SDT corpus, with their
  proper version "o.s.v.".

## [v1.0.1] - 2021-09-09

### Fixed

- The URLs for the `wikiann-is` and `wikiann-fo` were wrong and have been corrected.

## [v1.0.0] - 2021-09-09

### Added

- Added the Icelandic and Faroese WikiANN datasets, for NER evaluation. They can be
  loaded as `wikiann-is` and `wikiann-fo` in the CLI and via the `Benchmark` class.
- Added the Icelandic and Faroese parts of the Universal Dependencies datasets,
  containing POS and dependency parsing tags. They can be loaded as `idt-pos`,
  `idt-dep`, `fdt-pos` and `fdt-dep`, respectively.

## [v0.17.0] - 2021-09-09

### Added

- Added the Dataset for Linguistic Acceptability Judgments (DaLaJ) dataset, which is
  here used as a binary classification dataset, in which sentences have to be classified
  as correct Swedish or not. It can be loaded as `dalaj` in the CLI and via the
  `Benchmark` class.
- Added the ABSAbank-Imm dataset, which is an aspect-based sentiment analysis dataset in
  Swedish, namely, the sentiment towards immigration. The original dataset featured a
  floating point score between 0 and 5, which has been reduced to a classifical
  three-way classification (`negative`, `neutral` and `positive`). It can be loaded as
  `absabank-imm` in the CLI and via the `Benchmark` class.
- Added the POS and dependency parsing parts of the Swedish Dependency Treebank (SDT).
  They can be loaded as `sdt-pos` and `sdt-dep` in the CLI and via the `Benchmark`
  class.
- Added the Stockholm-Umeå corpus 3.0 (SUC 3.0), a Swedish NER dataset. It can be loaded
  as `suc3` in the CLI and via the `Benchmark` class.
- Added abstract `NerBenchmark`, `PosBenchmark` and `DepBenchmark` classes, to ensure
  uniformity.

### Changed

- Uniformised all the NER datasets. They now all only have the NER tags `PER`, `LOC`,
  `ORG` and `MISC`.
- Uniformised all the dependency parsing datasets. They now all only have the main
  dependency parsing tags, without the subtags (so `acl:cleft` has been changed to
  `acl`, for instance).
- Changed the columns in all text classification datasets to `text` and `label`, to make
  it more uniform.

## [v0.16.0] - 2021-09-07

### Fixed

- Upped the number index tokens for dependency parsing from 100 to 512. This will need
  to be done better in the future, but is a fix for now.

### Added

- Added the random models `random-roberta-sequence-clf` and `random-roberta-token-clf`
  to the default list of model IDs when benchmarking all models.

## [v0.15.1] - 2021-09-03

### Fixed

- The list of dependency tags in the `ndt-nb-dep` and `ndt-nn-dep` were wrong. They have
  now been changed to all the tags occurring in the training sets.
- The `europarl_sent` data folder has now been renamed to `europarl`, so that it can be
  loaded correctly with `load_dataset`.

## [v0.15.0] - 2021-09-02

### Added

- Added the Bokmål and Nynorsk POS and DEP parts of the Norwegian Dependency Treebank
  dataset (NDT). They can be loaded as `ndt-nb-pos`, `ndt-nn-pos`, `ndt-nb-dep` and
  `ndt-nn-dep`, respectively, from the CLI and the `Benchmark` class.

### Removed

- Removed the `EuroparlSubj` and `TwitterSubj` datasets, as they were too easy and did
  not really differentiate models.
- Removed the abstract `SentimentClassificationBenchmark` and
  `BinaryClassificationBenchmark`, to simplify the classes. There is now only one
  `TextClassificationBenchmark`, which always evaluates with macro-F1.

### Changed

- Changed the name of `europarl-sent` to `europarl`, as `europarl-subj` now does not
  exist anymore.
- Changed the `nordial` dataset to the original 4-way classification dataset.

## [v0.14.1] - 2021-09-02

### Fixed

- Remove duplicate model IDs when calling the CLI or `Benchmark` class without any
  specified model IDs.

## [v0.14.0] - 2021-08-31

### Added

- Added the Bokmål and Nynorsk parts of the NorNE dataset, for named entity recognition.
  They can be loaded with the `norne-nb` and `norne-nn` names.
- There is now a `load_dataset` function, which can load any dataset, using the
  dataset's name (same name as in the CLI). For instance, `load_dataset('angry-tweets')`
  loads the `AngryTweets` dataset. This can be imported directly from the package:
  `from scandeval import load_dataset`. The individual dataset loading functions can
  still be imported as before; e.g., `from scandeval.datasets import load_angry_tweets`.

### Changed

- Refactored folder structure with benchmarks and datasets.
- Separated `dane` and `dane-no-misc` into two distinct benchmark classes. The
  `dane-no-misc` can now also be loaded with the `load_dataset` function.

## [v0.13.0] - 2021-08-30

### Added

- Added the Norwegian Review Corpus (NoReC), a sentiment classification dataset in
  Norwegian.
- Added the Bokmål/Nynorsk part of the Norwegian Dialect dataset (NorDial), a binary
  classification dataset in Norwegian.

### Changed

- Changed the early stopping patience to `2 + 1000 // len(train)` from
  `2 + 250 // len(train)`, to allow more patience (and thus, more stability), for
  smaller datasets.

## [v0.12.0] - 2021-08-26

### Changed

- Merged the `lcc1` and `lcc2` datasets into one `lcc` dataset, which is reasonable as
  they have been annotated by the same person. The `lcc2` dataset was too small to give
  reasonable benchmarking results.
- Renamed the `europarl2` dataset to `europarl_sent`

### Removed

- Removed the `europarl1` dataset, as it was too small to give reliable benchmarking
  results. This dataset could not simply be added to the `europarl2` dataset, as with
  the new `lcc` dataset, as the annotaters are not the same.

### Fixed

- If errors occur during benchmarking, then garbage collect before skipping to the next
  benchmark, to avoid memory issues.

## [v0.11.2] - 2021-08-25

### Fixed

- Issue with `model_max_length` in tokenizer meant that models with an ill-set value of
  `max_position_embeddings` could not be benchmarked. Now, if `model_max_length` is not
  set then the minimal value of the sizes in `max_model_input_sizes` will be used (which
  is usually 512).

### Changed

- Disabling CUDNN benchmark when using the `pytorch` framework, to enforce better
  reproducibility.

## [v0.11.1] - 2021-08-24

### Changed

- Rather than bootstrapping the training dataset and using the results to compute an
  estimator of the standard deviation, the same training dataset is trained on all ten
  times, and the mean of these along with a confidence interval is outputted.

### Fixed

- Updated the model metadata fetching to the new HTML structure of the HuggingFace Hub.
- A random seed is now set for all libraries, via the `transformers.set_seed` function.
- Always update the list of all the benchmarks when calling the `Benchmark.benchmark`
  method, to allow for possibility of setting new benchmark parameters after
  initialisation.

## [v0.11.0] - 2021-08-23

### Added

- The subjective/objective part of the `TwitterSent` and `Europarl2` datasets have now
  been added as binary classification tasks, called `TwitterSubj` and `EuroparlSubj`,
  respectively. These can now be benchmarked with the `Benchmark` class and the CLI
  using the `twitter-subj` and `europarl-subj` names, respectively.
- Added an abstract `BinaryClassificationBenchmark`, to streamline the binary
  classification benchmark datasets, which now includes the `DKHate`, `TwitterSubj` and
  `EuroparlSubj` datasets.

## [v0.10.1] - 2021-08-20

### Fixed

- Now catches `IndexError` during training.

## [v0.10.0] - 2021-08-20

### Fixed

- Properly filters by languages now via the `language` argument in the CLI and the
  `Benchmark` class. As HuggingFace Hub does not have a keyword for language, a search
  for language also means that any other non-language tag with that name also shows up
  in the results. These are now manually removed. This means it takes a few more seconds
  to compile the model list, but it will at least be accurate.
- In case `model_max_length` has not been set in a model configuration, it defaults to
  the value of `max_position_embeddings`. This fixes a problem with some models not
  being able to be trained on datasets whose texts were too long.
- Now handles the case where a non-classification model, such as a seq-to-seq model, are
  being benchmarked on a classification dataset.

### Added

- All the benchmark classes and `Benchmark` now has a `benchmark` method, which does the
  same as the `__call__` method. This is primarily so that it shows up in the Sphinx
  documentation.
- Added the default `LABEL_0` and `LABEL_1` label synonyms for `NOT` and `OFF` in the
  `DKHate` benchmark.
- Added the possibility of benchmarking randomly initialised RoBERTa models, using the
  model IDs `random-roberta-sequence-clf` and `random-roberta-token-clf`.

## [v0.9.0] - 2021-08-19

### Added

- Added the separate `nb` (Norwegian Bokmål) and `nn` (Norwegian Nynorsk) language tags,
  on top of the general `no` (Norwegian).
- Added more multilingual models.

### Fixed

- SpaCy models was evaluated wrongly on the `dane-no-misc` dataset, as their `MISC`
  predictions was not replaced with `O` tags.
- When evaluating models finetuned for token classification on a text classification
  task, a `ValueError` was raised, rather than an `InvalidBenchmark` exception.
- If none of the model's labels are among the dataset's labels, and are not even
  synonyms of them, then raise an `InvalidBenchmark`. This prevents things like
  evaluating a finetuned sentiment model on a NER task.
- When `evaluate_train` was `True`, this previously evaluated the test set instead.

### Changed

- Changed `Benchmark` API. Now the constructor and the `__call__` method have the same
  arguments, except the `model_id` and `dataset` in `__call__`, where the constructor
  sets the default values and the `__call__` method can change these to specific cases.
- Changed the benchmarking order. Now benchmarks all datasets for a model, before moving
  on to the next model
- Renamed the `multilabel` argument to the more descriptive `two_labels`.
- Updated docstrings to be more accurate.
- Early stopping patience is now set to `2 + 250 // len(train)`, so that smaller
  datasets can enjoy a bit more patience, but if the dataset contains at least 250
  samples then it will remain at the current 2 patience.

### Removed

- Removed `learning_rate`, `batch_size`, `warmup_steps` and `num_finetunings` arguments
  from the benchmarks. These are now fixed to 2e-5, 32, 25% of the training dataset and
  10, respectively. Note that the batch size will still automatically decrease if the
  GPU runs out of memory.

## [v0.8.0] - 2021-08-18

### Changed

- Models are now being trained for much longer, but with an early stopping callback with
  patience 2. This will enable a more uniform comparison between models that require a
  different number of finetuning epochs.

### Fixed

- There was a bug when evaluating a finetuned PyTorch model on a sequence classification
  task, if the model had only been trained on a proper subset of the labels present in
  the dataset.

### Removed

- All individual benchmarks have been removed from `__init__.py`. They can still be
  imported using their individual modules, for instance
  `from scandeval.dane import DaneBenchmark`, but the idea is to use the general
  `Benchmark` class instead.

## [v0.7.0] - 2021-08-17

### Changed

- Always ensure that a model can deal with the labels in the dataset when finetuning. If
  the model has not been trained on the label, then this will result in the model always
  getting that label wrong. For instance, this is the case for finetuned NER models not
  having been trained on MISC tags, if they are being evaluated on the DaNE dataset.

### Fixed

- Fixed bug when evaluating SpaCy models.
- Only removing objects at memory cleanup if they exist at all.

## [v0.6.0] - 2021-08-15

### Added

- When finetuning models, 10% of the training data is used to evaluate the models, which
  is used to choose the best performing model across all the epochs trained. This will
  allow for a more fair comparison, as some models degrade over time, while other models
  need a longer time to train.

### Changed

- Uniformised the `_log_metrics` method for all benchmarks, now only defined in
  `BaseBenchmark`.

### Fixed

- Garbage collects when downsizing batch size, to not keep all the previous models in
  memory.
- Typos in logging.

## [v0.5.2] - 2021-08-13

### Fixed

- Fixed bug when `evaluate_train` was set to False.

## [v0.5.1] - 2021-08-13

### Fixed

- The bootstrapping of the datasets is now done properly. Previously the bootstrapped
  datasets were not converted to HuggingFace Dataset objects.

## [v0.5.0] - 2021-08-12

### Added

- It is possible to only evaluate on the test sets, to save some time. This can be done
  in the `Benchmark` class using the `evaluate_train` argument, and in the CLI with the
  `--evaluate_train` flag.
- Added `progress_bar` argument to `Benchmark` to control whether progress bars should
  be shown, and added the `no_progress_bar` flag to the CLI for the same reason.

### Changed

- Updated `epochs` and `warmup_steps` of all the datasets to something more reasonable,
  enabling better comparisons of the finetuned models.
- Changed calculation of confidence intervals, which is now based on bootstrapping
  rather than the analytic approach. It will now evaluate ten times on the test set and
  compute a bootstrap estimate of the standard error, which is uses to compute an
  interval around the score on the entire test set.

## [v0.4.3] - 2021-08-12

### Fixed

- RuntimeErrors occuring during training will now raise an `InvalidBenchmark` exception,
  which means that the CLI and the `Benchmark` class will skip it. This is for instance
  caused when `max_length` has not been specified in the model config, meaning that the
  tokeniser does not know how much to truncate.

## [v0.4.2] - 2021-08-12

### Fixed

- Now catching the error where tokenisation is not possible, due to the model having
  been trained on a different task than what is present in the dataset. E.g., if a
  generator model is trained on a classification task.

## [v0.4.1] - 2021-08-12

### Fixed

- Now catching the error when the model's config does not align with the model class.
  When using the CLI or `Benchmark`, these will be skipped.

## [v0.4.0] - 2021-08-11

### Added

- Added confidence intervals for finetuned models, where there is a 95% likelihood that
  the true score would belong to the interval, given infinite data from the same
  distribution. In the case of "raw" pretrained models, this radius is added onto the
  existing interval, so that both the uncertainty in model initialisation as well as
  sample size of the validation dataset affects the size of the interval.
- Added garbage collection after each benchmark, which will (hopefully) prevent memory
  leaking when benchmarking several models.

### Changed

- New logo, including the Faroe Islands!
- Allow the possibility to include all languages and/or tasks in the CLI and the
  `Benchmark` class.
- Added Icelandic and Faroese to default list of languages in CLI and the `Benchmark`
  class.
- The default value for `task` is now all tasks, which also includes models that haven't
  been assigned any task on the HuggingFace Hub;
- If a model cannot be trained without running out of CUDA memory, even with a batch
  size of 1, then the model will be skipped in `Benchmark` and the CLI.

### Fixed

- New model is initialised if CUDA runs out of memory, to ensure that we are now
  continuing to train the previous model.
- Dependency parsing now implemented properly as two-label classification, with
  associated UAS and LAS metric computations. Works for pretrained SpaCy models as well
  as finetuning general language models.

## [v0.3.1] - 2021-08-10

### Fixed

- Reduces batch size if CUDA runs out of memory during evaluation.
- Loading of text classification datasets now working properly.

## [v0.3.0] - 2021-08-10

### Changed

- The `W036` warning message from SpaCy is no longer shown.

### Fixed

- Raise `InvalidBenchmark` if model cannot be loaded from the HuggingFace Hub.

## [v0.2.0] - 2021-08-09

### Added

- Added the part-of-speech tagging task from the Danish Dependency Treebank. Can be
  loaded with `load_ddt_pos` and used in `Benchmark` as `ddt-pos`.
- Added the dependency parsing task from the Danish Dependency Treebank. Can be loaded
  with `load_ddt_ddt` and used in `Benchmark` as `ddt-dep`.
- Documentation section and link to `README`
- The `Benchmark` class and the CLI now accepts a `batch_size` argument

### Changed

- `Benchmark` arguments `languages`, `tasks`, `model_ids` and `datasets` have been
  renamed to `language`, `task`, `model_id` and `dataset`, to keep it consistent with
  the CLI.
- When loading datasets, these will now be four dictionaries instead of lists, to allow
  for distinguishing features and labels.
- `batch_size` arguments can now only be among 1, 2, 4, 8, 16 and 32, and the
  corresponding gradient accumulation will be set to 32, 16, 8, 4, 2 and 1,
  respectively. This is to ensure that all finetuning is done using the same effective
  batch size, to ensure fair comparisons.
- Batch sizes are automatically halved if the GPU runs out of memory, with gradient
  accumulation correspondingly doubles.
- Evaluation of `SpaCy` models on token classification tasks are more accurate.

### Fixed

- `README` typos fixed, and image renders correctly

## [v0.1.0] - 2021-08-05

### Added

- First beta release
- Features Danish sentiment, hate speech detection and named entity recognition datasets
  for benchmarking
