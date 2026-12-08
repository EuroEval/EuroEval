# ADR 0001: IFEval word-counting conventions

Date: 2026-12-08

## Decision

Use `icu4py==1.2.0` and its bundled ICU 78.2 data for default multilingual IFEval
word segmentation. Count segments containing Unicode letters or numbers. ICU's
dictionary segmentation is used when available; other languages use ICU's generic
Unicode word rules and are not guaranteed linguistically precise. Scores across
languages therefore reflect a consistent implementation, not guaranteed equivalent
linguistic word definitions.

Retain Google's original `nltk.RegexpTokenizer(r"\\w+")` behind the explicit
`ifeval_en` mode for reproducing English IFEval counts. Name this metric variant
differently so scores cannot be confused. Existing archived scores are not
recalculated.

Pin ICU to make its bundled segmentation data reproducible. The published wheels
cover macOS arm64/x86_64, Linux manylinux_2_27 and musllinux x86_64/aarch64, and
Windows amd64/arm64 on CPython 3.11–3.15. Platforms outside those wheel targets may
not install the dependency. The installed wheel was exercised without system ICU
or `pkg-config`.

## Rationale

ICU offers dictionary-based segmentation for languages such as Chinese, Japanese,
and Thai while shipping its runtime and data in wheels. `uniseg` provides Unicode
rules but is not sufficient as the sole answer for dictionary-segmented scripts.
PyICU can require a separately installed ICU library and introduces a system-build
requirement. ICU still provides generic rules where no language-specific dictionary
rules exist, so the implementation must not claim universal linguistic accuracy.
