# ADR 0015: Share model metadata classification in one distribution

- Status: Accepted
- Date: 2026-12-18

## Context

The broker, worker and benchmark runtime classified Hugging Face model capabilities in
separate implementations. Divergent handling of missing pipeline tags could admit a
model that the worker could not evaluate, or reject a valid runtime model. The API and
worker need identical classification rules without adding a separate distribution or
loading heavyweight runtime libraries in the broker.

## Decision

Bundle a standard-library-only `euroeval_shared` package in the EuroEval distribution,
alongside the framework and worker packages. Broker admission and worker metadata
verification use its shared validator. The framework delegates architecture inference
to the same package while injecting values from the installed Transformers task
catalogue; the shared package does not import or copy that catalogue.

Runtime inference retains the established catalogue-membership and `ForCausalLM`
suffix rules and `fill-mask` fallback. Volunteer admission is intentionally stricter:
a missing pipeline tag is inferred only when every declared architecture explicitly
contains `ForCausalLM`. Catalogue-only model classes do not establish volunteer
capability. Worker backend compatibility, repository safety and evaluation evidence
remain independently verified.

## Consequences

The API and worker images copy the shared source package, and the worker image workflow
tracks it. The canonical generative pipeline tags have one source and remain re-exported
from `euroeval.constants`. This changes no production deployment and does not authorise
one.
