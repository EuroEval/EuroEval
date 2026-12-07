# Pairwise Linguistic Acceptability

## 📚 Overview

Pairwise linguistic acceptability asks a model to choose the grammatical sentence from
an explicitly contrasting pair. Unlike absolute linguistic acceptability, it does not
ask for a standalone grammaticality judgement. Unlike translation preference, it tests a
controlled grammatical contrast rather than translation quality.

This task is evaluated with multiple-choice accuracy and is zero-shot only (zero
few-shot examples). It supports generative models, including base, instruction-tuned,
and reasoning models. Log-probability scoring is used when available, with generation
as a fallback. Dataset-specific prompt configuration is documented on the relevant
dataset page.

## 📊 Metrics

The sole metric is accuracy: the share of pairs for which the grammatical sentence is
selected. This differs from absolute acceptability classification and does not measure
translation preference or translation quality.

## 🛠️ How to run

```bash
euroeval --model <model-id> --dataset foblimp-multiblimp
```
