# Pairwise Linguistic Acceptability

## 📚 Overview

Pairwise linguistic acceptability asks a model to choose the grammatical sentence from
an explicitly contrasting pair. Unlike absolute linguistic acceptability, it does not
ask for a standalone grammaticality judgement. Unlike translation preference, it tests a
controlled grammatical contrast rather than translation quality.

This task is evaluated with multiple-choice accuracy and is zero-shot only. It supports
generative models, including base, instruction-tuned, and reasoning models.

## 📊 Metrics

The primary metric is accuracy: the share of pairs for which the grammatical sentence
is selected.

## 🛠️ How to run

```bash
euroeval --model <model-id> --dataset foblimp-multiblimp
```
