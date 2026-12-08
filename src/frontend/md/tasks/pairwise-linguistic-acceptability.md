# Pairwise Linguistic Acceptability

## 📚 Overview

Pairwise linguistic acceptability asks a model to choose the grammatical sentence from
an explicitly contrasting pair. Unlike absolute linguistic acceptability, it does not
ask for a standalone grammaticality judgement. Unlike translation preference, it tests a
controlled grammatical contrast rather than translation quality.

This task uses five few-shot examples by default when a training split is available.
It supports generative models, including base, instruction-tuned, and reasoning models.
Log-probability scoring is used when available, with generation as a fallback.
Dataset-specific prompt configuration is documented on the relevant dataset page.

## 📊 Metrics

The primary metric is [Matthews correlation
coefficient](https://en.wikipedia.org/wiki/Matthews_correlation_coefficient) (MCC),
which ranges from -100% to +100%, with 0% reflecting random guessing. Accuracy is
reported as a secondary metric.

## 🛠️ How to run

```bash
euroeval --model <model-id> --dataset foblimp-pairwise-linguistic-acceptability
```
