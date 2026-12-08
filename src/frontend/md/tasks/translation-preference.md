# Translation Preference

## 📚 Overview

Translation Preference measures whether a model can distinguish a human-rated better
Faroese translation from a worse translation. Each prompt contains two Faroese candidates
without an English source sentence. Models select the better candidate. Repeated
candidate texts are retained and kept in the same data split, so examples are not
necessarily independent. This is source-unconditioned preference prediction, not a
translation-generation task or a substitute for original perplexity evaluation.

The task supports generative models and uses five few-shot examples by default.
Log-probability scoring is used when available; generation remains available through the
existing fallback.

## 📊 Metrics

Matthews correlation coefficient (MCC) is the primary metric. It measures the
correlation between predicted and correct `a`/`b` labels. Scores range from -100%
(perfect disagreement) to +100% (perfect agreement), with 0% indicating no correlation.
Accuracy, the proportion of pairs with the correct selection, is secondary.

## 🛠️ How to run

```bash
euroeval --model <model-id> --dataset foblimp-translation-preference
```
