# Translation Preference

## 📚 Overview

Translation Preference measures whether a model can distinguish a correct Faroese
translation from a deliberately incorrect alternative. Each prompt contains only two
Faroese candidates; it does not include an English source sentence. Models select the
better candidate, and evaluation uses accuracy. This is a source-unconditioned preference
prediction task, not a translation-generation or perplexity protocol.

Evaluation is zero-shot and limited to generative models.

## 📊 Metrics

Accuracy is the proportion of preference pairs for which the model selects the correct
candidate.

## 🛠️ How to run

```bash
euroeval --model <model-id> --task translation-preference
```
