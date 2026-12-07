# Translation Preference

## 📚 Overview

Translation Preference measures whether a model can distinguish a human-rated better
Faroese translation from a worse translation. Each prompt contains only two real Faroese
candidates; it does not include an English source sentence. Models select the better
candidate, and evaluation uses accuracy. Repeated texts are retained, so examples are
not necessarily independent. This is source-unconditioned preference prediction, not a
translation-generation task or a substitute for original perplexity evaluation.

Evaluation is zero-shot and limited to generative models. Log-probability scoring is
used when available; generation remains available through the existing fallback.

## 📊 Metrics

Accuracy is the proportion of preference pairs for which the model selects the correct
candidate.

## 🛠️ How to run

```bash
euroeval --model <model-id> --dataset foblimp-translation-preferences --zero-shot
```
