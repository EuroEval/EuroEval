# Topic Classification

## 📚 Overview

Topic classification assigns a document to a subject category. In EuroEval's
FoBCoMP adaptation, models see an article and choose which of two candidate topics
best describes it. The choices are supplied per example, so these pairwise decisions
are not classification among one fixed set of classes.

The unofficial Faroese FoBCoMP dataset provides 32 training pairs and a test split.
Whole articles are assigned to a single split, so an article cannot appear in both.
Generative models use five few-shot examples by default. Base, instruction-tuned, and
reasoning decoders are supported. The task measures accuracy and does not reproduce
the original FoBCoMP perplexity evaluation.

## 📊 Metrics

Accuracy is the proportion of pairs for which the selected topic matches the annotated
correct topic.

## 🛠️ How to run

```bash
euroeval --model <model-id> --dataset fobcomp
```
