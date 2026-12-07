# Topic Classification

## 📚 Overview

Topic classification assigns a document to a subject category. In EuroEval's
FoBCoMP adaptation, models see an article and choose which of two candidate topics
best describes it. The choices are supplied per example, so these pairwise decisions
are not classification among one fixed set of classes.

This unofficial Faroese dataset has 234 test pairs and is evaluated zero-shot using
generative models only. Articles can recur in multiple pairs; pairs therefore should not
be treated as 234 independent articles. The task measures accuracy and does not reproduce
the original FoBCoMP perplexity evaluation.

## 📊 Metrics

Accuracy is the proportion of pairs for which the selected topic matches the annotated
correct topic.

## 🛠️ How to run

```bash
euroeval --model <model-id> --dataset fobcomp-topic-classification
```
