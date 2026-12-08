---
language:
  - fo
license: cc-by-nc-sa-4.0
task_categories:
  - text-classification
pretty_name: FoBCoMP
---

# FoBCoMP

This dataset adapts the `topic_classification` split of
[FoBCoMP](https://huggingface.co/datasets/jekunz/FoBCoMP) at revision
`21845aa544fd3a9cd6f05a5ba9e4cb5e723365c8`. It contains 32 Faroese training pairs
and 202 test pairs, covering 140 distinct articles. Article groups are kept intact
across splits; there is no validation split.
Each pair contains an article and two provided topic alternatives. The label `a` or `b`
identifies which alternative is the source's correct topic. Candidate topics are
provided per pair; this is a pairwise choice task, not multiclass classification over
one fixed topic inventory.

Some articles recur in multiple pairs, so pairs are not independent articles.
EuroEval applies its generic multiple-choice task: Matthews correlation coefficient
(MCC) is the primary metric and accuracy is secondary. Five-shot prompting is the
generic default, with answer labels `a` and `b`. Bootstrap resampling uses the
framework default. This pairwise-choice evaluation does not reproduce FoBCoMP's
original perplexity evaluation;
base, instruction-tuned, and reasoning decoders are supported.

The dataset is licensed under Creative Commons Attribution-NonCommercial-ShareAlike
4.0 International (CC BY-NC-SA 4.0), inherited from the source corpus.

## References

- Jenny Kunz, Iben Nyholm Debess, and Annika Simonsen. 2025. [Family Matters:
  Language Transfer and Merging for Adapting Small LLMs to Faroese](https://arxiv.org/abs/2510.00810).
- Iben Nyholm Debess, Annika Simonsen, and Hafsteinn Einarsson. 2024. [Good or Bad
  News? Exploring GPT-4 for Sentiment Analysis for Faroese on a Public News Corpora](https://aclanthology.org/2024.lrec-main.690/).
