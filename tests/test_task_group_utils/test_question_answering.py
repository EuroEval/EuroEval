"""Tests for the `task_group_utils.question_answering` module."""

import typing as t
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    DataCollatorWithPadding,
    EvalPrediction,
    PreTrainedTokenizerFast,
    TrainingArguments,
)
from transformers.modeling_outputs import QuestionAnsweringModelOutput

from euroeval.task_group_utils.question_answering import (
    QuestionAnsweringTrainer,
    _answer_text_from_offsets,
    find_valid_answers,
)


class TestAnswerTextFromOffsets:
    """Tests for reconstructing answer text from token offset mappings."""

    def test_overflow_feature_starting_mid_word_is_not_expanded(self) -> None:
        """A stride that starts mid-word must not pull in the missing prefix."""
        context = "xxAmsterdam"
        # Feature starts at 'm' (index 3) inside "Amsterdam"; previous token is
        # not in this context, and the character before is not whitespace.
        offsets = [(-1, -1), (3, 11)]
        assert _answer_text_from_offsets(offsets, 1, 1, context) == "msterdam"

    def test_robbert_word_initial_offset_is_repaired(self) -> None:
        """A word-initial start offset of +1 still yields the full word.

        This is the RobBERT-family ByteLevel hole from
        https://github.com/EuroEval/EuroEval/issues/2171.
        """
        context = "Amsterdam is the capital"
        # First context token claims (1, 9) instead of (0, 9); previous token is
        # a question/special token marked as not in the context.
        offsets = [(-1, -1), (1, 9), (10, 12), (13, 16), (17, 24)]
        assert _answer_text_from_offsets(offsets, 1, 1, context) == "Amsterdam"

    def test_standard_offsets_are_unchanged(self) -> None:
        """Contiguous BERT-style offsets slice the context as reported."""
        context = "The capital of France is Paris."
        #                    0123456789012345678901234567890
        offsets = [(0, 3), (4, 11), (12, 14), (15, 21), (22, 24), (25, 30), (30, 31)]
        assert _answer_text_from_offsets(offsets, 5, 5, context) == "Paris"

    def test_subword_continuation_is_not_expanded(self) -> None:
        """A continuation subword whose previous token is in-context is left as-is."""
        context = "playing"
        offsets = [(0, 4), (4, 7)]
        assert _answer_text_from_offsets(offsets, 1, 1, context) == "ing"

    def test_word_initial_offset_after_space_is_repaired(self) -> None:
        """The same +1 hole after a previous word is filled."""
        context = "in Amsterdam today"
        # "Amsterdam" is [3:12]; the token reports (4, 12).
        offsets = [(-1, -1), (0, 2), (4, 12), (13, 18)]
        assert _answer_text_from_offsets(offsets, 2, 2, context) == "Amsterdam"


class TestFindValidAnswersRobbertOffsets:
    """`find_valid_answers` must emit the repaired span, not the truncated one."""

    def test_best_answer_keeps_the_leading_letter(self) -> None:
        """The predicted span is the full gold word despite a +1 start offset."""
        context = "Amsterdam is the capital"
        offset_mapping = [(-1, -1), (1, 9), (10, 12), (13, 16), (17, 24)]
        start_logits = np.array([-10.0, 5.0, 0.0, 0.0, 0.0])
        end_logits = np.array([-10.0, 5.0, 0.0, 0.0, 0.0])
        answers = find_valid_answers(
            start_logits=start_logits,
            end_logits=end_logits,
            offset_mapping=offset_mapping,
            context=context,
            max_answer_length=30,
            num_best_logits=5,
            min_null_score=-100.0,
        )
        texts = {answer["text"] for answer in answers}
        assert "Amsterdam" in texts
        assert "msterdam" not in texts


class TestQuestionAnsweringTrainerEvaluate:
    """Verify QA validation skips logits while test evaluation computes spans."""

    def test_evaluate_uses_prediction_loss_only_without_orig_dataset(
        self, tmp_path: Path
    ) -> None:
        """Validation-only evaluation passes `prediction_loss_only=True` to steps.

        Args:
            tmp_path:
                Temporary directory for trainer output files.
        """
        tokeniser = _make_fast_qa_tokeniser(model_max_length=64)

        class SequenceAwareQAModel(torch.nn.Module):
            """Emit deterministic start/end logits peaking on the last real token."""

            def forward(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                start_positions: torch.Tensor | None = None,
                end_positions: torch.Tensor | None = None,
            ) -> QuestionAnsweringModelOutput:
                """Produce logits whose peak points to each row's last non-pad token.

                Args:
                    input_ids:
                        Token ID batch tensor.
                    attention_mask (optional):
                        Attention mask tensor. Defaults to None.
                    start_positions (optional):
                        Target start positions. Defaults to None.
                    end_positions (optional):
                        Target end positions. Defaults to None.

                Returns:
                    A `QuestionAnsweringModelOutput` with optional dummy loss.
                """
                batch_size, seq_len = input_ids.shape
                start_logits = torch.full((batch_size, seq_len), -5.0)
                end_logits = torch.full((batch_size, seq_len), -5.0)
                lengths = (
                    attention_mask.sum(dim=1)
                    if attention_mask is not None
                    else torch.full((batch_size,), seq_len)
                )
                for row_idx, length in enumerate(lengths.tolist()):
                    target_pos = max(0, int(length) - 1)
                    start_logits[row_idx, target_pos] = 5.0
                    end_logits[row_idx, target_pos] = 5.0
                loss = (
                    torch.tensor(0.5)
                    if start_positions is not None and end_positions is not None
                    else None
                )
                return QuestionAnsweringModelOutput(
                    loss=t.cast(torch.FloatTensor | None, loss),
                    start_logits=t.cast(torch.FloatTensor, start_logits),
                    end_logits=t.cast(torch.FloatTensor, end_logits),
                )

        orig_test = Dataset.from_dict(
            {
                "id": ["first-short", "second-long"],
                "question": ["where", "where is"],
                "context": ["paris", "is capital of france"],
                "answers": [
                    {"text": ["paris"], "answer_start": [0]},
                    {"text": ["france"], "answer_start": [14]},
                ],
            }
        )
        prepared_test = Dataset.from_dict(
            {
                "id": ["first-short", "second-long"],
                "input_ids": [[2, 4, 6], [2, 4, 5, 5, 8, 9, 7]],
                "attention_mask": [[1, 1, 1], [1, 1, 1, 1, 1, 1, 1]],
                "offset_mapping": [
                    [(-1, -1), (-1, -1), (0, 5)],
                    [(-1, -1), (-1, -1), (-1, -1), (0, 2), (3, 10), (11, 13), (14, 20)],
                ],
            }
        )
        prepared_val = Dataset.from_dict(
            {
                "input_ids": [[2, 4, 6], [2, 4, 5, 5, 8, 9, 7]],
                "attention_mask": [[1, 1, 1], [1, 1, 1, 1, 1, 1, 1]],
                "start_positions": [2, 6],
                "end_positions": [2, 6],
            }
        )

        captured_predictions: list[dict[str, t.Any]] = []
        observed_loss_only_flags: list[bool] = []

        def capture_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
            """Capture post-processed QA predictions for assertion.

            Args:
                eval_pred:
                    `EvalPrediction` containing post-processed predictions and labels.

            Returns:
                A dummy F1 metric dictionary.
            """
            captured_predictions.extend(
                t.cast(list[dict[str, t.Any]], eval_pred.predictions)
            )
            return {"f1": 100.0}

        class RecordingQATrainer(QuestionAnsweringTrainer):
            """Record `prediction_loss_only` passed into `prediction_step`."""

            def prediction_step(
                self,
                model: torch.nn.Module,
                inputs: dict[str, torch.Tensor | t.Any],
                prediction_loss_only: bool,
                ignore_keys: list[str] | None = None,
            ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
                """Record `prediction_loss_only` and delegate to base `prediction_step`.

                Args:
                    model:
                        The model under evaluation.
                    inputs:
                        Batch inputs dictionary.
                    prediction_loss_only:
                        Whether logits should be omitted.
                    ignore_keys (optional):
                        Output keys to ignore. Defaults to None.

                Returns:
                    The `(loss, logits, labels)` tuple from `super().prediction_step`.
                """
                observed_loss_only_flags.append(prediction_loss_only)
                return super().prediction_step(
                    model=model,
                    inputs=inputs,
                    prediction_loss_only=prediction_loss_only,
                    ignore_keys=ignore_keys,
                )

        trainer = RecordingQATrainer(
            model=SequenceAwareQAModel(),
            processing_class=tokeniser,
            args=TrainingArguments(
                output_dir=str(tmp_path),
                per_device_eval_batch_size=1,
                use_cpu=True,
                report_to=[],
            ),
            train_dataset=prepared_val,
            eval_dataset=prepared_val,
            compute_metrics=capture_metrics,
            callbacks=[],
            data_collator=DataCollatorWithPadding(
                tokenizer=tokeniser, padding="longest"
            ),
        )

        val_metrics = trainer.evaluate()
        assert "eval_loss" in val_metrics
        assert captured_predictions == []
        assert observed_loss_only_flags
        assert all(flag is True for flag in observed_loss_only_flags)

        observed_loss_only_flags.clear()
        test_metrics = trainer.evaluate(
            eval_dataset=prepared_test,
            orig_eval_dataset=orig_test,
            metric_key_prefix="test",
        )
        assert test_metrics["test_f1"] == 100.0
        assert observed_loss_only_flags
        assert all(flag is False for flag in observed_loss_only_flags)
        assert [p["prediction_text"] for p in captured_predictions] == [
            "paris",
            "france",
        ]


def _make_fast_qa_tokeniser(model_max_length: int = 128) -> PreTrainedTokenizerFast:
    """Create a tiny local fast tokeniser with CLS/SEP tokens for QA tests.

    Args:
        model_max_length (optional):
            Maximum context length to advertise on the tokeniser. Defaults to 128.

    Returns:
        A local `PreTrainedTokenizerFast` instance.
    """
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "where": 4,
        "is": 5,
        "paris": 6,
        "france": 7,
        "capital": 8,
        "of": 9,
        "located": 10,
    }
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_max_length=model_max_length,
        padding_side="right",
    )
