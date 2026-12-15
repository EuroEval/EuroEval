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
    prepare_test_examples,
    prepare_train_examples,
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


class TestDynamicQAPreparationAndEvaluation:
    """Verify QA preparation avoids max-length padding and keeps eval order aligned."""

    def test_prepare_examples_do_not_pad_to_max_length(self) -> None:
        """Short QA examples remain unpadded instead of padding to `max_length`."""
        tokeniser = _make_fast_qa_tokeniser(model_max_length=128)
        train_batch = {
            "id": ["short", "longer"],
            "question": ["where", "where is paris"],
            "context": ["paris", "paris is capital of france located"],
            "answers": [
                {"text": ["paris"], "answer_start": [0]},
                {"text": ["france"], "answer_start": [20]},
            ],
        }
        train_prepared = prepare_train_examples(
            examples=train_batch,  # ty: ignore[invalid-argument-type]
            tokeniser=tokeniser,  # ty: ignore[invalid-argument-type]
        )
        test_prepared = prepare_test_examples(
            examples={k: v for k, v in train_batch.items() if k != "answers"},  # ty: ignore[invalid-argument-type]
            tokeniser=tokeniser,  # ty: ignore[invalid-argument-type]
        )
        assert len(train_prepared["input_ids"][0]) < len(train_prepared["input_ids"][1])
        assert len(train_prepared["input_ids"][1]) < 96
        assert len(test_prepared["input_ids"][0]) < len(test_prepared["input_ids"][1])
        assert len(test_prepared["input_ids"][1]) < 96

    def test_qa_trainer_evaluate_preserves_order_and_loss_only_mode(
        self, tmp_path: Path
    ) -> None:
        """QA evaluation skips logits on val-only checks and preserves test order.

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

        # Put a shorter example before a longer example so LengthGroupedSampler would
        # invert their order if _get_eval_sampler did not enforce SequentialSampler.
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

        trainer = QuestionAnsweringTrainer(
            model=SequenceAwareQAModel(),
            processing_class=tokeniser,
            args=TrainingArguments(
                output_dir=str(tmp_path),
                per_device_eval_batch_size=1,
                use_cpu=True,
                report_to=[],
                train_sampling_strategy="group_by_length",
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

        test_metrics = trainer.evaluate(
            eval_dataset=prepared_test,
            orig_eval_dataset=orig_test,
            metric_key_prefix="test",
        )
        assert test_metrics["test_f1"] == 100.0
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

    def test_trailing_padding_logits_are_ignored(self) -> None:
        """Right-padded logits beyond `offset_mapping` cannot displace valid spans."""
        context = "Amsterdam is the capital"
        offset_mapping = [(-1, -1), (0, 9), (10, 12), (13, 16), (17, 24)]
        start_logits = np.array([-10.0, 2.0, 0.0, 0.0, 0.0, 99.0, 98.0, 97.0])
        end_logits = np.array([-10.0, 2.0, 0.0, 0.0, 0.0, 99.0, 98.0, 97.0])
        answers = find_valid_answers(
            start_logits=start_logits,
            end_logits=end_logits,
            offset_mapping=offset_mapping,
            context=context,
            max_answer_length=30,
            num_best_logits=2,
            min_null_score=-100.0,
        )
        assert [answer["text"] for answer in answers][0] == "Amsterdam"
