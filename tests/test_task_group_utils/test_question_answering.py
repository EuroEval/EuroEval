"""Tests for the `task_group_utils.question_answering` module."""

import typing as t
from pathlib import Path

import numpy as np
import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import (
    BertConfig,
    BertForQuestionAnswering,
    EvalPrediction,
    FNetConfig,
    FNetForQuestionAnswering,
    PreTrainedTokenizerFast,
    TrainingArguments,
)
from transformers.data.data_collator import DataCollatorWithPadding
from transformers.modeling_outputs import QuestionAnsweringModelOutput

from euroeval.task_group_utils.question_answering import (
    QuestionAnsweringTrainer,
    _answer_text_from_offsets,
    find_valid_answers,
    postprocess_predictions_and_labels,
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


class TestFindValidAnswersPaddingMasking:
    """Tests that QA answer extraction masks pad tokens and right-padded tails."""

    def test_fewer_valid_tokens_than_num_best_logits_never_selects_neg_inf(
        self,
    ) -> None:
        """Masked `-inf` positions are never selected even when valid tokens < top-k."""
        context = "Paris"
        offset_mapping = [(-1, -1), (0, 5), (-1, -1), (-1, -1)]
        attention_mask = [1, 1, 0, 0]
        start_logits = np.array([-5.0, 2.0, 500.0, 600.0, 700.0, 800.0], dtype=float)
        end_logits = np.array([-5.0, 2.0, 500.0, 600.0, 700.0, 800.0], dtype=float)

        answers = find_valid_answers(
            start_logits=start_logits,
            end_logits=end_logits,
            offset_mapping=offset_mapping,
            context=context,
            max_answer_length=30,
            num_best_logits=20,
            min_null_score=-100.0,
            attention_mask=attention_mask,
        )

        assert len(answers) == 1
        assert answers[0]["text"] == "Paris"
        assert np.isfinite(answers[0]["score"])

    @pytest.mark.parametrize(
        argnames=["tail_value", "real_logit"],
        argvalues=[(1000.0, 1.5), (-100.0, -200.0)],
        ids=["huge_positive_pad_logits", "trainer_minus_100_tail_over_low_real_logits"],
    )
    def test_ignores_pad_and_tail_logits_without_mutating_inputs(
        self, tail_value: float, real_logit: float
    ) -> None:
        """Pad tokens and right-padded tails cannot crowd out top-k context tokens.

        Args:
            tail_value:
                Logit value placed in padding and right-padded tail positions.
            real_logit:
                Logit value placed on the true context answer token.
        """
        context = "The capital is Paris"
        # Feature length is 5: [CLS], question, context("Paris"), pad, pad
        offset_mapping = [(-1, -1), (-1, -1), (15, 20), (0, 3), (4, 11)]
        attention_mask = [1, 1, 1, 0, 0]
        start_logits = np.full(shape=35, fill_value=tail_value, dtype=np.float32)
        end_logits = np.full(shape=35, fill_value=tail_value, dtype=np.float32)
        start_logits[:3] = [real_logit - 5.0, real_logit - 4.0, real_logit]
        end_logits[:3] = [real_logit - 5.0, real_logit - 4.0, real_logit]

        orig_start = start_logits.copy()
        orig_end = end_logits.copy()

        answers = find_valid_answers(
            start_logits=start_logits,
            end_logits=end_logits,
            offset_mapping=offset_mapping,
            context=context,
            max_answer_length=30,
            num_best_logits=5,
            min_null_score=real_logit * 2 - 20.0,
            attention_mask=attention_mask,
        )

        assert np.array_equal(start_logits, orig_start)
        assert np.array_equal(end_logits, orig_end)
        assert [answer["text"] for answer in answers] == ["Paris"]

    def test_postprocess_with_variable_length_unpadded_features(self) -> None:
        """Unpadded features work cleanly with cross-batch right-padded logits."""
        dataset = Dataset.from_dict(
            {
                "id": ["ex0", "ex1"],
                "context": ["Capital is Paris.", "Amsterdam is in the Netherlands."],
                "answers": [
                    {"text": ["Paris"], "answer_start": [11]},
                    {"text": ["Amsterdam"], "answer_start": [0]},
                ],
            }
        )
        # Feature 0 has length 4; feature 1 has length 8; logits are right-padded to 32.
        prepared_dataset = Dataset.from_dict(
            {
                "id": ["ex0", "ex1"],
                "input_ids": [[2, 4, 3, 9], [2, 4, 5, 3, 10, 8, 11, 12]],
                "attention_mask": [[1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1, 1]],
                "offset_mapping": [
                    [(-1, -1), (-1, -1), (-1, -1), (11, 16)],
                    [
                        (-1, -1),
                        (-1, -1),
                        (-1, -1),
                        (-1, -1),
                        (0, 9),
                        (10, 12),
                        (13, 15),
                        (20, 31),
                    ],
                ],
            }
        )
        all_start_logits = np.full(shape=(2, 32), fill_value=-100.0, dtype=np.float32)
        all_end_logits = np.full(shape=(2, 32), fill_value=-100.0, dtype=np.float32)
        # Put huge distractor logits in the per-batch right-padded region for ex0
        all_start_logits[0, 4:16] = 1000.0
        all_end_logits[0, 4:16] = 1000.0
        all_start_logits[0, :4] = [-2.0, -3.0, -3.0, 5.0]
        all_end_logits[0, :4] = [-2.0, -3.0, -3.0, 5.0]
        # Feature 1 real logits
        all_start_logits[1, :8] = [-2.0, -3.0, -3.0, -3.0, 6.0, 0.0, 0.0, 0.0]
        all_end_logits[1, :8] = [-2.0, -3.0, -3.0, -3.0, 6.0, 0.0, 0.0, 0.0]

        preds, labels = postprocess_predictions_and_labels(
            predictions=(all_start_logits, all_end_logits),
            dataset=dataset,
            prepared_dataset=prepared_dataset,
            cls_token_index=2,
        )

        assert [pred["prediction_text"] for pred in preds] == ["Paris", "Amsterdam"]
        assert [label["answers"]["text"] for label in labels] == [
            ["Paris"],
            ["Amsterdam"],
        ]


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


class TestQuestionAnsweringTrainerComputeLoss:
    """Tests for padding-invariant QA loss computation in `QuestionAnsweringTrainer`."""

    def test_bfloat16_loss_and_gradients_are_finite_and_padding_invariant(
        self, tmp_path: Path
    ) -> None:
        """BFloat16 masked QA loss stays finite and padding-invariant without NaNs.

        Args:
            tmp_path:
                Pytest temporary directory fixture.
        """
        model_narrow = _build_tiny_bert_qa(seed=7).bfloat16()
        model_wide = _build_tiny_bert_qa(seed=7).bfloat16()
        trainer_narrow = _build_qa_trainer(model=model_narrow, tmp_path=tmp_path / "n")
        trainer_wide = _build_qa_trainer(model=model_wide, tmp_path=tmp_path / "w")

        sequences = [[2, 4, 3, 9, 3], [2, 5, 6, 3, 10, 11, 12, 3]]
        batch_narrow = _pad_qa_batch(
            sequences=sequences, start_positions=[3, 4], end_positions=[3, 6], width=8
        )
        batch_wide = _pad_qa_batch(
            sequences=sequences, start_positions=[3, 4], end_positions=[3, 6], width=64
        )

        loss_narrow = trainer_narrow.compute_loss(
            model=model_narrow, inputs=batch_narrow
        )
        loss_wide = trainer_wide.compute_loss(model=model_wide, inputs=batch_wide)
        assert isinstance(loss_narrow, torch.Tensor)
        assert isinstance(loss_wide, torch.Tensor)
        assert torch.isfinite(loss_narrow)
        assert torch.isfinite(loss_wide)
        assert abs(loss_narrow.item() - loss_wide.item()) < 1e-2

        loss_narrow.backward()
        loss_wide.backward()
        for (name, param_narrow), (_, param_wide) in zip(
            model_narrow.named_parameters(), model_wide.named_parameters()
        ):
            assert param_narrow.grad is not None, f"Missing gradient for {name}"
            assert param_wide.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(param_narrow.grad).all(), f"Non-finite grad: {name}"
            assert torch.isfinite(param_wide.grad).all(), f"Non-finite grad: {name}"
            assert torch.allclose(
                param_narrow.grad.float(), param_wide.grad.float(), atol=5e-2, rtol=5e-2
            ), f"BFloat16 gradient mismatch for {name}"

    def test_delegates_to_super_when_attention_mask_absent(
        self, tmp_path: Path
    ) -> None:
        """Models without `attention_mask` (e.g. FNet) delegate to base `compute_loss`.

        Args:
            tmp_path:
                Pytest temporary directory fixture.
        """
        torch.manual_seed(seed=3)
        config = FNetConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=1,
            intermediate_size=32,
            max_position_embeddings=64,
        )
        model = FNetForQuestionAnswering(config=config)
        model.eval()
        trainer = _build_qa_trainer(model=model, tmp_path=tmp_path)

        inputs = {
            "input_ids": torch.tensor(
                data=[[2, 4, 3, 9, 3, 0, 0, 0]], dtype=torch.long
            ),
            "start_positions": torch.tensor(data=[3], dtype=torch.long),
            "end_positions": torch.tensor(data=[3], dtype=torch.long),
        }
        loss = trainer.compute_loss(model=model, inputs=inputs)
        expected = model(**inputs).loss
        assert isinstance(loss, torch.Tensor)
        assert expected is not None
        assert torch.isfinite(loss)
        assert abs(loss.item() - expected.item()) < 1e-6

    def test_gradient_accumulation_scales_loss_accurately(self, tmp_path: Path) -> None:
        """`training_step` divides loss by `gradient_accumulation_steps` accurately.

        Args:
            tmp_path:
                Pytest temporary directory fixture.
        """
        # Disable dropout so `model.train()` inside `training_step` is deterministic.
        torch.manual_seed(seed=11)
        config = BertConfig(
            vocab_size=32,
            hidden_size=16,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=128,
            pad_token_id=0,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
        model_accum = BertForQuestionAnswering(config=config)
        model_single = BertForQuestionAnswering(config=config)
        model_single.load_state_dict(state_dict=model_accum.state_dict())

        trainer_accum = _build_qa_trainer(
            model=model_accum,
            tmp_path=tmp_path / "accum",
            gradient_accumulation_steps=2,
        )
        trainer_single = _build_qa_trainer(
            model=model_single,
            tmp_path=tmp_path / "single",
            gradient_accumulation_steps=1,
        )
        assert trainer_accum.model_accepts_loss_kwargs is False

        batch_a = _pad_qa_batch(
            sequences=[[2, 4, 3, 9, 3], [2, 5, 3, 10, 11, 3]],
            start_positions=[3, 3],
            end_positions=[3, 4],
            width=8,
        )
        batch_b = _pad_qa_batch(
            sequences=[[2, 6, 7, 3, 12, 13, 3], [2, 4, 8, 3, 9, 3]],
            start_positions=[4, 4],
            end_positions=[5, 4],
            width=16,
        )
        combined = _pad_qa_batch(
            sequences=[
                [2, 4, 3, 9, 3],
                [2, 5, 3, 10, 11, 3],
                [2, 6, 7, 3, 12, 13, 3],
                [2, 4, 8, 3, 9, 3],
            ],
            start_positions=[3, 3, 4, 4],
            end_positions=[3, 4, 5, 4],
            width=16,
        )

        trainer_accum.current_gradient_accumulation_steps = 2
        loss_a = trainer_accum.training_step(model=model_accum, inputs=batch_a)
        loss_b = trainer_accum.training_step(model=model_accum, inputs=batch_b)

        trainer_single.current_gradient_accumulation_steps = 1
        loss_combined = trainer_single.training_step(
            model=model_single, inputs=combined
        )

        assert abs((loss_a + loss_b).item() - loss_combined.item()) < 1e-5
        for (name, param_accum), (_, param_single) in zip(
            model_accum.named_parameters(), model_single.named_parameters()
        ):
            assert param_accum.grad is not None, f"Missing accumulated grad: {name}"
            assert param_single.grad is not None, f"Missing combined grad: {name}"
            assert torch.allclose(
                param_accum.grad, param_single.grad, atol=1e-5, rtol=1e-5
            ), f"Accumulated gradient mismatch for {name}"

    def test_loss_and_gradients_are_padding_invariant(self, tmp_path: Path) -> None:
        """Identical QA examples padded to width 8 vs 96 yield equal loss and grads.

        Args:
            tmp_path:
                Pytest temporary directory fixture.
        """
        model_narrow = _build_tiny_bert_qa(seed=0)
        model_wide = _build_tiny_bert_qa(seed=0)
        trainer_narrow = _build_qa_trainer(model=model_narrow, tmp_path=tmp_path / "n")
        trainer_wide = _build_qa_trainer(model=model_wide, tmp_path=tmp_path / "w")

        sequences = [[2, 4, 3, 9, 3], [2, 5, 6, 3, 10, 11, 12, 3]]
        batch_narrow = _pad_qa_batch(
            sequences=sequences, start_positions=[3, 4], end_positions=[3, 6], width=8
        )
        batch_wide = _pad_qa_batch(
            sequences=sequences, start_positions=[3, 4], end_positions=[3, 6], width=96
        )

        loss_narrow = trainer_narrow.compute_loss(
            model=model_narrow, inputs=batch_narrow
        )
        loss_wide = trainer_wide.compute_loss(model=model_wide, inputs=batch_wide)

        # Caller's input dicts must not be mutated in place.
        assert "start_positions" in batch_narrow and "end_positions" in batch_narrow
        assert "start_positions" in batch_wide and "end_positions" in batch_wide

        assert isinstance(loss_narrow, torch.Tensor)
        assert isinstance(loss_wide, torch.Tensor)
        assert abs(loss_narrow.item() - loss_wide.item()) < 1e-6

        loss_narrow.backward()
        loss_wide.backward()
        for (name, param_narrow), (_, param_wide) in zip(
            model_narrow.named_parameters(), model_wide.named_parameters()
        ):
            assert param_narrow.grad is not None, f"Missing gradient for {name}"
            assert param_wide.grad is not None, f"Missing gradient for {name}"
            assert torch.allclose(
                param_narrow.grad, param_wide.grad, atol=1e-5, rtol=1e-5
            ), f"Gradient mismatch for {name}"

    def test_return_outputs_and_prediction_step_carry_masked_logits(
        self, tmp_path: Path
    ) -> None:
        """`return_outputs=True` and `prediction_step` carry loss and `-inf` pad logits.

        Args:
            tmp_path:
                Pytest temporary directory fixture.
        """
        model = _build_tiny_bert_qa(seed=5)
        trainer = _build_qa_trainer(model=model, tmp_path=tmp_path)
        batch = _pad_qa_batch(
            sequences=[[2, 4, 3, 9, 3], [2, 5, 6, 3, 10, 11, 12, 3]],
            start_positions=[3, 4],
            end_positions=[3, 6],
            width=16,
        )

        result = trainer.compute_loss(model=model, inputs=batch, return_outputs=True)
        assert isinstance(result, tuple)
        loss, outputs = result
        assert outputs.loss is loss
        pad_mask = batch["attention_mask"] == 0
        assert torch.isneginf(outputs.start_logits[pad_mask]).all()
        assert torch.isneginf(outputs.end_logits[pad_mask]).all()
        assert torch.isfinite(outputs.start_logits[~pad_mask]).all()
        assert torch.isfinite(outputs.end_logits[~pad_mask]).all()

        pred_loss, pred_logits, pred_labels = trainer.prediction_step(
            model=model, inputs=batch, prediction_loss_only=False
        )
        assert pred_loss is not None
        assert abs(pred_loss.item() - loss.item()) < 1e-6
        assert isinstance(pred_logits, tuple) and len(pred_logits) == 2
        assert torch.isneginf(pred_logits[0][pad_mask]).all()
        assert torch.isneginf(pred_logits[1][pad_mask]).all()
        assert pred_labels is not None


def _build_qa_trainer(
    model: torch.nn.Module, tmp_path: Path, gradient_accumulation_steps: int = 1
) -> QuestionAnsweringTrainer:
    """Instantiate a minimal CPU `QuestionAnsweringTrainer` for unit tests.

    Args:
        model:
            Question-answering model to wrap in the trainer.
        tmp_path:
            Temporary directory used for `TrainingArguments.output_dir`.
        gradient_accumulation_steps (optional):
            Gradient accumulation steps configured on `TrainingArguments`.
            Defaults to 1.

    Returns:
        An initialised `QuestionAnsweringTrainer` instance.
    """
    tokeniser = _build_qa_tokeniser()
    dummy_dataset = Dataset.from_dict(
        {
            "input_ids": [[2, 4, 3, 9, 3]],
            "attention_mask": [[1, 1, 1, 1, 1]],
            "start_positions": [3],
            "end_positions": [3],
        }
    )
    args = TrainingArguments(
        output_dir=str(tmp_path),
        use_cpu=True,
        report_to=[],
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=gradient_accumulation_steps,
    )
    return QuestionAnsweringTrainer(
        model=model,
        processing_class=tokeniser,
        args=args,
        train_dataset=dummy_dataset,
        eval_dataset=dummy_dataset,
        compute_metrics=lambda pred: {},
        callbacks=[],
        data_collator=DataCollatorWithPadding(tokenizer=tokeniser, padding="longest"),
    )


def _build_qa_tokeniser(model_max_length: int = 128) -> PreTrainedTokenizerFast:
    """Create a minimal fast WordLevel tokeniser suitable for QA tests.

    Args:
        model_max_length (optional):
            Maximum sequence length configured on the tokeniser. Defaults to 128.

    Returns:
        A configured fast WordLevel tokeniser with CLS/SEP post-processing.
    """
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "[CLS]": 2,
        "[SEP]": 3,
        "what": 4,
        "capital": 5,
        "of": 6,
        "france": 7,
        "is": 8,
        "paris": 9,
        "amsterdam": 10,
        "in": 11,
        "netherlands": 12,
        "today": 13,
    }
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_max_length=model_max_length,
    )


def _build_tiny_bert_qa(seed: int = 0) -> BertForQuestionAnswering:
    """Create a deterministic tiny `BertForQuestionAnswering` model.

    Args:
        seed (optional):
            Random seed for initialising weights. Defaults to 0.

    Returns:
        A tiny `BertForQuestionAnswering` model in eval mode (no dropout noise).
    """
    torch.manual_seed(seed=seed)
    config = BertConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=128,
        pad_token_id=0,
    )
    model = BertForQuestionAnswering(config=config)
    model.eval()
    return model


def _pad_qa_batch(
    sequences: list[list[int]],
    start_positions: list[int],
    end_positions: list[int],
    width: int,
    pad_token_id: int = 0,
) -> dict[str, torch.Tensor]:
    """Build a right-padded QA input batch at an explicit sequence width.

    Args:
        sequences:
            Unpadded `input_ids` sequences.
        start_positions:
            Gold start token indices for each example.
        end_positions:
            Gold end token indices for each example.
        width:
            Target padded sequence length.
        pad_token_id (optional):
            Token ID used for right padding. Defaults to 0.

    Returns:
        Dictionary of padded `input_ids`, `attention_mask`, `start_positions`, and
        `end_positions` tensors.
    """
    padded_ids = [seq + [pad_token_id] * (width - len(seq)) for seq in sequences]
    attention_mask = [[1] * len(seq) + [0] * (width - len(seq)) for seq in sequences]
    return {
        "input_ids": torch.tensor(data=padded_ids, dtype=torch.long),
        "attention_mask": torch.tensor(data=attention_mask, dtype=torch.long),
        "start_positions": torch.tensor(data=start_positions, dtype=torch.long),
        "end_positions": torch.tensor(data=end_positions, dtype=torch.long),
    }


class TestQuestionAnsweringTrainerEvaluate:
    """Verify QA validation skips logits while test evaluation computes spans."""

    def test_evaluate_restores_state_on_exception(self, tmp_path: Path) -> None:
        """Restore `compute_metrics` and keep `prediction_loss_only` on failure.

        Args:
            tmp_path:
                Temporary directory for trainer output files.
        """
        tokeniser = _make_fast_qa_tokeniser(model_max_length=64)
        prepared_val = Dataset.from_dict(
            {
                "input_ids": [[2, 4, 6]],
                "attention_mask": [[1, 1, 1]],
                "start_positions": [2],
                "end_positions": [2],
            }
        )

        class FailingQAModel(torch.nn.Module):
            """Raise a deterministic error during forward evaluation."""

            def forward(
                self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                start_positions: torch.Tensor | None = None,
                end_positions: torch.Tensor | None = None,
            ) -> QuestionAnsweringModelOutput:
                """Raise a runtime error to exercise exception cleanup.

                Args:
                    input_ids:
                        Token ID batch tensor.
                    attention_mask (optional):
                        Attention mask tensor. Defaults to None.
                    start_positions (optional):
                        Target start positions. Defaults to None.
                    end_positions (optional):
                        Target end positions. Defaults to None.

                Raises:
                    RuntimeError: Always raised to test state restoration.
                """
                raise RuntimeError("boom during validation")

        def dummy_metrics(eval_pred: EvalPrediction) -> dict[str, float]:
            """Return an empty metric dictionary.

            Args:
                eval_pred:
                    Evaluation predictions, unused.

            Returns:
                An empty metric dictionary.
            """
            return {}

        trainer = QuestionAnsweringTrainer(
            model=FailingQAModel(),
            processing_class=tokeniser,
            args=TrainingArguments(
                output_dir=str(tmp_path),
                per_device_eval_batch_size=1,
                use_cpu=True,
                report_to=[],
                prediction_loss_only=False,
            ),
            train_dataset=prepared_val,
            eval_dataset=prepared_val,
            compute_metrics=dummy_metrics,
            callbacks=[],
            data_collator=DataCollatorWithPadding(
                tokenizer=tokeniser, padding="longest"
            ),
        )

        with pytest.raises(RuntimeError, match="boom during validation"):
            trainer.evaluate()

        assert trainer.compute_metrics is dummy_metrics
        assert trainer.args.prediction_loss_only is False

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
                prediction_loss_only=False,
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
        assert trainer.compute_metrics is capture_metrics
        assert trainer.args.prediction_loss_only is False

        observed_loss_only_flags.clear()
        test_metrics = trainer.evaluate(
            eval_dataset=prepared_test,
            orig_eval_dataset=orig_test,
            metric_key_prefix="test",
        )
        assert test_metrics["test_f1"] == 100.0
        assert observed_loss_only_flags
        assert all(flag is False for flag in observed_loss_only_flags)
        assert trainer.compute_metrics is capture_metrics
        assert trainer.args.prediction_loss_only is False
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
