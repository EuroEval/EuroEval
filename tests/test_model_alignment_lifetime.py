"""Tests for model alignment resource ownership."""

import gc
import weakref

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import BertConfig, BertForMultipleChoice, PreTrainedTokenizerFast

from euroeval.benchmark_modules.hf import align_model_and_tokeniser


def test_aligned_encoder_model_can_be_garbage_collected() -> None:
    """Alignment should not retain a model after its caller releases it."""
    model = BertForMultipleChoice(
        BertConfig(
            vocab_size=4,
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            max_position_embeddings=8,
        )
    )
    tokenizer_backend = Tokenizer(WordLevel(vocab={"[UNK]": 0}, unk_token="[UNK]"))
    tokeniser = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_backend, unk_token="[UNK]"
    )
    model_reference = weakref.ref(model)

    align_model_and_tokeniser(
        model=model, tokeniser=tokeniser, model_max_length=8, is_multiple_choice=True
    )
    del model
    gc.collect()

    assert model_reference() is None
