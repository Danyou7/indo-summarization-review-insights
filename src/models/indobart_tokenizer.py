"""IndoBART tokenizer wrapper.

`indobenchmark/indobart-v2` needs `IndoNLGTokenizer` (package `indobenchmark-toolkit`,
last released 2023). This subclass fixes what breaks with current transformers 4.x:
`pad` (gets `padding_side`), `decode` (gets extra kwargs from `batch_decode`) and the
missing `save_vocabulary` (needed by the Trainer to save checkpoints).

IndoNLG sequence format for IndoBART:
    encoder input : <s> X </s> [indonesian]
    labels        : <s> Y </s> [indonesian]
    decoder input : [indonesian] <s> Y </s>
MBart's `shift_tokens_right` moves the last non-pad label token ([indonesian]) to
the front, so passing `labels` is enough during training. For generation, set
`decoder_start_token_id = LANG_ID`.
"""

from __future__ import annotations

import os
import shutil

from indobenchmark import IndoNLGTokenizer
from transformers import PreTrainedTokenizer

LANG_TOKEN = "[indonesian]"


class IndoBARTTokenizer(IndoNLGTokenizer):
    """IndoNLGTokenizer with call signatures compatible with transformers 4.46-4.x."""

    @property
    def lang_id(self) -> int:
        return self.special_tokens_to_ids[LANG_TOKEN]

    def pad(self, *args, **kwargs):
        # Generic padding; IndoNLG's override only adds decoder_* handling we don't use.
        return PreTrainedTokenizer.pad(self, *args, **kwargs)

    def decode(self, token_ids, skip_special_tokens: bool = False, **kwargs) -> str:
        return super().decode(token_ids, skip_special_tokens=skip_special_tokens).strip()

    def save_vocabulary(self, save_directory: str, filename_prefix: str | None = None):
        name = (f"{filename_prefix}-" if filename_prefix else "") + "sentencepiece.bpe.model"
        out = os.path.join(save_directory, name)
        if os.path.abspath(self.vocab_file) != os.path.abspath(out):
            shutil.copyfile(self.vocab_file, out)
        return (out,)

    def encode_with_specials(self, text: str, max_length: int) -> list[int]:
        """`<s> text </s> [indonesian]`, truncating the text so the total fits `max_length`."""
        ids = self(text, add_special_tokens=False, truncation=True, max_length=max_length - 3)
        return [self.bos_token_id, *ids["input_ids"], self.eos_token_id, self.lang_id]


if __name__ == "__main__":
    tok = IndoBARTTokenizer.from_pretrained("indobenchmark/indobart-v2")
    ids = tok.encode_with_specials("Polisi menangkap pencuri di Jakarta .", max_length=512)
    assert ids[0] == tok.bos_token_id and ids[-2:] == [tok.eos_token_id, tok.lang_id]
    assert tok.lang_id == 40002
    # Truncation keeps the special tokens at the end.
    short = tok.encode_with_specials("kata " * 100, max_length=10)
    assert len(short) == 10 and short[-2:] == [tok.eos_token_id, tok.lang_id]
    # batch_decode works (extra kwargs) and drops special/lang tokens; model is lowercase.
    assert tok.batch_decode([ids], skip_special_tokens=True, clean_up_tokenization_spaces=True) == [
        "polisi menangkap pencuri di jakarta ."
    ]
    # Generic padding, right side, as used by DataCollatorForSeq2Seq.
    long_ = tok.encode_with_specials("kata " * 100, max_length=20)
    batch = tok.pad({"input_ids": [long_, short]}, padding=True)
    assert [len(x) for x in batch["input_ids"]] == [20, 20]
    assert batch["input_ids"][1][-1] == tok.pad_token_id
    assert batch["attention_mask"][1] == [1] * 10 + [0] * 10
    # Save + reload round trip (the Trainer saves the tokenizer with every checkpoint).
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        tok.save_pretrained(d)
        again = IndoBARTTokenizer.from_pretrained(d)
        assert again.encode_with_specials("Polisi menangkap pencuri di Jakarta .", 512) == ids
    print("indobart_tokenizer self-check passed")
