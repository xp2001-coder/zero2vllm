"""Export a small, seeded Llama checkpoint with LLM Compressor on CPU."""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("--output-dir must be a fresh directory")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    import torch
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    torch.manual_seed(96)
    torch.set_num_threads(1)
    vocabulary = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    vocabulary.update({f"t{index}": index + 4 for index in range(60)})
    word_level = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    word_level.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=word_level,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="</s>",
        unk_token="<unk>",
    )

    config = LlamaConfig(
        vocab_size=len(vocabulary),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    args.output_dir.mkdir(parents=True)
    baseline = args.output_dir / "baseline"
    compressed = args.output_dir / "compressed"
    model = LlamaForCausalLM(config).eval()
    model.save_pretrained(baseline)
    tokenizer.save_pretrained(baseline)

    recipe = QuantizationModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"])
    oneshot(
        model=str(baseline),
        tokenizer=tokenizer,
        recipe=recipe,
        pipeline="datafree",
        output_dir=str(compressed),
    )
    print(f"Baseline checkpoint: {baseline}")
    print(f"Compressed checkpoint: {compressed}")


if __name__ == "__main__":
    main()
