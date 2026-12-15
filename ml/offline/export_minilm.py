"""Export the multilingual review encoder to int8 ONNX, with its tokenizer (contracts.md §4.2).

Writes <artifacts>/models/{review_encoder.onnx, tokenizer/}. Needs the "ml" extra.

Usage: python ml/offline/export_minilm.py [--artifacts data/artifacts] [--force]
"""

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def export(target: Path) -> None:
    """Token embeddings plus mean pooling in one graph, weights quantized to int8."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(MODEL, attn_implementation="eager").float().eval()

    class Pooled(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask):
            hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            return (hidden * mask).sum(1) / mask.sum(1)

    target.mkdir(parents=True, exist_ok=True)
    example = (torch.ones((2, 8), dtype=torch.long), torch.ones((2, 8), dtype=torch.long))
    with tempfile.TemporaryDirectory() as tmp:
        full = Path(tmp) / "model.onnx"
        axes = {0: "batch", 1: "tokens"}
        torch.onnx.export(Pooled(), example, str(full), input_names=["input_ids", "attention_mask"],
                          output_names=["embedding"], opset_version=17, dynamo=False,
                          dynamic_axes={"input_ids": axes, "attention_mask": axes, "embedding": {0: "batch"}})
        # per channel and 7 bits: without VNNI, full int8 weights can saturate on x86
        quantize_dynamic(full, target / "review_encoder.onnx", weight_type=QuantType.QInt8,
                         per_channel=True, reduce_range=True)
    with tempfile.TemporaryDirectory() as tmp:
        AutoTokenizer.from_pretrained(MODEL).save_pretrained(tmp)
        (target / "tokenizer").mkdir(exist_ok=True)
        shutil.copy(Path(tmp) / "tokenizer.json", target / "tokenizer" / "tokenizer.json")


def fidelity(artifacts: Path, sample: int = 100) -> None:
    """Cosine between the int8 model and the original one on a sample of catalog texts."""
    from sentence_transformers import SentenceTransformer

    from compare_doc_text import embed
    from ml.engine.text_encoder_onnx import encode_texts

    texts = pl.read_parquet(artifacts / "catalog_base.parquet")["doc_text"].sample(sample, seed=0).to_list()
    reference = embed(texts, SentenceTransformer(MODEL, device="cpu"))
    cosine = (encode_texts(texts) * reference).sum(1)
    print(f"int8 vs original on {sample} texts: cosine mean {cosine.mean():.4f}, min {cosine.min():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=ROOT / "data/artifacts")
    parser.add_argument("--force", action="store_true", help="overwrite an existing export")
    args = parser.parse_args()
    target = args.artifacts / "models"
    if (target / "review_encoder.onnx").exists() and not args.force:
        raise SystemExit(f"{target} already has a model; use --force to overwrite it")

    os.environ["DATA_DIR"] = str(args.artifacts)  # where the engine loads the encoder from
    export(target)
    size = (target / "review_encoder.onnx").stat().st_size / 1e6
    print(f"wrote {target} (model {size:.0f} MB)")
    fidelity(args.artifacts)


if __name__ == "__main__":
    main()
