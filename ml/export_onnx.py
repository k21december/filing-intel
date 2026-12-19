"""Export a fine-tuned DistilBERT (saved by the Kaggle kernel) to ONNX, then dynamic int8. CPU, no training.

    python -m ml.export_onnx data/kaggle_out/a/event_type_model data/models/event_type_int8.onnx

Why the settings: the first run quantized inside Kaggle with onnxruntime defaults (per-tensor
int8 on every MatMul and the embedding Gather). That model agreed with torch on only 43% of
test rows. Here we quantize only MatMul weights, per output channel, full 8-bit range.
A 150-row test on task (b) (BUILDLOG 2026-12-18) compared: per-channel + reduce_range corr 0.47 with
the GPU probabilities, per-tensor 0.86, per-channel 0.92 (AUC 0.672 vs GPU 0.673), so per-channel it is.
Embeddings, LayerNorm and softmax stay fp32. ml.onnx_check then measures agreement with the
GPU predictions on real test rows.
"""
import os
import sys
import tempfile
from pathlib import Path


def export(model_dir: str, out: str, max_len: int = 512):
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification

    m = AutoModelForSequenceClassification.from_pretrained(model_dir, torch_dtype=torch.float32,
                                                           attn_implementation="eager").eval()

    class Logits(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask):
            return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

    ids = torch.randint(1000, 2000, (1, 64))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        fp32 = os.path.join(d, "m.onnx")
        torch.onnx.export(Logits(m), (ids, torch.ones_like(ids)), fp32, dynamo=False, opset_version=17,
                          input_names=["input_ids", "attention_mask"], output_names=["logits"],
                          dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"},
                                        "logits": {0: "b"}})
        quantize_dynamic(fp32, out, weight_type=QuantType.QInt8, per_channel=True, reduce_range=False,
                         op_types_to_quantize=["MatMul"])
    return out


if __name__ == "__main__":
    print(export(sys.argv[1], sys.argv[2]))
