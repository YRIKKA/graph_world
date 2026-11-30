# Local model specifications

Inkling 2 Mini uses **2.17 GB less disk space** than frozen Qwen3.8-27B, about **9.7% less**. In the saved vLLM run, both models used roughly **18 GiB of GPU memory** during model loading.

## Checkpoints

| Specification | Inkling 2 Mini | Frozen Qwen3.8-27B |
|---|---|---|
| Local directory | `models/inkling-mini` | `models/qwen-frozen` |
| Disk space used | **20.19 GB (18.81 GiB)** | **22.36 GB (20.83 GiB)** |
| Weight files | 19.53 GB main checkpoint and a 636 MB BF16 multi-token prediction module | 22.34 GB in one checkpoint stored as a Hugging Face cache blob |
| Quantization | Mixed **NVFP4** and **MXFP8** expert weights. Other tensors use BF16 or FP32. | **bitsandbytes NF4** with double quantization and FP16 compute in the checkpoint config. The vision tower, output head, and some projections are exempt from quantization. Roughly half the checkpoint bytes are FP16. |
| Architecture | **26.4B** total parameters, **3.4B** active and **5.4B** effective active per token with looping. The middle 12 of 24 decoder layers run three times. | **27B** dense model with 64 decoder layers and a mix of linear and full attention. The checkpoint identifies the architecture as `Qwen3_5ForConditionalGeneration`. |
| Inputs and output | Text and image inputs, text output | Text, image, and video inputs, text output |
| Configured context limit | **1,048,576** tokens | **262,144** tokens |

Disk figures reflect allocated filesystem space. The entire `models` directory occupies **43.92 GB (40.91 GiB)**, including **1.37 GB (1.27 GiB)** for the separate `.vllm-inkling` Python environment. Quantization and weight sizes were checked against the local configs and SafeTensors headers. [Inkling model card](../../models/inkling-mini/README.md) · [Inkling model config](../../models/inkling-mini/config.json) · [Inkling quantization config](../../models/inkling-mini/hf_quant_config.json) · [Qwen checkpoint config](../../models/qwen-frozen/models--unsloth--Qwen3.8-27B-unsloth-bnb-4bit/snapshots/8aa5f05d26b7205477066e1449e0af13f762a299/config.json)

## GPU memory in the saved run

vLLM reported **18.24 GiB for Inkling** and **18.08 GiB for Qwen** during model loading. Both servers used a **32,768-token** context cap with speculative decoding disabled. Total serving memory also includes the KV cache and runtime overhead. [Inkling server log](../experiment_arc3/runs/20261126002253/models/inkling-mini/model_server.log#L46) · [Qwen server log](../experiment_arc3/runs/20261126002253/models/qwen-frozen/model_server.log#L555)

## Local benchmark results

- **MOSP.** Inkling scored **3.012/4** to Qwen’s **2.540/4** on the combined post hoc metric and had lower mean latency with the inference stacks used in that run. [MOSP report](mosp_20261129130057.md)
- **ARC-AGI-3.** Qwen cleared **3 levels** to Inkling’s **1** across seven games. The run attempted one pass per model per game, and six of seven passes per model ended in errors. [ARC-AGI-3 report](arc3_20261126002253.md)
