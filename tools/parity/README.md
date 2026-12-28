# Attention and expert replay on SM86

These three low-level bridges expose the forward calculations used for the experiment 33 diagnostics. They depend on [Seppia v0.8.5](https://github.com/sfumato-ai/seppia/tree/v0.8.5) and its [license](../../patches/LICENSE). The original kernels and quantized engine are upstream work. The adapters connect those kernels to device tensors for numerical comparisons. They do not implement a trainer, a backward pass or a serving extension.

From the repository root with a prepared [Lane134 source tree](../../LANE134.md) and CUDA 13.5, compile into a fresh directory with

```bash
bash tools/parity/build.sh runs/lane134/source runs/parity-build
```

The script only compiles. The caller owns all allocations and is responsible for size, dtype, contiguity and lifetime through stream completion. Use one current CUDA stream and contiguous, 16-byte-aligned device buffers on the same SM86 device. Never pass host pointers. Check return codes and synchronize before reading or releasing buffers. The wrappers cannot validate allocation sizes. Their fixed shapes target batch one, 2–128 unpadded rows. No cache or concurrent use.

## Inputs and outputs

- `rec36.so` exposes `capacity(n)` in bytes and `run36`. Use BF16 packed QKVZ [n,12288], beta/alpha [n,64], FP32 convolution weights [8192,4], negative decay and bias [32] each and norm [128]. Start convolution state [3,8192] and recurrent state [32,16384] at FP32 zero. Both update in place. Core and gated outputs are BF16 [n,4096]. Use tiled heads, 16 keys and 32 values, with 128 channels per head. Supply a separate scratch allocation of exactly the returned size.
- `kernels37.so` exposes `size37(n)` in bytes and `expert37`. Use BF16 inputs [n,2048], FP32 logits [n,256], split gate then up IQ4_XS bytes [256,1024,1088] and Q4_K down bytes [256,2048,288]. These are row-major packed GGUF tensors. Verify the type codes 23 and 12 respectively. The kernel writes int32 IDs and FP32 weights [n,8], BF16 activations [8n,512], BF16 down values [8n,2048] and BF16 result [n,2048]. Provide separate int8 scratch [n,4096], FP32 scratch [n,256], int32 permutation [n,8] and exact `size37(n)` byte workspace. The up activation is expert-sorted. Invert the flattened destination permutation before comparing with slot order. The down result already uses slot order.
- `blend37.so` exposes `blend`. A null gate selects the BF16 SwiGLU path on [n,512] tensors. With BF16 gate logits [n,1], combine routed and shared [n,2048] tensors using FP32 sigmoid and fused multiply-add before the BF16 cast. The subsequent residual uses the FP32 injection coefficient for each of four streams.

## CPU check of the weighted sum

Use Python 3 with NumPy 2.x. The replay consumes your own local synthetic captures. The probe points are in `src/nn/moe.cpp` around the call to `kernels::moe::combine`. Copy the down buffer and weights there and the combined output immediately afterwards. Synchronize that stream before saving. Keep captures outside Git. Each file starts with three little-endian signed int32 numbers specifying rows, columns and element width, then contiguous row-major bytes.

| Example file | Shape | Width |
|---|---|---|
| down.bin | [8n,2048] | 2 bytes, raw BF16 |
| weights.bin | [n,8] | 4 bytes, FP32 |
| target.bin | [n,2048] | 2 bytes, raw BF16 |

```bash
python3 -B tools/riemann_replay.py 30 down.bin weights.bin target.bin
python3 -B -m unittest discover -s tools -p 'test_riemann_replay.py'
```

The tool prints mismatch counts. The native operation rounds each FP32 product and adds in top-k slot order with a separate FP32 addition. Round to BF16 once at the end. The other modes separately round the weights, round each product and addition, or do both. Results assume finite, normal-range inputs. See [experiment 33](../../RIEMANN33.md) for sample sizes and limitations.
