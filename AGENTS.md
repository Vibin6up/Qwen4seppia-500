# Reproduce Qwen4 on one local GPU

1. Read README.md, REPRODUCE.md and patches/LICENSE. Report the OS, GPU name, free VRAM, CUDA compiler version, disk and RAM headroom. Never stop services, change clocks or use a busy GPU. Ask the operator which GPU and disk budget are available if unclear.
2. Run `python3 tools/verify_results.py` and `python3 verify.py` offline first. Check the pinned inputs in tools/assets.py. Get consent for the large model downloads and GPU use. Reuse matching files when available.
3. Follow REPRODUCE.md. Use a fresh build directory, stock and daily, the same hardware UUID and context, and a single loopback server at a time. Start with the documented settings on a 24 GiB RTX 3090. For less memory reduce context and disable vision together across conditions. A different quant requires new validation.
4. Compare no drafter, stock hybrid, then daily on a fresh server for each run. Repeat in reverse order if budget permits. Preserve all results, including failures. Never execute generated code or tool calls on the host.
5. Report pooled chat and Python decode separately, overall chat, first content, output lengths, truncations and checks. Flag regressions, mismatched settings and changed outputs. Keep raw runs, derived rows, binaries, weights, private paths and identifiers out of Git. Stop only processes you started. Leave existing services alone.
