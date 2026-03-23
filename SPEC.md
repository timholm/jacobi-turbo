# jacobi-turbo

**Language:** python
**Source:** https://arxiv.org/abs/2603.18599
**Estimated lines:** 250

## Problem

Autoregressive text-to-image models are slow and speculative decoding has low acceptance in high-entropy visual regions.

## Solution

A Jacobi speculative decoding accelerator implementing SJD-PAC's proactive drafting in high-entropy regions and adaptive continuation past initial rejections without full resampling. Achieves 3.8x lossless speedup on text-to-image benchmarks. Teams serving autoregressive image generation models buy this to cut latency by 4x.

## Expected Files

["jacobi_turbo.py","test_jacobi_turbo.py","README.md"]
