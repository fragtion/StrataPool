# StrataPool on a PlayStation 5 (gfx1013)

A PS5 running Linux can run StrataPool, alone or as a pool worker. The GPU is an RDNA 1.x part with ray tracing
(`gfx1013`, the same family as the BC-250), which AMD's ROCm does not support officially, so this is experimental.

The work is from **[strata-ps5](https://github.com/armen181/strata-ps5)** by armen181 and its continuation by
**[muller-camille](https://github.com/muller-camille/strata-ps5)** (MIT). StrataPool carries the engine part, ported to
the current engine. Their repositories have the system side: ROCm for this GPU, the rocBLAS build it needs, and example
configs.

## Build

ROCm 7.2 and its clang, then the usual HIP build for one target:

```bash
cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1013 -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_Q4S=OFF \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm -DCMAKE_PREFIX_PATH=/opt/rocm
cmake --build build --target strata -j 8
```

Add `-DSTRATA_GEOMETRY=q4_lite` for Qwen4-35B-A3B. Without it the engine is for Qwen3.8-Flash-Next and its Coder.

`STRATA_PS5_SLIM` (on by default, only for a gfx1013-only build) leaves out kernel variants this GPU never runs; they
would take RAM the experts need.

## Switches

Everything is off unless it is set, and other computers keep their kernels and defaults. Each `STRATA_PS5_*` switch is
described where the engine reads it and listed in `terminal/data/settings-register.json`. The ones that matter most:

| Switch | What it does |
| --- | --- |
| `STRATA_PS5_STAGE_PCIE=1`, `STRATA_PS5_STAGE_NC=1` | the GPU computes experts straight from the buffers they were read into |
| `STRATA_PS5_STAGE_GROW=N` | the pool of read buffers may grow to N while there is RAM, as a cache of recently read experts |
| `STRATA_PS5_RAM_TAIL_MIB=N` | part of the experts' RAM copy can be handed to a growing context and taken back |
| `STRATA_PS5_KV_GROW_RESIDENT=1`, `STRATA_PS5_POOLED_ELASTIC=1` | the context takes memory as the conversation grows |
| `STRATA_PS5_EMBED_STAGED=1` | the token table stays on the drive, its rows are read per token |
| `STRATA_PS5_GEMM=1`, `STRATA_PS5_EXPERT_BATCH=8`, `STRATA_PS5_PATTN=1` | faster prompt reading |
| `STRATA_PS5_MMVQ_WAVE=2` | faster matrix products while writing |
| `STRATA_PS5_MAP_GUARD=1` | new context memory is checked before its first use when the driver had paused the GPU |
| `STRATA_POOL_WORKER_FILE=1` | a pool worker may read its layers' experts from its drive (a PS5 cannot hold them in RAM) |

Hold the GPU clock at full speed while the engine runs (`performance` governor): without it writing is about half as fast.

### As a pool worker

Tested with the Qwen3.8-Flash-Next Coder (IQ1_M) at 262K context. The PS5 ran layers 33 to 47, a PC with an RTX 3060 the rest.

- On the PS5: `--max-context 262144 --resident-budget-gib 0.7 --prefill 2048`, no `--kv-resident`, and in `env`
  `STRATA_POOL_WORKER_FILE=1`, `STRATA_KV_HOST_LAZY=1`, `STRATA_KV_HOST_SHRINK=0` with the switches above.
- On the coordinator: `--pool-split 33` (the Pool tab's split) and `--prefill 1536`, with "Overlap the PCs" off.
- Measured: 40 to 48 tok/s on code without stand-ins (see [POOL.md](POOL.md)), about 480 tok/s on a 9.5K-token prompt. A
  251,688-token prompt read at 545 tok/s; the PS5 had 519 MB of RAM left.

### Coming from a strata-ps5 config

Strata's defaults have changed since that project's last version. In a config written for it:

- take out `--deterministic`, which now also stops experts from moving between RAM and the GPU, and add
  `"STRATA_PREFILL_CPU_SHARE": "0"` to `env`. `--pcie-frac 1` stays;
- add `--lookup-max-t 5`: longer look-ahead windows take GPU memory;
- use `--prefill 2048` at 262K: this engine keeps more experts on the card, and with `4096` a 238K-token prompt was
  refused ("the K/V cannot grow to this prompt"). Shorter prompts read equally fast with both;
- optional, for very long prompts: `--vram-reserve-mib 900` (700 by itself). More room to read in: a 238K-token prompt at
  630 tok/s instead of 569 (GSQ-RCO IQ3_XXS, one run each), for about 3% less writing speed in short chats;
- add `--conversation-spill-mib 0` if parked conversations should not be written to the drive;
- add `"STRATA_SPEC_FIXED": "1"` to `env` (`--deterministic` used to set it): the length of a draft then follows a fixed
  table. With live timings the engine stopped drafting after a 238K-token chat, while experts still came from the drive.

After a long chat the context gives its memory back to the expert cache, as in the older PS5 engine. Strata keeps it on
other AMD cards under Linux, where handing it back led to GPU page faults; `STRATA_Q4_ELASTIC_KEEP=1` keeps it here too.

Three newer defaults are left off by themselves here: the context window kept in RAM (when `--kv-grow` and
`STRATA_PS5_KV_GROW_RESIDENT=1` are set), the 8-bit prompt kernels (gfx1013 has no dot instructions) and
`HSA_USERPTR_FOR_PAGED_MEM=0` (when any `STRATA_PS5_*` switch is set). Each made the PS5 many times slower.

Not carried from strata-ps5: `--kv q5_1`, `STRATA_SPILL_DIRECT`, and the picture reader that shares the engine's RAM.
