<h1 align="center">StrataPool</h1>

<p align="center"><b>Strata, pooled: several PCs on your network as one</b></p>

> **This is StrataPool's README, not Strata's.** StrataPool is a fork of [Strata](https://github.com/Niko1221/Strata)
> by Niko1221, kept in step with its releases. For everything about Strata itself (the model and its sizes, which
> graphics cards and how much RAM, the app, the API, troubleshooting), read
> **[Strata's own README](https://github.com/Niko1221/Strata#readme)**. It all applies to StrataPool unchanged.

StrataPool adds a **Pool** tab that lets Strata use more than one PC:

- **Split layers:** the PCs divide one model's layers. Each holds its layers' experts in its own VRAM and RAM and its
  share of the context, so together they cache far more of the model than one PC can.
- **Share requests:** every PC runs the whole model. A chat runs on the PC that holds its conversation, else on an
  idle one, so two chats (or an agent's subtasks) run on two PCs at once.

## What to expect

A pool helps most when one PC cannot cache the model well: a mixture-of-experts model whose experts do not fit in
one card's VRAM. Our pair is a desktop (RTX 3060 12 GB, Core i5-12600KF, 64 GB of RAM) and a gaming laptop (RTX 5060
Laptop GPU 8 GB, Core i7-14650HX, 32 GB), both on Windows 11 on a wired 1 Gbps LAN, running Qwen3.8-Flash-Next
**Coder IQ1_M**. Against the desktop alone:

| | What to expect |
| --- | --- |
| **One chat, writing** (Split layers, the defaults) | about **20-30% faster**, the most on prose |
| **+ Overlap the PCs** | a few percent more on code, about the same on prose |
| **Two chats** | about **25-30% more** tokens per second in total: Share requests runs one on each PC; the split runs them one after the other, each at the split's speed |
| **Switching agent conversations** | as quick as on one PC: each PC restores its part of a parked conversation instead of reading it again |
| **Reading a long prompt** | about **a third slower**: every chunk also passes through the slower PC's layers |
| **Several chats at once** (batch slots in a split) | slower on a two-PC home pool; it is for pools that serve many agents at once |

The ranges come from our runs on that pair with [terminal/tools/pool_bench.py](terminal/tools/pool_bench.py) (greedy decoding, the
same text for every setup) in October 2026, on StrataPool versions from Strata 0.1.40 to 0.1.45. In long agent
sessions on StrataPool with Strata 0.1.45 (100-170K tokens of context, temperature 0.6), the split wrote about 45-75
tokens/s and read new prompt text at about 1,100 tokens/s. Your PCs will differ: `terminal/tools/pool_bench.py` sends the same
requests to any server, so run it against each PC alone, the split and Share requests to measure your own pool.

**Where the speed comes from:** memory, not compute. A 12 GB card holds a few thousand of the model's experts and
the CPU computes the rest. Split, each PC caches the experts of its own layers, so more of every word runs on a GPU.
A pool never adds the GPUs together on one word: each word passes through the layers in turn, so the PCs take turns.
That is why the gain is largest when a model is too big for one PC to cache well, and why Share requests adds chats,
not speed per chat.

**Getting the most from it:**

- **Wired network.** Wi-Fi works, but every word crosses it. The `f16` wire format (Pool tab) sends half the bytes
  of `f32`.
- **Keep VRAM free on each PC at long contexts** (`--vram-reserve-mib` in the model's config; about 1,400-1,600 MiB
  on a 12 GB card). A card that fills up during a long prompt makes Windows move GPU memory to RAM: our desktop, with
  770 MiB free, read a 168K-token prompt at about 500 tokens/s instead of about 1,100, and once it reached 0 MiB a
  window stalled.
- **Defaults first.** Split layers with Several chats off is the fastest setup on a two-PC pool; turn on Overlap
  the PCs if your replies are mostly code.

<a id="how-does-it-work"></a>

## What StrataPool adds

- **The Pool tab:** this PC's role (alone, Share requests, split coordinator or worker), the workers found on the
  network, the layer map with each PC's experts in VRAM, and the switches below. Every setting is in
  [docs/POOL.md](docs/POOL.md).
- **Split layers over the network:** a coordinator runs the first layers, the head, sampling and the draft layer;
  workers run the rest. Each PC loads only its own layers' weights and experts, keeps its own share of the context,
  and learns its own expert ranking. The split is placed automatically from each PC's VRAM and RAM (including what
  Windows lets a program pin) and refines itself from the timings it measures.
- **Share requests:** each chat runs on the PC that holds its conversation, else on an idle one; a PC that goes away
  is skipped.
- **Parked conversations across the split:** switching between chats or subagents restores each PC's part of the
  conversation instead of reading it again, and a sibling subagent borrows the shared start of a parked one.
- **Overlap the PCs** (one chat): the coordinator starts the next window while the workers finish the current one.
- **Several chats at once / Drafts in several chats:** batch slots pipelined across the PCs, each chat with its own
  repetition penalties.
- **For each PC alone too:** faster prompt tokenizing on long conversations, IQ1_S models on the GPU and the CPU, and
  the fixes listed under Credits.

## What you need

- Two or more PCs on the same local network, each able to run Strata
  ([what Strata needs](https://github.com/Niko1221/Strata#what-you-need)). For Split layers, each needs an NVIDIA
  card (RTX 20 or newer, 8 GB or more) and **the same model and size** installed.
- A wired network is best. Wi-Fi works, but slower.
- **Qwen4-35B-A3B** (Strata 0.2.26) comes two ways, and the pool covers one of them:
  - **Unsloth's GGUF builds** (UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS and Unsloth's other quants) run on Strata's own
    engine compiled for Qwen4's shape. Split layers and Share requests work with them: build that engine with
    `-DSTRATA_GEOMETRY=q4_lite` (one engine per model shape; a PC that also runs Flash-Next keeps both). The pool
    runs them without Loop (2 steps): its looped layers would cross the split, so a pool PC starts with Loop off.
    Measured on a 12 GB RTX 3060 PC with 64 GB RAM plus an 8 GB RTX 5060 laptop (1 Gbps): UD-Q4_K_M decodes 53-61
    tok/s split vs 63-66 on the desktop alone, UD-Q8_K_XL 36-41 vs ~42; long prompts ~1,430-1,700 tok/s either way.
    An A3B model that one PC holds runs best on that PC alone; split it when no single PC holds the quant you want:
    UD-Q8_K_XL on a 22 GB Linux PC (RTX 3060) plus the same laptop, neither of which runs it alone, decoded 31-51
    tok/s and read long prompts at ~1,650-1,680 tok/s (`STRATA_POOL_RAM_HEADROOM_GIB=5` on the coordinator,
    `STRATA_POOL_PIN_GIB=18` on the laptop: the experts fill both PCs' RAM). Two 12 GB cards (the 64 GB desktop plus
    that Linux PC) decode UD-Q8_K_XL at 47.5-49 tok/s vs ~42 on the desktop alone (their cards hold three times the
    experts), but read long prompts slower (~1,260 vs ~1,700 tok/s).
  - **Strata's own packs** (Compact, Balanced, Ultra: `.strata` files) run on a separate engine, `strata-q4-lite`,
    which has no layer split. StrataPool carries it unchanged, so each PC runs them alone exactly as in Strata, and
    Share requests can use them. **Split layers with these packs is pending.** On the same 12 GB RTX 3060 desktop
    alone (Strata 0.2.28, engine 0.1.75, 32K context): Compact decodes 61-63 tok/s (70-74 on code, 57-58 on prose
    with its MTP drafter) and reads long prompts at ~1,000 tok/s; Balanced 23-26 and Ultra ~18 tok/s (only 31% and
    24% of their experts fit the card; their drafter does not help), prompts ~210-280. UD-Q4_K_M in the same session:
    66-67 tok/s, ~2,040 on prompts. On a 12 GB card the GGUF build is the faster Qwen4, except Compact with its
    drafter on code.
- DeepSeek-V4.1-Flash-1214 runs on Strata's own engine for it (`strata-dsv41`, since Strata 0.2.39). It has no layer
  split over the network, so it cannot take part in Split layers. The older 1017 build is gone since 0.2.14.

## Install

[Download StrataPool](https://github.com/fragtion/StrataPool/archive/refs/heads/main.zip) and unzip it (or
`git clone` it) on every PC. **Windows:** double-click **`START-HERE.bat`**. **Linux:** run **`./setup.sh`**. Setup
asks the same questions as Strata's and finds the models an existing Strata install already downloaded.

The first start compiles StrataPool's engine (10-20 minutes, once; setup installs the compiler and the CUDA toolkit
itself), because Strata's ready-made engines do not include the layer split. Share requests works with any engine.

Then run `POOL-FIREWALL.bat` as administrator on each PC (and `POOL-INTEGRITY.bat` after each new engine, see
[large pages](docs/POOL.md#windows-large-pages-and-the-low-integrity-label)), open the app's **Pool** tab and pick a mode. The steps for
each mode, every setting, what each PC holds and what is not supported yet: **[docs/POOL.md](docs/POOL.md)**.
`POOL-SELFTEST.bat` checks the whole split on one PC first.

## Branches

`main` is Strata's history plus one commit holding all of StrataPool's changes; that commit is replaced at each sync,
so `main` is force-pushed. Every change one by one is on
**[`pool-support`](https://github.com/fragtion/StrataPool/tree/pool-support)**, which has the same files as `main` and
only moves forward. When Strata rewrote its own history (October 2026), `pool-support`'s commits were replayed onto it
once; both branches from before that are kept as the tags `archive/main-before-upstream-rewrite` and
`archive/pool-support-before-upstream-rewrite`.

## Credits and license

The engine, the installer, the app and almost everything else is [Strata](https://github.com/Niko1221/Strata) by
Niko1221 and its contributors ([support Strata](https://buymeacoffee.com/strataengine)). The model is
[Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the Qwen team; Strata's README lists the
compressed versions and every credit. StrataPool is open source under the [MIT License](LICENSE), like Strata. A few
parts and every model have their own licenses ([which ones](docs/HOW_IT_WORKS.md#license)).

**Code StrataPool carries that is not (yet) in Strata's own releases.** Thanks to everyone below; each item is credited
in its commit on `pool-support`. Where we measured an effect, it is given; the others are fixes or were not
measured on their own.

| Who | What | What it does for StrataPool |
| --- | --- | --- |
| [architectds](https://github.com/architectds/Strata) | pipelined decode: the verified window served first, the prompt lookup carried across windows, the gate at 0.10 | **Overlap the PCs**, measured 6% slower than the defaults before, now code +8%, prose -3%, the document answer +3% |
| BlueKingMuch - [#1163](https://github.com/Niko1221/Strata/pull/1163), [#1164](https://github.com/Niko1221/Strata/pull/1164) (in Strata since 0.1.45) | a parked conversation's reserve kept small | the split's version of #1164's sibling borrow: each PC borrows its own part, so sibling subagents stop re-reading each other's history |
| Vadim / tirex999 ([DACAN](https://github.com/tirex999/DACAN)) | parked conversations with KV streaming (the idea) | led to parked conversations across the split (above) |
| Anon - [#652](https://github.com/Niko1221/Strata/pull/652) | only the tokens a verify window hands out are committed | |
| ATIVX928 - [#1019](https://github.com/Niko1221/Strata/pull/1019) | the int8 K/V gather decodes 8 values per thread | |
| Maxim Shipko - [#1064](https://github.com/Niko1221/Strata/pull/1064) | commit limits applied after an allocation failure | |
| sergiywith - [#1231](https://github.com/Niko1221/Strata/pull/1231), [#1284](https://github.com/Niko1221/Strata/pull/1284) (#1284 in Strata since 0.1.52; #1231's mapping since 0.2.14, Strata's kv_grow_start) | the elastic K/V without a lend; `--adapt-decay` checked | |
| Yxmura - [#1374](https://github.com/Niko1221/Strata/pull/1374) | IQ1_S on the GPU and on AVX2; IQ1_S and IQ1_M on AVX-512 | Unsloth's UD-IQ1_S models run, on every PC of a pool. Since Strata 0.1.49 the AVX2 IQ1_M rows are Strata's own (in 0.1.52 bit-identical to ggml and 7-30% faster per expert than #1374's in our kernel test), and StrataPool sends Qwen's IQ1_M experts to them |
| anon761 - [#1247](https://github.com/Niko1221/Strata/pull/1247) | a layer split inside one PC: `--prefill-help` | for a pool PC with two cards |
| Jeremiah Ritchey - [#1290](https://github.com/Niko1221/Strata/pull/1290) | batch-MTP drafters share their weights fully; a slot's draft row only where the context and its answer leave room | **Drafts in several chats** holds less VRAM |
| lask3802 - [#1748](https://github.com/Niko1221/Strata/pull/1748) (the idea) | a layer split across PCs over TCP ("remote stage"), with every measurement written down | the Windows clock finding behind `POOL-CLOCKS.bat`; workers take the coordinator's `STRATA_ROUTE_TAIL_SKIP` |
| Xiaomi2008 - [#1911](https://github.com/Niko1221/Strata/pull/1911), [#1912](https://github.com/Niko1221/Strata/pull/1912) (in Strata since 0.1.52 and 0.1.45) | free VRAM through NVML on Windows (opt-in) | `--pool-affinity measure` times a pool PC's own layers |
| xrip - [#1823](https://github.com/Niko1221/Strata/pull/1823) | whole messages remembered by the tokenizer | |
| Saber - [#1362](https://github.com/Niko1221/Strata/pull/1362) | a tool-call text fix | |
| Scott Page - [#3789](https://github.com/Niko1221/Strata/pull/3789) (dropped 2026-11-11: Strata now reads the process names first, its own fix) | Windows: the orphan search before an engine start lists processes by command line only (6.2 s -> 0.1 s) |  |
| macintog - [#3971](https://github.com/Niko1221/Strata/pull/3971) (dropped in 0.2.14: Strata's own thinking-budget hold, `GEN hold`, covers it) | the thinking budget's continuation keeps the tokens generated past the cut |  |
| suifei - [#4340](https://github.com/Niko1221/Strata/pull/4340) (open PR) | a long prompt read keeps clients that count events alive | long pool prompt reads no longer time out in strict clients |
| Amit Tsur (Tsury) - [#4132](https://github.com/Niko1221/Strata/pull/4132) (in Strata since 0.2.8) | a string argument that quotes a tool call stays exact |  |
| chaog992 - [#3517](https://github.com/Niko1221/Strata/pull/3517) (open PR) | the retention pin follows the system-prompt root |  |
| merbanan - [#4039](https://github.com/Niko1221/Strata/pull/4039) (in Strata since 0.2.10) | `STRATA_PF_GROUP_SCRATCH`, `STRATA_PF_HC_REGION` (opt-in, bitwise) | forwarded to the workers; see docs/POOL.md |
| sergiywith - [#2968](https://github.com/Niko1221/Strata/pull/2968) (open PR) | experts staged from the resident arena keep the full ring |  |
| Vop3p - [#3382](https://github.com/Niko1221/Strata/pull/3382) (in Strata since 0.2.10) | `STRATA_PREFILL_CPU_SHARE_BATCH` (opt-in) | coordinator only |
| Stefano Sinden (bitaccesscomau) - [#4283](https://github.com/Niko1221/Strata/pull/4283) (in Strata since 0.2.10) | `STRATA_PREFILL_ROUTED_STREAM` (opt-in): unrouted streamed experts not copied | forwarded to the workers |
| Vop3p - [#3095](https://github.com/Niko1221/Strata/pull/3095) (in Strata since 0.2.10) | `STRATA_PW_WITH_BATCH`: a request that is alone keeps the pipelined windows beside batch slots | **Overlap the PCs** with **Several chats** on: a chat that is alone keeps the overlap (set by the Pool tab when both are ticked) |
| sangharshadhyeta - [Strata-HotRod](https://github.com/sangharshadhyeta/Strata-HotRod) (ported, not merged) | the stand-ins' budget rule: a missed expert is replaced by a resident one only when the pick's weight x logit gap is small (`STRATA_ROUTE_RESIDENT_BUDGET`) | stand-ins on the Coder (256 experts) and across a split, forwarded to the workers |
| sangharshadhyeta - [Strata-HotRod](https://github.com/sangharshadhyeta/Strata-HotRod) (ported, not merged) | every engine stdin line written whole under one lock (F-04: VRAM, GEN, STOP and SAVE/RESTORE wrote without it) | the server's `_write_line` |
| sangharshadhyeta - [Strata-HotRod](https://github.com/sangharshadhyeta/Strata-HotRod) (ported, not merged) | the K/V streaming resolve kernel's miss list is bounded: a miss past its `n_slots` entries stays out of VRAM and counts as an overflow instead of writing past the list (Strata has the same bound since 0.2.39, #10738) | reachable here: 12-row lookup windows on a lone PC with a small `--kv-resident` |
| armen181, [muller-camille](https://github.com/muller-camille/strata-ps5) - [strata-ps5](https://github.com/armen181/strata-ps5) (ported, not merged) | Strata on a PlayStation 5 (`gfx1013`): experts computed from the read buffers, a context and RAM copy that give memory to each other, RDNA 1 prompt and decode kernels | a PS5 can run a model alone or be a pool worker ([docs/PS5.md](docs/PS5.md)); nothing changes on other PCs |
| YusenZhang0601 - [#6545](https://github.com/Niko1221/Strata/pull/6545) (in Strata since 0.2.20) | `STRATA_PARK_ASYNC` sizes its VRAM stage by the bytes that are on the card when the K/V is streamed | with `--kv-resident` (both pool PCs) a long conversation's async park no longer asks ~9x the VRAM it uses, so it is no longer refused on a full card |
| YusenZhang0601 - [#6544](https://github.com/Niko1221/Strata/pull/6544) (in Strata since 0.2.20) | the engine's input lines are read without rescanning (was O(N^2)) and a prompt line is not copied | long prompts reach the engine sooner |
| YusenZhang0601 - [#6543](https://github.com/Niko1221/Strata/pull/6543) (in Strata since 0.2.20) | streamed-K/V attention kernels skip an unmapped page instead of reading out of bounds | |
| gcp - [#6550](https://github.com/Niko1221/Strata/pull/6550) (in Strata since 0.2.20) | `STRATA_L3_PF=1` (upstream: on by default on a card of 13 GiB or less with 8+ CPU workers and under half the experts cached): while the GPU works, each CPU worker reads its row slice of the next layer's likely CPU experts into its caches; output unchanged, +6% decode measured upstream | each pool PC predicts only its own layers; the coordinator forwards the switch to workers |
| nmqx - [#6581](https://github.com/Niko1221/Strata/pull/6581) (in Strata since 0.2.20) | `STRATA_SM86_DOWN_WS=6` (opt-in): sm_86 decode down kernels without stack spills for IQ4_NL / Q2_0 down experts, bit-exact, +3.6% measured upstream | the Coder's down experts are those two formats; for an RTX 30 card (the desktop coordinator) |
| cobra91 - [#7896](https://github.com/Niko1221/Strata/pull/7896) (in Strata since 0.2.29) | IQ2_XXS / IQ2_XS / IQ2_S down experts on CUDA (`STRATA_D_FMTS` 16/17/22) | the Qwen4 engine (q4_lite) loads ISTA-DASLab's GSQ-RCO packs, which put 2-bit downs on some layers |
| cobra91 - [#8365](https://github.com/Niko1221/Strata/pull/8365) (its down-list part; in Strata since 0.2.29, which also has the CUDA IQ1_S kernels) | IQ1_S / IQ1_M down experts on CUDA (`STRATA_D_FMTS` 19/29), on the IQ1_S kernels this fork already carries from #1374 | GSQ-RCO Q2_K_XL's IQ1_S downs |
| lucasezer - [#8473](https://github.com/Niko1221/Strata/pull/8473) (open PR) | int8 prompt kernels for i-quant downs (IQ2_XXS..IQ3_S, IQ4_XS) | faster prompt reads on the GSQ-RCO packs |
| Kai Leibrandt - [#9996](https://github.com/Niko1221/Strata/pull/9996) (open PR) | a reusable serial MTP draft K/V is repaired when a reply ends at end of turn or at its length; the shared session identity is versioned | Qwen4 with MTP: the next turn keeps its drafts |
| iancu - [#12802](https://github.com/Niko1221/Strata/pull/12802) (in Strata since 0.2.49) | the expert cache goes back to its starting set before a new conversation only when repeatable answers are asked for (`STRATA_SPEC_FIXED=1` or `STRATA_Q4_TIER_RESET=1`) | Qwen4: a new chat starts sooner: 0.34 s instead of 0.52 s to the first token on an RTX 3060 |
| yarik1390 - [#12988](https://github.com/Niko1221/Strata/pull/12988) | exact tensor-core kernels for Glimmer's IQ quants on RTX 30 cards, put beside Strata's own (0.2.49); ours: on a card that is nearly full the matrices are rearranged where they lie instead of through a copy, which Windows left in system memory | Muse-Glimmer IQ2_XS at 262K on an RTX 3060: 81-97 tok/s on code instead of 42-51, 34-37 on prose instead of 16-25 |
| VitalyR - [#12907](https://github.com/Niko1221/Strata/pull/12907) (open PR) | the server sends streamed tokens at once (`TCP_NODELAY`) | no waiting for small packets over a LAN |
| Celvin Rivas - [#9857](https://github.com/Niko1221/Strata/pull/9857) (in Strata since 0.2.37) | a tool call in the history is rendered as the model wrote it (argument order kept), so a hybrid model keeps its cached slot | agent sessions on Qwen4 reuse their prompt |
| persano - [#9875](https://github.com/Niko1221/Strata/pull/9875) (in Strata since 0.2.37) | SWAR sign negation for IQ3_XXS / IQ3_S (bit-exact; +1.6% upstream) | IQ3 experts (GSQ IQ3_S, UD-IQ3_XXS) |
| persano - [#9876](https://github.com/Niko1221/Strata/pull/9876) (in Strata since 0.2.37) | `STRATA_HC_BF16TC=1` (opt-in): a BF16 tensor-core hyper-connection read for 1-8 rows | not measured here |
| Alon-W - [#10239](https://github.com/Niko1221/Strata/pull/10239) (in Strata since 0.2.37) | Q3_K: branch-free 6-bit scale decode in the CUDA/HIP expert kernels (bit-exact; -38% Q3_K gate+up kernel time on RDNA2 upstream) | Q3_K experts (Qwen4 GSQ-RCO Q3_K_XXS / Q3_K) |
| Alon-W - [#10240](https://github.com/Niko1221/Strata/pull/10240) (in Strata since 0.2.37) | Q2_K / Q3_K down kernels load all four sub16 passes first for 16-item rows (bit-exact; -11 to -18% Q3_K down kernel time upstream) | Q2_K / Q3_K down experts at n_ff 512 (Qwen4) |
| yidinghan - [#10160](https://github.com/Niko1221/Strata/pull/10160) (open PR) | `STRATA_PARK_ASYNC` pinned staging steps down 4 -> 2 -> 1 -> 0.5 MiB instead of turning async parks off when a 4 MiB pinned buffer is refused | pool PCs run `STRATA_PARK_ASYNC=1`: parks stay async under tight page-locked memory |
| yidinghan - [#10153](https://github.com/Niko1221/Strata/pull/10153) (open PR) | the automatic conversation cache reserves room for an unlocked, memory-mapped PLE table (and warns when an explicit size crowds it) | Qwen4 on RAM-tight PCs (laptop, desktop2): parked conversations no longer push the n-gram table out to disk |
| ibbobud - [#10678](https://github.com/Niko1221/Strata/pull/10678) (open PR) | the row-scaled W8A8 verify kernel is defined on every CUDA arch, as its launcher expects | an sm_61-only engine (GTX 10 series) links again |

Strata 0.1.40.2 took in [#851](https://github.com/Niko1221/Strata/pull/851), [#789](https://github.com/Niko1221/Strata/pull/789),
[#813](https://github.com/Niko1221/Strata/pull/813), [#1063](https://github.com/Niko1221/Strata/pull/1063),
[#1201](https://github.com/Niko1221/Strata/pull/1201), [#1185](https://github.com/Niko1221/Strata/pull/1185) and
[#1101](https://github.com/Niko1221/Strata/pull/1101), which StrataPool carried before - thanks to Francesco Albano,
InB4DevOps, Fringe210, imanu, win10ogod, wOvAN, Chen Cheng and uncle daddy. Strata 0.1.41-0.1.43 took in [#1237](https://github.com/Niko1221/Strata/pull/1237), [#1332](https://github.com/Niko1221/Strata/pull/1332), [#1359](https://github.com/Niko1221/Strata/pull/1359), [#1372](https://github.com/Niko1221/Strata/pull/1372), [#1370](https://github.com/Niko1221/Strata/pull/1370), [#1251](https://github.com/Niko1221/Strata/pull/1251),
[#1190](https://github.com/Niko1221/Strata/pull/1190) and [#1283](https://github.com/Niko1221/Strata/pull/1283) (Zhong Uncle, Ethan, Alekperov Fuad, sergiywith, Thig, Evan), and its own CPU prefill share
replaced architectds' CPU assist. Strata 0.1.45 took in [#567](https://github.com/Niko1221/Strata/pull/567), [#1164](https://github.com/Niko1221/Strata/pull/1164), [#1166](https://github.com/Niko1221/Strata/pull/1166), [#1368](https://github.com/Niko1221/Strata/pull/1368), [#1367](https://github.com/Niko1221/Strata/pull/1367), [#1120](https://github.com/Niko1221/Strata/pull/1120), [#1912](https://github.com/Niko1221/Strata/pull/1912), [#1888](https://github.com/Niko1221/Strata/pull/1888), [#1949](https://github.com/Niko1221/Strata/pull/1949) and [#1305](https://github.com/Niko1221/Strata/pull/1305) (Guillaume Putier and benoit lange, BlueKingMuch, Francesco Albano, sergiywith, bsvinay, Xiaomi2008, KarlGrier, Alex Sadleir, Zack).

## Contributing

Pull requests, forks, issues and suggestions are all welcome.

---

## Support

If StrataPool has been useful to you, consider buying me a coffee:

**PayPal:** [![Donate](https://img.shields.io/badge/Donate-PayPal-green.svg)](https://www.paypal.com/donate/?business=2CGE77L7BZS3S&no_recurring=0)  
**BTC:** `1Q4QkBn2Rx4hxFBgHEwRJXYHJjtfusnYfy`  
**XMR:** `4AfeGxGR4JqDxwVGWPTZHtX5QnQ3dTzwzMWLBFvysa6FTpTbz8Juqs25XuysVfowQoSYGdMESqnvrEQ969nR9Q7mEgpA5Zm`
