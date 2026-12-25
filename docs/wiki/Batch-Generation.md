# Batch generation

How the app renders many lines at once, and how to tune it.

If you are generating scripts for several books at once in the **Script** tab's **Batch Mode**, note that a batch accepts `.txt`, `.md`, and `.epub` files and does not take `.docx` (upload `.docx` files one book at a time).

## Which path your render takes

| TTS mode (Setup) | what **Render Pending** / **Regenerate All** do |
|---|---|
| **Local Model (built in)** (`local`) | **batched** rendering: many lines per call to Qwen3-TTS, grouped by voice type |
| **External Server** (`external`) | one call per line, sent in parallel across the server or server pool |
| **Apple MLX (experimental, Apple Silicon)** (`mlx`) | local Apple Silicon MLX backend (`mlx_env`); supports custom, cloned, designed, and LoRA voices (ensembles need Local) |

Batched rendering is the fast path: about 3–6× real time on a mid-range card. It uses one
seed per native model call. With **Batch Seed** blank or `-1`, each call honors the effective
saved/version-selected voice seed; a negative voice seed leaves that call unseeded. A
nonnegative **Batch Seed** overrides all saved voice seeds and reseeds each existing
sub-batch, as before. The per-line path also uses saved voice seeds and works with every
voice type, but is slower.

Native custom/clone/LoRA calls cannot take a separate seed for each row. After sorting by
length and applying item/memory caps, batches split further whenever effective seeds
change. Homogeneous seeds keep native batching; interleaved different seeds can require
one call per line, reducing throughput. This is deliberate rather than silently ignoring
saved seeds. A shared nonnegative batch override keeps the original batch partitions but
changes which seed is used. Seeding a multi-row call does not promise the same waveform
as rendering each line individually, or audible voice identity across a book.

## The order voice types are rendered

1. **Custom voices** — batched natively (fastest).
2. **Clone voices** — batched per speaker.
3. **LoRA voices** — batched per adapter.
4. **Voice Design** — one line at a time, because each line may have a different description.

The types with the most lines usually go first, so most of the book finishes early.

## How each type is batched

- **Custom** — all Custom lines are collected, sorted by length, and split
  into sub-batches. Each sub-batch is one call with a list of texts.
- **Clone** — lines are grouped by **speaker**, since each speaker has its own reference audio.
  The voice prompt is built once per speaker and cached.
- **LoRA** — lines are grouped by **adapter**, since each adapter has its own weights. Each
  line's instruction and character style travel with it.
- **Voice Design** — rendered one by one after all batched types finish.

## Sub-batching

The speech model keeps generating until the longest text in a batch is done, so shorter texts
in the same batch waste GPU time on padding. Sub-batching groups texts of similar length to
cut that waste.

How it works:

1. Sort the lines by text length, shortest first.
2. Walk through them, collecting a group.
3. Start a new group when the longest text is more than *ratio* × the shortest **and** the
   group already has at least *min size* lines.
4. Refine each group at effective seed changes; each resulting group becomes its own call.

Disabling length-ratio splitting still honors memory/manual item caps and seed boundaries.

| setting (Setup) | default | meaning |
|---|---|---|
| Sub-batching | on | split batches by length |
| Min Sub-batch Size | 4 | minimum before a length-ratio split; caps and seeds can split smaller groups |
| Length Ratio | 5 | the largest allowed longest-to-shortest ratio |

**Example:** with ratio 5, texts of 10, 15, 20, 50, 55 and 200 characters split into [10, 15,
20], [50, 55] and [200], because 200 is more than 5 × 10.

## Tuning

**Click Auto-Configure first.** It reads your GPU memory and sets the batch settings from
`app/tts_vram_benchmark.py` on an RX 9070 XT (16 GB, ROCm, mixed-length 40–500 character chunks,
codec not compiled, measured with `torch.cuda.max_memory_allocated()`). Loaded in `bfloat16`,
the model takes about 4.2–4.3 GB (measured on an NVIDIA L4: 4.18 GB PyTorch allocated, 4.31 GB
PyTorch reserved, and a 4,277 MiB increase in `nvidia-smi`), and 4-, 8-, and 16-line batches peak at about **7.3, 9.6, and
11.8 GB** allocated. Shorter samples peak lower (the 48-line CustomVoice throughput run in
`README.md` measured 5.9, 5.7, and 6.8 GB allocated at 4, 8, and 16 workers, and 4 lines on an
NVIDIA L4 reached 5.08 GB), while PyTorch reserved memory and driver totals (`nvidia-smi` or
`rocm-smi`) are higher.

| setting | what it does |
|---|---|
| TTS Mode | `local` is needed for batched rendering |
| Parallel Workers | the batch size for local rendering; Auto-Configure sets 1–4 depending on GPU memory. More is faster while it fits: on the RX 9070 XT 1 / 4 / 16 workers rendered at 1.2 / 2.2 / 3.9× real time (2026-09-28) |
| Max Items/Batch | a cap on lines per batch |
| Compile Codec | 3–4× faster decoding after a one-time 30–60 s warm-up |
| Sub-batching | on — reduces padding waste |

Upstream Alexandria measured larger worker counts (20–60) on a 24 GB RX 7900 XTX. Those
numbers were not re-measured in this fork; start from Auto-Configure and raise the value only
if memory allows.

### Upstream benchmarks (RX 7900 XTX, 24 GB, ROCm 6.3)

| configuration | speed |
|---|---|
| one line at a time | about 1× real time |
| batched, no codec compile | about 2× real time |
| batched with codec compile | **3–6× real time** |
| LoRA, one line at a time | about 0.5× real time |
| LoRA, batched | **about 5.5× real time** |

A 273-line audiobook (about 54 minutes of audio) rendered in about 16 minutes with batching and
codec compilation.

## GPU memory

- Between sub-batches the app runs `gc.collect()` and `torch.cuda.empty_cache()` to prevent
  memory fragmentation.
- Before a batch starts, a memory-headroom check refuses a batch that would not fit.
- Voice types are rendered separately, so peak memory is that of the largest single group,
  not the sum.
- If you run out of memory, lower **Parallel Workers** and **Max Items/Batch**.
- A language model on the same card takes memory from the TTS. If yours is hosted elsewhere,
  open **Provider request options** and set **Runs on this machine's GPU?** to **No** in Setup.

## Codec compilation

With **Compile Codec** on, `torch.compile` optimises the codec decoder the first time it is
used. That adds 30–60 seconds once, then decoding is 3–4× faster for the rest of the session.
It does not recompile for each batch — only after the app restarts.

## AMD (ROCm) notes

The app applies ROCm-specific fixes automatically; you do not need to configure anything:

- **MIOpen fast-find mode** — prevents workspace allocation failures.
- **Triton AMD flash attention** — enables flash attention for the Whisper encoder.
- **A `triton_key` compatibility shim** — fixes `torch.compile` on pytorch-triton-rocm.
- **APUs** (660M/680M/780M class) run the TTS in fp32, because bf16 is broken there.
