# Batch generation

How the app renders many lines at once, and how to tune it.

If you are generating scripts for several books at once in the **Script** tab's **Batch Mode**, note that a batch accepts `.txt`, `.md`, and `.epub` files and does not take `.docx` (upload `.docx` files one book at a time).

## Which path your render takes

| TTS mode (Setup) | what **Render Pending** / **Regenerate All** do |
|---|---|
| **Local Model (built in)** (`local`) | **batched** rendering: many lines per call to Qwen3-TTS, grouped by voice type |
| **External Server** (`external`) | one call per line, sent in parallel across the server or server pool |
| **Apple MLX (experimental, Apple Silicon)** (`mlx`) | local Apple Silicon MLX backend (`mlx_env`); supports custom, cloned, designed, and LoRA voices (ensembles need Local) |

Batched rendering is the fast path. On an RX 9070 XT, [our test](#tuning) ran at 2.2× real
time with 4 lines per batch and 3.9× with 16. Each native model call uses one seed. With
**Batch Seed** blank or `-1`, each call honors the effective saved/version-selected voice seed; a negative voice seed leaves that call unseeded. A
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

The local engine batches custom voices, clones and LoRA voices.
It generally starts with the largest groups. Voice Design runs one line
at a time because each line can have a different description.

## How each type is batched

- For custom voices, the app sorts lines by length and sends a list of texts
  in each call.
- For clones, the app groups lines by speaker and caches each speaker's
  voice prompt.
- For LoRA voices, the app groups lines by adapter. Each line keeps its
  instruction and character style.
- Voice Design runs after the batched groups.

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

Click **Auto-Configure** first. It uses your GPU memory and measurements
from [the VRAM benchmark](../../app/tts_vram_benchmark.py). With a mix of
40 to 500 character lines and no codec compilation, an RX 9070 XT reached
7.3, 9.6 and 11.8 GB of peak allocated memory at 4, 8 and 16 lines per batch.

Loading a single `bfloat16` model takes about 4.2 to 4.3 GB. On an NVIDIA L4,
PyTorch allocated 4.18 GB and reserved 4.31 GB. The increase in `nvidia-smi`
was 4,277 MiB. Four lines reached 5.08 GB allocated. Driver totals and
reserved memory can exceed `torch.cuda.max_memory_allocated()`.

Shorter lines can use much less memory. This separate 48-line CustomVoice
run used the production batch path on a 16 GB RX 9070 XT with ROCm,
without codec compilation, on September 28, 2026.

| Parallel Workers | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| Audio seconds per second of work | 1.20 | 1.56 | 2.24 | 2.78 | 3.93 |
| Peak allocated memory | 4.6 GB | 5.1 GB | 5.9 GB | 5.7 GB | 6.8 GB |

| setting | what it does |
|---|---|
| TTS Mode | `local` is needed for batched rendering |
| Parallel Workers | Local batch size. Auto-Configure selects 1 to 4 according to GPU memory. |
| Max Items/Batch | a cap on lines per batch |
| Compile Codec | No effect with the installed TTS library. Leave it off. See [codec compilation](#codec-compilation). |
| Sub-batching | Groups similar lengths to reduce padding. On by default. |

Upstream Alexandria measured larger worker counts (20–60) on a 24 GB RX 7900 XTX. Those
numbers were not re-measured in this fork; start from Auto-Configure and raise the value only
if memory allows.

### Upstream benchmarks (RX 7900 XTX, 24 GB, ROCm 6.3)

**Compile Codec** has [no effect in this version](#codec-compilation). The upstream
results with codec compilation don't apply here.

| configuration | speed |
|---|---|
| one line at a time | about 1× real time |
| batched, no codec compile | about 2× real time |
| batched with codec compile | 3–6× real time |
| LoRA, one line at a time | about 0.5× real time |
| LoRA, batched | **about 5.5× real time** |

Upstream rendered a 273-line audiobook (about 54 minutes of audio) in about 16 minutes
with batching and codec compilation.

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

**Compile Codec** currently has no effect. The installed TTS library decodes outside the
compiled code, so render speed stays the same (measured, [#1113](https://github.com/on22s/alexandria-audiobook2/issues/1113)).
Leave it off.

## AMD (ROCm) notes

The app applies [ROCm optimizations](../../app/device_utils.py) automatically.

- MIOpen fast-find mode helps prevent workspace allocation failures.
- Triton AMD flash attention runs in the Whisper encoder.
- A `triton_key` compatibility fix supports `torch.compile` on pytorch-triton-rocm.
- Integrated AMD graphics such as the 660M, 680M and 780M use fp32 for
  speech because bf16 fails on these chips.

On Linux with an AMD card, keep the HIP build of `llama-cpp-python`.
Installing the CPU wheel from PyPI over it removes GPU support.
For language models, check the [inference measurements](../operations/INFERENCE_STACK_NOTES.md)
before choosing a backend or reducing key and value cache precision.
On the RX 9070 XT, llama.cpp took 0.1959 seconds per call with ROCm and
0.2101 with Vulkan. The builds also differed. Reducing cache precision
can free memory for speech on a 16 GB card.
