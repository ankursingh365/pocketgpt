# PocketGPT

**A GPT language model, built and trained from scratch on a laptop GPU.**

Tokenizer, Transformer, training loop, sampling, quantization and interpretability tools are all written
from scratch in PyTorch (no pretrained weights, no model libraries). Five models from 1.4M to 26M parameters
were trained on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) using a single
**RTX 4050 laptop GPU (6 GB VRAM)** with **8 GB RAM**, in about 3 hours of total training.

![PocketGPT app](docs/app_write.png)

## Highlights

- **A scaling law that predicts.** Loss follows `L(N) = 1.105 + 85.3·N^-0.355` (α close to the 0.34 reported by Chinchilla).
  Fitted on the four smaller models, it predicted the largest model's loss **within 0.46%**.
- **xl (26M params) reaches 0.477 bits per character**, 63% below a token-bigram baseline (1.284).
- **Ablations:** RoPE beats learned position embeddings; vocabulary sizes must be compared in bits per character
  (the tokenizer with the *lowest* loss per token was the *worst* one).
- **int8 quantization from scratch:** 2.1× smaller file for a +0.01% loss change; int2 breaks the model.
- **Interpretability:** found an attention head that links pronouns to names ("She" → "Lily", weight 0.92).
  Honest negative result: no induction heads.
- **Blind human evaluation of 50 stories:** fluent grammar (4.0-4.5 / 5) but coherence 2.9 vs 4.1 for real stories.
- **A local Streamlit app** with streaming generation, side-by-side model comparison and an attention explorer.
- **29 automated tests** (tokenizer round-trips, causality, KV-cache exactness, quantization, the app itself).

## Contents
[The app](#the-app) · [Results](#results) · [How it works](#how-it-works) · [Limitations](#limitations) ·
[Lessons learned](#lessons-learned) · [Reproduce](#reproduce) · [Repository structure](#repository-structure) · [References](#references)

## The app

```bash
streamlit run app.py        # opens http://localhost:8501, runs fully offline on the CPU
```

| Write a story | Compare model sizes |
|---|---|
| ![write](docs/app_write.png) | ![compare](docs/app_compare.png) |
| **Under the hood** (tokens, next-token guesses, attention) | **Results** |
| ![inside](docs/app_inside.png) | ![results](docs/app_results.png) |

## Results

All numbers come from this repository's scripts; validation is always on the same fixed windows of held-out text.
**Bits per character (bpc)** is the main metric because it is comparable across tokenizers.

### 1. From baselines to a Transformer

| Model | Validation bits/char |
|---|---|
| Character bigram | 3.297 |
| Token unigram (4,096-token vocabulary) | 2.142 |
| Token bigram | 1.284 |
| PocketGPT tiny (1.4M) | 0.645 |
| PocketGPT xl (26M) | **0.477** |

### 2. Scaling law

![scaling law](results/scaling_law.png)

| Model | Params | Non-embedding | d / layers / heads | Val loss | Bits/char | Train time |
|---|---|---|---|---|---|---|
| tiny | 1.38M | 0.85M | 128 / 4 / 4 | 1.7706 | 0.6454 | 15 min |
| small | 3.44M | 2.66M | 192 / 6 / 6 | 1.5487 | 0.5645 | 21 min |
| medium | 7.48M | 6.43M | 256 / 8 / 8 | 1.4322 | 0.5221 | 36 min |
| large | 15.7M | 14.2M | 384 / 8 / 8 | 1.3465 | 0.4909 | 47 min |
| xl | 26.2M | 24.4M | 448 / 10 / 8 | 1.3087 | 0.4771 | 74 min |

- Every model saw the same **155.6M tokens** (one pass, no repeated data), with batch 32,768 tokens and learning
  rate scaled as ~1e-3·√(192/d).
- **Fit:** `L(N) = 1.105 + 85.3·N^-0.355`, with N = non-embedding parameters. A pure power law gives α = 0.090.
- **Held-out test:** fitted on tiny to large only, the law predicts xl at **1.3027 vs the actual 1.3087 (−0.46%)**;
  the pure power law misses by −3.35%, so the floor term matters.
- E = 1.105 mixes the text's true entropy with a data-limited term: xl sees only ~6 tokens per parameter
  (Chinchilla's rule of thumb is ~20), which is why large → xl gains less than earlier steps.
- Right panel: the best model size for a given compute budget grows with the budget.

![training curves](results/scaling_curves.png)

### 3. Ablations (small model, one change at a time)

| Change vs baseline (RoPE, context 512, vocab 4,096) | Params | Loss/token | Bits/char | Change |
|---|---|---|---|---|
| Baseline | 3.44M | 1.5487 | 0.5645 | — |
| Learned position embeddings | 3.54M | 1.5773 | 0.5750 | +1.9% |
| Context 256 | 3.44M | 1.5954 | 0.5816 | +3.0%* |
| Vocabulary 2,048 | 3.05M | **1.4977** | 0.5898 | +4.5% |
| Vocabulary 8,192 | 4.23M | 1.5608 | 0.5524 | −2.1%** |

![ablations](results/ablations.png)

- **RoPE wins** despite having 98k fewer parameters, and trained more smoothly (gradient norm ~0.5 vs 0.7-1.1).
- \***Context:** on the *same* 256-token windows, the context-256 model is slightly *better* (1.595 vs 1.604).
  Loss falls steeply over the first ~40-50 tokens (3.86 at position 1 → 2.03 at position 16) and then plateaus near 1.5,
  so the 512 model's better average mostly reflects having fewer context-starved positions. Averages can also hide rare
  long-range tokens, such as a character's name, that matter for coherence.
- **Vocabulary:** the 2,048 tokenizer has the *lowest* loss per token but the *worst* bits per character. Comparing loss per
  token would have picked the worst tokenizer. \*\*The 8,192 result is confounded: +0.79M embedding parameters and, at a
  fixed token budget, ~3% more text seen.

### 4. Post-training quantization (xl, implemented from scratch)

![quantization](results/quantization.png)

| Storage | Loss change | Size |
|---|---|---|
| fp16 (reference) | — | 52.4 MB |
| int8 per-channel | +0.01% | 26.4 MB |
| int6 per-channel | +0.12% | 19.8 MB |
| int4 per-channel | +2.37% | 13.2 MB |
| int4, groups of 64 | +1.51% | 14.0 MB |
| int3, groups of 64 | +9.23% | 10.7 MB |
| int2, groups of 64 | +352% (broken) | 7.4 MB |

The real int8 file (26.5 MB vs 56.1 MB) reloads with an identical loss. Per-group scales recover about a third of
int4's damage by isolating outlier weights. At int2 the model's loss is worse than a unigram model and it writes
*"at at at their their their…"*.

### 5. Generation: KV cache and decoding

![KV cache benchmark](results/kv_cache_speedup.png)

| Small model, one story at a time | 64 tokens | 128 | 256 | 480 |
|---|---|---|---|---|
| CPU, KV cache | 627 tok/s | 630 | 632 | 625 |
| CPU, no cache | 366 | 264 | 170 | 109 |
| **CPU speed-up** | **1.71×** | **2.39×** | **3.73×** | **5.76×** |
| GPU, KV cache | 206 | 191 | 234 | 226 |
| GPU, no cache | 237 | 211 | 224 | 237 |

Median of 5 runs (min-max ranges in `results/kv_cache_benchmark.json`). With the cache, CPU speed stays flat
because each step processes one new token; without it, cost grows with the context. Pinning PyTorch to the
laptop's 6 performance cores raised CPU speed from ~370 to ~630 tokens/s and cut run-to-run noise from up to 5×
to about ±7%.

The KV cache gives **identical outputs** to full recomputation in every test. On the CPU it is much faster for long
stories; on the laptop GPU, single-story generation is limited by per-token overheads (kernel launches, Python/GPU
synchronisation), so the cache barely matters and **the CPU is faster than the GPU**. The app therefore generates on the CPU.

| Decoding (20 stories each) | Distinct word pairs | Repeated 4-grams | Avg length (tokens) |
|---|---|---|---|
| Real TinyStories | 0.602 | 1.8% | 244 |
| Greedy | 0.040 (same story 20×) | 4.0% | 152 |
| Temperature 1.0 | **0.586** | 0.9% | 180 |
| Temperature 1.5 | 0.908 | 0.0% | 263 (10% never end) |
| Top-p 0.9, temperature 0.8 | 0.462 | 1.5% | 156 |
| + repetition penalty 1.2 | 0.541 | 0.6% | 163 |

Temperature 1.0 reproduces human-level diversity, a sign of a well-calibrated model.

### 6. Inside the model

![attention examples](results/attention_examples.png)

- **Previous-token heads** exist (xl layer 6, head 7: a clean diagonal).
- **xl layer 3, head 1 links pronouns to their names:** "She" → "Lily" (0.92) and "he" → "Tom" in the same sentence.
  (Shown on one sentence; a systematic test is future work.)
- **No induction heads:** on a repeated random token sequence the best induction score is 0.022, and loss falls only
  ~0.3 nats on the second copy. Random token soup is far outside TinyStories, and these small models may never need
  to copy long arbitrary sequences. No attention-sink heads were found either.

### 7. Blind human evaluation

![human evaluation](results/human_eval.png)

50 stories (20 from xl, 20 from small, 10 real), each starting from the first sentence of an unseen validation story,
shuffled and rated blind on a 1-5 scale (one rater: the author).

| Source | Grammar | Coherence | Enjoyable |
|---|---|---|---|
| Real stories | 5.00 | 4.10 | 3.70 |
| xl (26M) | 4.05 | 2.85 | 2.95 |
| small (3.4M) | 4.45 | 2.90 | 3.05 |

- The remaining gap is **coherence, not grammar**.
- **xl was not distinguishable from small** at this sample size, even though hand-picked samples suggested it was clearly
  better. Blind evaluation corrected that impression.

### 8. A sample (xl, prompt in bold, temperature 0.8, top-p 0.9, seed 0)

> **Tom found a tiny dragon in his garden.** The dragon was very small and had big eyes. Tom wanted to protect the dragon,
> so he put it in a safe place near the flowers. One day, Tom's friend, Sam the bird, came to visit. Sam saw the dragon and
> said, "Wow! You protected the dragon!" Tom smiled and said, "Thank you, Sam. I will protect my dragon from any danger."
> They played together all day, safe and happy.

More: [samples by model size](results/samples_by_size.md) · [decoding examples](results/decoding_examples.md) ·
[quantization samples](results/quantization_samples.md)

## How it works

```mermaid
flowchart LR
    A[TinyStories text] --> B[Normalize<br/>quotes, dashes, invisible chars]
    B --> C[Byte-level BPE<br/>4,096 tokens, from scratch]
    C --> D[uint16 token file<br/>156M tokens, memory-mapped]
    D --> E[Random 512-token windows]
    E --> F[GPT: RoPE · RMSNorm ·<br/>SwiGLU · tied embeddings]
    F --> G[Cross-entropy loss<br/>AdamW, cosine LR, bf16]
    F --> H[Sampling: temperature, top-k,<br/>top-p, KV cache]
    H --> I[Streamlit app]
```

| Component | Details |
|---|---|
| Tokenizer | Byte-level BPE (GPT-2-style pre-split), 3,839 merges learned in 11.5 s with incremental pair counts; same compression as Hugging Face `tokenizers` (3.975 chars/token); lossless on all 27,630 validation stories |
| Model | Decoder-only Transformer: pre-norm RMSNorm, causal multi-head attention via `scaled_dot_product_attention`, RoPE, SwiGLU (d_ff = 8/3·d), tied input/output embeddings, no biases, GPT-2 initialisation |
| Training | AdamW (β = 0.9/0.95, weight decay 0.1 on matrices only), warmup + cosine decay, gradient clipping 1.0, bf16 autocast, gradient accumulation, atomic checkpoints, Ctrl+C-safe resume |
| Data | TinyStories V2: full validation set + first 600 MB of training text (767,745 stories), 98.3% of stories fit the 512-token context |
| Generation | Temperature, top-k, top-p, windowed repetition penalty, preallocated per-layer KV cache, streaming |

## Limitations

- **Narrow domain.** The models only know TinyStories' simple world. A prompt about an Indian empire and its Maharaj
  drifts back to "the King was out playing in the garden" and forgets the details given in the prompt.
- **Coherence is the weak spot** (2.9 / 5 in the blind evaluation): characters and objects are not always tracked.
- **Small-scale experiments:** one seed per run, five model sizes, a heuristic (untuned) learning-rate rule, a fixed one-epoch data budget.
- **Human evaluation:** 50 stories, one rater who also built the models.
- **Interpretability claims** rest on simple probes; the pronoun head is shown on a single sentence.
- **Timing results** on a laptop with a hybrid CPU are noisy; ranges are reported.
- Not filtered for safety and not intended for production use.

## Lessons learned

1. **Measure, don't assume.** My estimate of how many stories fit a 256-token context was off by almost 3×; the position-wise analysis then showed most useful context is the last ~50 tokens.
2. **Blind evaluation beats eyeballing.** Hand-picked samples made the biggest model look clearly better; a blind test did not confirm it.
3. **Tests catch silent breakage.** Methods lost during an edit were only caught because a training script called them; a regression test now covers them.
4. **Per-token loss can't compare tokenizers.** Bits per character can.
5. **The GPU isn't always faster.** One-story-at-a-time generation of a small model is latency-bound; the CPU wins.
6. **Know your hardware.** On a hybrid laptop CPU, limiting PyTorch to the 6 performance cores made generation 70% faster and the timings far more stable.

## Reproduce

Tested on Windows 11, Python 3.13, RTX 4050 Laptop GPU (6 GB), 8 GB RAM. Total disk use ≈ 6.5 GB.

```powershell
git clone https://github.com/<your-username>/pocketgpt.git
cd pocketgpt
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu126 --no-cache-dir
pip install -r requirements.txt --no-cache-dir
pip install -e .
pytest -q
```

**Just want to try the app?** Download `pocketgpt_checkpoints.zip` from the [Releases](../../releases) page, extract it
into the repo folder (it creates `checkpoints\scale_*\`), then run `streamlit run app.py`.

**Full pipeline** (times measured on the laptop above):

| Step | Command | Time |
|---|---|---|
| Download data (600 MB subset) | `python scripts/download_data.py` | ~2 min |
| Explore data | `python scripts/explore_data.py --split train` | ~1 min |
| Train tokenizer | `python scripts/train_tokenizer.py` | ~30 s |
| Tokenize | `python scripts/prepare_data.py` | ~2 min |
| Baselines | `python scripts/char_ngram_baseline.py` · `python scripts/token_ngram_baseline.py` | ~2 min |
| Train the five models | `python scripts/run_family.py` | ~3.2 h |
| Scaling law | `python scripts/scaling_law.py` · `python scripts/scaling_holdout.py` | seconds |
| Ablations | see `scripts/run_ablations.py` (needs the 2,048 / 8,192 tokenizers and data) | ~1.2 h |
| Quantization | `python scripts/quantization_study.py` | ~3 min |
| Interpretability | `python scripts/interpret_heads.py` | ~1 min |
| Human evaluation | `python scripts/human_eval_prepare.py`, rate, then `python scripts/human_eval_analyze.py` | ~45 min of rating |

## Repository structure

```
pocketgpt/              library code
  tokenizer.py            byte-level BPE (train, encode, decode, save, load)
  data.py · dataset.py    streaming story reader · memory-mapped batches
  model.py                GPT, RoPE, RMSNorm, SwiGLU, KV cache
  generate.py             sampling strategies + cached generation
  evaluation.py           fixed-window validation loss, loss by position
  quantize.py             int-N per-channel / per-group quantization
  interpret.py            explicit attention maps, head scoring
scripts/                every experiment in this README
tests/                  29 tests
results/                figures, JSON results, training logs, samples
app.py                  Streamlit app
```

## References

- Eldan & Li (2023). *TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*
- Vaswani et al. (2017). *Attention Is All You Need.*
- Radford et al. (2019). *Language Models are Unsupervised Multitask Learners* (GPT-2).
- Kaplan et al. (2020). *Scaling Laws for Neural Language Models.*
- Hoffmann et al. (2022). *Training Compute-Optimal Large Language Models* (Chinchilla).
- Su et al. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding.*
- Shazeer (2020). *GLU Variants Improve Transformer.*
- Zhang & Sennrich (2019). *Root Mean Square Layer Normalization.*
- Olsson et al. (2022). *In-context Learning and Induction Heads.*
- Andrej Karpathy's nanoGPT and "Let's build GPT" lectures, which inspired the from-scratch approach.