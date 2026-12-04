"""PocketGPT: a local Streamlit app for the models trained in this project.

Run from the repo root:   streamlit run app.py
"""
import html
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
import torch

from pocketgpt.generate import generate_tokens, load_model
from pocketgpt.interpret import forward_with_attention
from pocketgpt.quantize import load_int8
from pocketgpt.tokenizer import BPETokenizer

torch.set_num_threads(6)        # the laptop's performance cores: steadier speed than all 16 threads

MODELS = ["tiny", "small", "medium", "large", "xl"]
EXAMPLES = ["Once upon a time", "Tom found a tiny dragon in his garden.",
            "Lily wanted to fly to the moon.", "The little cat was scared of the rain."]
INSPECT_DEFAULT = "Lily had a red ball. She gave it to Tom because he was sad."
CHIP_COLORS = ["#fde2e4", "#e2ece9", "#dfe7fd", "#fff1c1", "#e8dff5"]
RESULT_FIGURES = [
    ("scaling_law.png", "Scaling law: loss falls smoothly with model size (fit predicts xl within 0.5%)"),
    ("scaling_curves.png", "Training curves of the five model sizes"),
    ("ablations.png", "Ablations: one design change at a time, and loss by position"),
    ("quantization.png", "Post-training quantization: int8 is free, int2 breaks the model"),
    ("attention_examples.png", "Inside xl: a previous-token head, an object-tracking head, and 'She' -> 'Lily'"),
    ("human_eval.png", "Blind human evaluation of 50 stories"),
]

st.set_page_config(page_title="PocketGPT", page_icon="📖", layout="wide")


# ------------------------------------------------------------------ cached loading
@st.cache_resource
def get_tokenizer() -> BPETokenizer:
    return BPETokenizer.load("assets/tokenizer_4096.json")


@st.cache_resource
def get_model(name: str, int8: bool = False):
    """Load once, then reuse on every rerun (Streamlit reruns the script on each click)."""
    folder = Path("checkpoints") / f"scale_{name}"
    if int8:
        return load_int8(folder / "final_int8.pt", "cpu")
    return load_model(str(folder / "final_fp16.pt"), "cpu")


@st.cache_data
def model_stats() -> dict:
    path = Path("results/scaling_fit.json")
    if not path.exists():
        return {}
    return {r["model"]: r for r in json.loads(path.read_text())["runs"]}


@st.cache_data
def pronoun_head() -> tuple[int, int]:
    path = Path("results/interpretability.json")
    if path.exists():
        info = json.loads(path.read_text()).get("pronoun_head_xl")
        if info:
            return info["layer"], info["head"]
    return 0, 0


def stream_story(model, tok: BPETokenizer, prompt: str, s: dict, stats: dict):
    """Yield the story piece by piece (for st.write_stream) and record speed statistics."""
    prompt_ids = tok.encode(prompt)
    shown = tok.decode(prompt_ids)
    yield shown
    new_ids, stats["finished"] = [], False
    start = time.perf_counter()
    for token in generate_tokens(model, prompt_ids, s["max_new_tokens"], s["temperature"],
                                 s["top_k"] or None, s["top_p"], s["repetition_penalty"],
                                 eot_id=tok.eot_id, generator=torch.Generator().manual_seed(s["seed"])):
        if token == tok.eot_id:
            stats["finished"] = True
            break
        new_ids.append(token)
        text = tok.decode(prompt_ids + new_ids)
        yield text[len(shown):]                     # only the new part
        shown = text
    stats["tokens"] = len(new_ids)
    stats["seconds"] = time.perf_counter() - start


def show_token(tok: BPETokenizer, i: int) -> str:
    """A token made readable: spaces as ␣, newlines as ↵."""
    return tok.token_str(i).replace(" ", "␣").replace("\n", "↵")


# ------------------------------------------------------------------ sidebar
tok = get_tokenizer()
stats_by_model = model_stats()

with st.sidebar:
    st.title("📖 PocketGPT")
    st.caption("A GPT language model built and trained from scratch on a laptop GPU (RTX 4050, 6 GB).")
    model_name = st.selectbox("Model size", MODELS, index=MODELS.index("xl"))
    int8_path = Path("checkpoints") / f"scale_{model_name}" / "final_int8.pt"
    use_int8 = st.checkbox("Use int8 weights (2x smaller file)", value=False, disabled=not int8_path.exists(),
                           help="Available for models quantized in step 12 (xl).")
    info = stats_by_model.get(model_name)
    if info:
        c1, c2 = st.columns(2)
        c1.metric("Parameters", f"{info['params_total'] / 1e6:.1f}M")
        c2.metric("Bits / char", f"{info['val_bits_per_char']:.3f}")
        st.caption(f"Validation loss {info['val_loss']:.3f} · trained in {info['train_minutes']:.0f} min")

    st.divider()
    st.subheader("Sampling")
    settings = {
        "temperature": st.slider("Temperature", 0.0, 1.5, 0.8, 0.05,
                                 help="0 = always the most likely token. Higher = more creative, then chaotic."),
        "top_p": st.slider("Top-p", 0.1, 1.0, 0.9, 0.05,
                           help="Sample only from the smallest set of tokens that covers this much probability."),
        "top_k": st.number_input("Top-k (0 = off)", min_value=0, max_value=4096, value=0, step=10),
        "repetition_penalty": st.slider("Repetition penalty", 1.0, 1.5, 1.1, 0.05,
                                        help="Discourages recently used tokens. Too high also discourages names."),
        "max_new_tokens": st.slider("Max new tokens", 50, 500, 300, 25),
        "seed": st.number_input("Seed", min_value=0, max_value=1_000_000, value=0,
                                help="Same seed + same settings = the same story."),
    }

if not (Path("checkpoints") / f"scale_{model_name}" / "final_fp16.pt").exists():
    st.error(f"No checkpoint for '{model_name}'. Train it first: python scripts/run_family.py {model_name}")
    st.stop()

tab_write, tab_compare, tab_inside, tab_results = st.tabs(
    ["✍️ Write a story", "⚖️ Compare sizes", "🔍 Under the hood", "📊 Results"])

# ------------------------------------------------------------------ tab 1: write
with tab_write:
    example = st.selectbox("Start from an example (or type your own below)", EXAMPLES)
    prompt = st.text_area("Story opening", value=example, height=80)
    if st.button("Generate", type="primary", disabled=not prompt.strip()):
        stats: dict = {}
        story = st.write_stream(stream_story(get_model(model_name, use_int8), tok, prompt, settings, stats))
        st.session_state["last_story"] = (model_name, story, stats)
    elif "last_story" in st.session_state:
        st.markdown(st.session_state["last_story"][1])

    if "last_story" in st.session_state:
        name, _, stats = st.session_state["last_story"]
        speed = stats["tokens"] / max(stats["seconds"], 1e-6)
        ending = "ended by itself (<|endoftext|>)" if stats["finished"] else "reached the token limit"
        st.caption(f"{name} · {stats['tokens']} tokens in {stats['seconds']:.1f} s "
                   f"({speed:.0f} tokens/s on CPU) · {ending}")

# ------------------------------------------------------------------ tab 2: compare sizes
with tab_compare:
    st.write("Same opening, same seed, same settings. Only the model size changes.")
    prompt_c = st.text_area("Story opening", value=EXAMPLES[1], height=80, key="compare_prompt")
    available = [m for m in MODELS if (Path("checkpoints") / f"scale_{m}" / "final_fp16.pt").exists()]
    chosen = st.multiselect("Models", available, default=[m for m in ["tiny", "small", "xl"] if m in available])
    if st.button("Generate side by side", type="primary", disabled=not (prompt_c.strip() and chosen)):
        for col, name in zip(st.columns(len(chosen)), chosen):
            with col:
                st.subheader(name)
                m_info = stats_by_model.get(name)
                if m_info:
                    st.caption(f"{m_info['params_total'] / 1e6:.1f}M params · "
                               f"{m_info['val_bits_per_char']:.3f} bits/char")
                st.write_stream(stream_story(get_model(name), tok, prompt_c, settings, {}))

# ------------------------------------------------------------------ tab 3: under the hood
with tab_inside:
    model = get_model(model_name, use_int8)
    text = st.text_input("Text to inspect", INSPECT_DEFAULT)
    ids = tok.encode(text)[:48]                      # keep the heatmap readable
    if not ids:
        st.info("Type some text to inspect.")
    else:
        st.markdown(f"**1. Tokenization:** {len(text)} characters → {len(tok.encode(text))} tokens "
                    f"(vocabulary of {tok.vocab_size:,})")
        chips = "".join(
            f'<span style="background:{CHIP_COLORS[i % len(CHIP_COLORS)]};color:#111;padding:2px 4px;'
            f'margin:2px;border-radius:4px;font-family:monospace;white-space:pre;display:inline-block">'
            f"{html.escape(show_token(tok, t))}</span>" for i, t in enumerate(ids))
        st.markdown(chips, unsafe_allow_html=True)

        logits, maps = forward_with_attention(model, torch.tensor([ids]))
        probs = torch.softmax(logits[0, -1].float(), dim=-1)
        top = torch.topk(probs, 10)

        left, right = st.columns(2)
        with left:
            st.markdown("**2. What comes next?** The model's top-10 guesses")
            labels = [show_token(tok, int(i)) for i in top.indices][::-1]
            fig, ax = plt.subplots(figsize=(6, 4.5))
            ax.barh(labels, top.values.numpy()[::-1], color="#4C72B0")
            ax.set_xlabel("Probability")
            ax.grid(axis="x", alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)
        with right:
            st.markdown("**3. Attention:** which earlier tokens each token looks at")
            default_layer, default_head = pronoun_head() if model_name == "xl" else (0, 0)
            layer = st.slider("Layer", 0, model.cfg.n_layer - 1, min(default_layer, model.cfg.n_layer - 1))
            head = st.slider("Head", 0, model.cfg.n_head - 1, min(default_head, model.cfg.n_head - 1))
            labels = [show_token(tok, t) for t in ids]
            fig, ax = plt.subplots(figsize=(6, 5.5))
            ax.imshow(maps[layer][0, head].numpy(), cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(len(ids)), labels, rotation=90, fontsize=7)
            ax.set_yticks(range(len(ids)), labels, fontsize=7)
            ax.set_xlabel("attends to"); ax.set_ylabel("from")
            ax.set_title(f"{model_name}: layer {layer}, head {head}")
            st.pyplot(fig)
            plt.close(fig)

# ------------------------------------------------------------------ tab 4: results
with tab_results:
    if stats_by_model:
        st.markdown("**The model family** (all trained on the same 155.6M tokens)")
        st.dataframe([{"model": m, "params (M)": round(r["params_total"] / 1e6, 2),
                       "val loss": r["val_loss"], "bits/char": r["val_bits_per_char"],
                       "train minutes": round(r["train_minutes"])} for m, r in stats_by_model.items()],
                     hide_index=True)
    for file, caption in RESULT_FIGURES:
        path = Path("results") / file
        if path.exists():
            st.image(str(path), caption=caption)

st.caption("PocketGPT · tokenizer, model, training and evaluation written from scratch in PyTorch · runs fully offline")