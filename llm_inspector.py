import gc
import numpy as np
import plotly.graph_objects as go

# Caricamento condizionale: così l'app non dà errori su Codespaces (senza PyTorch)
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    BACKEND_AVAILABLE = True
except ImportError:
    BACKEND_AVAILABLE = False

AVAILABLE_MODELS = {
    "Qwen 2.5 (0.5B) — Capisce bene l'Italiano": "Qwen/Qwen2.5-0.5B",
    "GPT-2 (124M) — Classico ultra-veloce (Inglese)": "gpt2",
}

DEFAULT_PROMPT = "Il gatto salta sul tavolo perché ha visto un"

MODEL_CACHE = {"model_id": None, "tokenizer": None, "model": None, "device": "cpu"}
LAST_RUN = None


def get_backend_status():
    if not BACKEND_AVAILABLE:
        return (
            "⚠️ **PyTorch / Transformers non rilevati** (normale se stai eseguendo su Codespaces). "
            "Fai `git push` e apri l'app su **Google Colab** per usare questa scheda!"
        )
    device = "GPU NVIDIA (CUDA) 🚀" if torch.cuda.is_available() else "CPU (su Colab)"
    return f"✅ **Motore LLM pronto!** Dispositivo attivo: **{device}**"


def _load_model(model_id):
    if MODEL_CACHE["model_id"] == model_id and MODEL_CACHE["model"] is not None:
        return MODEL_CACHE["tokenizer"], MODEL_CACHE["model"], MODEL_CACHE["device"]

    if MODEL_CACHE["model"] is not None:
        MODEL_CACHE["model"] = None
        MODEL_CACHE["tokenizer"] = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, attn_implementation="eager")
    if device == "cuda":
        model = model.half()
    model = model.to(device).eval()

    MODEL_CACHE.update({
        "model_id": model_id,
        "tokenizer": tokenizer,
        "model": model,
        "device": device,
    })
    return tokenizer, model, device


def analyze_sentence(model_label, text, last_added_token=None):
    """Esegue un forward pass completo su un vero LLM ed estrae tutte le matrici."""
    global LAST_RUN

    if not BACKEND_AVAILABLE:
        return None, "⚠️ Esegui l'app su **Google Colab** per caricare un vero LLM."

    if not text or not text.strip():
        return None, "Inserisci una frase da analizzare."

    model_id = AVAILABLE_MODELS[model_label]
    tokenizer, model, device = _load_model(model_id)

    inputs = tokenizer(text, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"][0]

    # Limita a 40 token per mantenere leggibili le heatmap
    if len(input_ids) > 40:
        inputs = {k: v[:, :40] for k, v in inputs.items()}
        input_ids = inputs["input_ids"][0]

    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True, output_hidden_states=True)

    raw_tokens = [tokenizer.decode([tid]).replace("\n", "↵") for tid in input_ids.tolist()]
    token_labels = [f"[{i}] {tok if tok.strip() else '␣'}" for i, tok in enumerate(raw_tokens)]

    attentions = [attn[0].detach().float().cpu().numpy() for attn in outputs.attentions]
    hidden_slices = [hs[0, :, :16].detach().float().cpu().numpy() for hs in outputs.hidden_states]

    # Salva i migliori 40 candidati (Top-10 per il grafico, Top-40 per eventuale campionamento)
    last_logits = outputs.logits[0, -1, :].detach().float()
    probs = torch.softmax(last_logits, dim=-1)
    top_probs_40, top_ids_40 = torch.topk(probs, k=40)
    top_logits_40 = last_logits[top_ids_40]

    top_raw_40 = [tokenizer.decode([tid]) for tid in top_ids_40.tolist()]
    top_tokens_10 = [repr(tok) for tok in top_raw_40[:10]]

    num_layers = len(attentions)
    num_heads = attentions[0].shape[0]
    seq_len = len(token_labels)
    hidden_dim = outputs.hidden_states[0].shape[-1]
    vocab_size = outputs.logits.shape[-1]
    total_params = sum(p.numel() for p in model.parameters()) / 1e6

    LAST_RUN = {
        "model_id": model_id,
        "text": text,
        "device": device,
        "tokens": token_labels,
        "token_ids": input_ids.tolist(),
        "attentions": attentions,
        "hidden_slices": hidden_slices,
        "top_tokens": top_tokens_10,
        "top_probs": top_probs_40[:10].cpu().numpy(),
        "top_logits": top_logits_40[:10].cpu().numpy(),
        "cand_raw_tokens": top_raw_40,
        "cand_logits": top_logits_40.cpu().numpy(),
        "last_added_token": last_added_token,
        "meta": {
            "num_layers": num_layers,
            "num_heads": num_heads,
            "seq_len": seq_len,
            "hidden_dim": hidden_dim,
            "vocab_size": vocab_size,
            "total_params": total_params,
        },
    }
    return LAST_RUN, None


def step_generate_token(model_label, text, temperature=0.0):
    """
    Esegue 1 passo del ciclo autoregressivo:
    sceglie il token successivo, lo incolla in fondo alla frase e ricalcola tutte le matrici.
    """
    if not BACKEND_AVAILABLE:
        return text, None, "⚠️ Esegui l'app su **Google Colab** per generare testo con un vero LLM."

    model_id = AVAILABLE_MODELS[model_label]

    # Se non abbiamo ancora analizzato questa frase o questo modello, facciamolo prima
    if LAST_RUN is None or LAST_RUN["text"] != text or LAST_RUN["model_id"] != model_id:
        _, err = analyze_sentence(model_label, text)
        if err:
            return text, None, err

    cand_tokens = LAST_RUN["cand_raw_tokens"]
    cand_logits = LAST_RUN["cand_logits"].astype(np.float64)

    temp = float(temperature)
    if temp <= 0.01:
        # Modalità deterministica (Greedy): prende sempre esattamente la parola #1 del grafico
        chosen_idx = 0
    else:
        # Campionamento probabilistico tramite Softmax scalata dalla temperatura
        scaled = (cand_logits - np.max(cand_logits)) / temp
        probs = np.exp(scaled)
        probs /= np.sum(probs)
        rng = np.random.default_rng()
        chosen_idx = int(rng.choice(len(cand_tokens), p=probs))

    chosen_token = cand_tokens[chosen_idx]
    new_text = text + chosen_token

    run_data, err = analyze_sentence(model_label, new_text, last_added_token=chosen_token)
    return new_text, run_data, err


def render_inspector_views(layer_idx, head_idx, avg_heads):
    """Costruisce i grafici Plotly e la radiografia matematica usando i dati già calcolati."""
    if LAST_RUN is None:
        empty = go.Figure()
        empty.update_layout(title="Clicca 'Analizza frase' per avviare la radiografia", height=360)
        return empty, empty, empty, get_backend_status()

    m = LAST_RUN["meta"]
    layer_idx = int(np.clip(layer_idx, 0, m["num_layers"] - 1))
    head_idx = int(np.clip(head_idx, 0, m["num_heads"] - 1))
    tokens = LAST_RUN["tokens"]
    n_tok = m["seq_len"]

    # 1. Matrice di Attenzione reale
    if avg_heads:
        attn_matrix = LAST_RUN["attentions"][layer_idx].mean(axis=0)
        attn_title = f"Attenzione Media — Layer {layer_idx} (media di {m['num_heads']} Head)"
    else:
        attn_matrix = LAST_RUN["attentions"][layer_idx][head_idx]
        attn_title = f"Matrice di Attenzione Reale — Layer {layer_idx}, Head {head_idx}"

    show_text = n_tok <= 14
    fig_attn = go.Figure(
        data=go.Heatmap(
            z=attn_matrix,
            x=tokens,
            y=tokens,
            text=np.round(attn_matrix, 2) if show_text else None,
            texttemplate="%{text:.2f}" if show_text else None,
            colorscale="Blues",
            zmin=0.0,
            zmax=float(np.max(attn_matrix)) if np.max(attn_matrix) > 0 else 1.0,
            hovertemplate="Token che guarda: %{y}<br>Token guardato: %{x}<br>Peso Softmax: %{z:.3f}<extra></extra>",
        )
    )
    fig_attn.update_layout(
        title=dict(text=attn_title, x=0.5),
        yaxis=dict(autorange="reversed"),
        xaxis=dict(tickangle=-35),
        height=440,
        margin=dict(l=60, r=20, t=50, b=80),
    )

    # 2. Classifica Top-10 parole successive
    top_toks = LAST_RUN["top_tokens"][::-1]
    top_p = (LAST_RUN["top_probs"] * 100)[::-1]
    top_l = LAST_RUN["top_logits"][::-1]

    fig_pred = go.Figure(
        data=go.Bar(
            x=top_p,
            y=top_toks,
            orientation="h",
            text=[f"{p:.1f}% (logit: {l:.1f})" for p, l in zip(top_p, top_l)],
            textposition="auto",
            marker_color="#2563eb",
        )
    )
    fig_pred.update_layout(
        title=dict(text="Top-10 Token Successivi (LM Head + Softmax)", x=0.5),
        xaxis_title="Probabilità (%)",
        height=440,
        margin=dict(l=90, r=20, t=50, b=45),
    )

    # 3. Matrice Hidden State X^(l)
    hs_slice = LAST_RUN["hidden_slices"][layer_idx + 1]
    dim_labels = [f"d{i}" for i in range(hs_slice.shape[1])]
    fig_hs = go.Figure(
        data=go.Heatmap(
            z=hs_slice,
            x=dim_labels,
            y=tokens,
            colorscale="RdBu",
            zmid=0,
            hovertemplate="Token: %{y}<br>Dimensione: %{x}<br>Valore: %{z:.2f}<extra></extra>",
        )
    )
    fig_hs.update_layout(
        title=dict(
            text=f"Matrice Hidden State dopo Layer {layer_idx} (prime 16 dimensioni su {m['hidden_dim']})",
            x=0.5,
        ),
        yaxis=dict(autorange="reversed"),
        height=340,
        margin=dict(l=80, r=20, t=45, b=35),
    )

    # 4. Banner di crescita + Radiografia delle dimensioni matriciali
    added_banner = ""
    if LAST_RUN.get("last_added_token") is not None:
        added_banner = (
            f"> ✨ **Passo autoregressivo eseguito!** Aggiunto il token **`{repr(LAST_RUN['last_added_token'])}`** → "
            f"la matrice di attenzione è cresciuta a **`{n_tok} × {n_tok}`**!\n\n"
        )

    head_dim = m["hidden_dim"] // m["num_heads"]
    info_md = f"""{added_banner}
### Radiografia Matriciale — `{LAST_RUN['model_id']}` ({m['total_params']:.0f}M parametri su `{LAST_RUN['device'].upper()}`)

| Fase dell'LLM | Operazione Matriciale | Dimensioni reali in questa frase |
| :--- | :--- | :--- |
| **1. Input Embeddings** | Lookup nella matrice del vocabolario | `({n_tok} token × {m['hidden_dim']} dim)` |
| **2. Proiezioni Q, K, V** | $X \\cdot W_Q,\\; X \\cdot W_K,\\; X \\cdot W_V$ (divise in **{m['num_heads']} teste** da `{head_dim}`) | `({m['num_heads']} teste × {n_tok} × {head_dim})` |
| **3. Attenzione ($QK^T$)** | Ripetuta per **{m['num_layers']} Layer** consecutivi | `({m['num_heads']} teste × {n_tok} × {n_tok})` |
| **4. Predizione (LM Head)** | Ultimo vettore $\\times$ Matrice Vocabolario + Softmax | `(1 × {m['hidden_dim']}) @ ({m['hidden_dim']} × {m['vocab_size']:,})` |

**Token estratti ({n_tok}):** `{"  |  ".join(tokens)}`
"""
    return fig_attn, fig_pred, fig_hs, info_md