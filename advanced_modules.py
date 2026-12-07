import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# =========================================================
# MODULO 3: MLP (FEED-FORWARD) & NON-LINEARITÀ
# =========================================================
def default_mlp_input():
    """Matrice input 4x4 (4 token x 4 dimensioni) in uscita dall'attenzione."""
    return np.array([
        [1.0, -0.5,  0.2,  0.8],
        [-0.4, 1.2, -0.8,  0.3],
        [0.6,  0.4,  1.1, -0.9],
        [-0.7, -0.3, 0.5,  1.0],
    ])


def apply_activation(z, act_name):
    if act_name == "ReLU (Classica)":
        return np.maximum(0.0, z)
    elif act_name == "GELU (GPT / BERT)":
        return 0.5 * z * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (z + 0.044715 * np.power(z, 3))))
    elif act_name == "SiLU / Swish (Qwen / Llama)":
        return z / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
    else:
        # Nessuna non-linearità: f(z) = z
        return z.copy()


def run_mlp_experiment(X_in, act_name, expansion_factor, use_residual, seed):
    # Pulizia sicura della matrice input
    arr = np.asarray(X_in, dtype=object)
    X = np.zeros(arr.shape, dtype=float)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            try:
                X[i, j] = float(arr[i, j])
            except (TypeError, ValueError):
                X[i, j] = 0.0

    seq_len, d_model = X.shape
    d_hidden = int(d_model * expansion_factor)

    rng = np.random.default_rng(int(seed))
    # Inizializzazione realistica (scaling tipo Xavier/He)
    W1 = rng.normal(0.0, np.sqrt(1.0 / d_model), size=(d_model, d_hidden))
    b1 = rng.normal(0.0, 0.2, size=(1, d_hidden))
    W2 = rng.normal(0.0, np.sqrt(1.0 / d_hidden), size=(d_hidden, d_model))

    # 1. Espansione lineare: (N x d) @ (d x 4d) -> (N x 4d)
    H_pre = X @ W1 + b1

    # 2. Funzione di attivazione non-lineare
    H_act = apply_activation(H_pre, act_name)

    # 3. Compressione: (N x 4d) @ (4d x d) -> (N x d)
    mlp_delta = H_act @ W2

    # 4. Connessione residua (come nei veri Transformer)
    Y_out = (X + mlp_delta) if use_residual else mlp_delta

    # Verifica matematica del collasso lineare: (X @ W1 + b1) @ W2 == X @ (W1 @ W2) + b1 @ W2
    W_collapsed = W1 @ W2
    Y_linear_only = X @ W_collapsed + (b1 @ W2)
    nonlinear_diff = float(np.mean(np.abs(mlp_delta - Y_linear_only)))

    # Quanti neuroni sono "quasi spenti" (|h| < 0.05)
    sparsity = float(np.mean(np.abs(H_act) < 0.05) * 100.0)

    # --- GRAFICO 1: Curva di attivazione + i veri neuroni della matrice H_pre ---
    z_grid = np.linspace(-3.5, 3.5, 200)
    y_grid = apply_activation(z_grid, act_name)

    fig_curve = go.Figure()
    fig_curve.add_trace(
        go.Scatter(x=z_grid, y=y_grid, mode="lines", name=act_name, line=dict(color="#2563eb", width=3))
    )
    fig_curve.add_trace(
        go.Scatter(
            x=H_pre.flatten(),
            y=H_act.flatten(),
            mode="markers",
            name="Neuroni reali (H)",
            marker=dict(color="#dc2626", size=8, opacity=0.8),
            hovertemplate="Prima (z): %{x:.2f}<br>Dopo f(z): %{y:.2f}<extra></extra>",
        )
    )
    fig_curve.update_layout(
        title=dict(text=f"Attivazione: {act_name} (i pallini rossi sono i tuoi {H_pre.size} neuroni)", x=0.5),
        xaxis_title="Valore pre-attivazione (X · W1 + b1)",
        yaxis_title="Valore post-attivazione f(z)",
        height=350,
        margin=dict(l=45, r=20, t=50, b=45),
    )

    # --- GRAFICO 2: Strato nascosto espanso H_act (4 x d_hidden) ---
    tok_labels = [f"tok_{i+1}" for i in range(seq_len)]
    h_labels = [f"n{i+1}" for i in range(d_hidden)]
    v_h = max(float(np.max(np.abs(H_act))), 0.1)

    fig_hidden = go.Figure(
        data=go.Heatmap(
            z=H_act,
            x=h_labels,
            y=tok_labels,
            text=np.round(H_act, 2) if d_hidden <= 16 else None,
            texttemplate="%{text:.2f}" if d_hidden <= 16 else None,
            colorscale="RdBu",
            zmid=0,
            zmin=-v_h,
            zmax=v_h,
            hovertemplate="Token: %{y}<br>Neurone: %{x}<br>Attivazione: %{z:.2f}<extra></extra>",
        )
    )
    fig_hidden.update_layout(
        title=dict(text=f"Strato Nascosto Espanso ({seq_len} × {d_hidden} neuroni) — Sparsità: {sparsity:.1f}%", x=0.5),
        yaxis=dict(autorange="reversed"),
        height=320,
        margin=dict(l=55, r=20, t=45, b=35),
    )

    # --- GRAFICO 3: Confronto Input X vs Output Finale Y ---
    dim_labels = [f"d{i+1}" for i in range(d_model)]
    v_io = max(float(np.max(np.abs(X))), float(np.max(np.abs(Y_out))), 0.1)

    fig_out = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(f"Input X ({seq_len}×{d_model})", f"Output Finale ({seq_len}×{d_model})"),
    )
    fig_out.add_trace(
        go.Heatmap(
            z=X, x=dim_labels, y=tok_labels, text=np.round(X, 2), texttemplate="%{text:.2f}",
            colorscale="RdBu", zmid=0, zmin=-v_io, zmax=v_io, showscale=False,
        ),
        row=1, col=1,
    )
    fig_out.add_trace(
        go.Heatmap(
            z=Y_out, x=dim_labels, y=tok_labels, text=np.round(Y_out, 2), texttemplate="%{text:.2f}",
            colorscale="RdBu", zmid=0, zmin=-v_io, zmax=v_io, showscale=True,
        ),
        row=1, col=2,
    )
    fig_out.update_yaxes(autorange="reversed")
    fig_out.update_layout(height=350, margin=dict(l=50, r=20, t=45, b=35))

    # --- SPIEGAZIONE MATEMATICA ---
    if act_name == "Nessuna — Solo Lineare":
        verdict = (
            "🚨 **Collasso Lineare dimostrato!** Senza non-linearità, la differenza tra espandere a "
            f"`{d_hidden}` neuroni e moltiplicare per un'unica matrice `4×4` equivalente `W_eq = W1 · W2` "
            f"è esattamente **`{nonlinear_diff:.6f}`**! Espandere lo strato nascosto è stato matematicamente inutile."
        )
    else:
        verdict = (
            f"✅ **Spazio 'piegato' con successo!** Grazie a **{act_name}**, l'output diverge dal semplice "
            f"prodotto lineare collassato di **`{nonlinear_diff:.3f}`** (errore medio) e circa il **{sparsity:.1f}%** "
            f"dei `{d_hidden}` neuroni si è spento in modo selettivo: è così che l'MLP memorizza concetti specifici!"
        )

    res_formula = "X + \\text{act}(X W_1 + b_1) W_2" if use_residual else "\\text{act}(X W_1 + b_1) W_2"
    info_md = f"""
### Passaggi Matriciali del Blocco MLP
$$Y = {res_formula}$$

* **Dimensioni:** `({seq_len}×{d_model})` $\\xrightarrow{{W_1}}$ **`({seq_len}×{d_hidden})`** (espansione {expansion_factor}x) $\\xrightarrow{{\\text{{{act_name}}}}}$ $\\xrightarrow{{W_2}}$ `({seq_len}×{d_model})`
* {verdict}
"""
    return fig_curve, fig_hidden, fig_out, info_md


# =========================================================
# MODULO 4: LoRA (LOW-RANK ADAPTATION) & RANGO MATRICI
# =========================================================
LORA_PATTERNS = [
    "Aggiornamento LLM realistico (basso rango intrinseco + leggero rumore)",
    "Struttura a blocchi / pattern semantici (rango ~3-4)",
    "Rumore casuale puro (rango pieno — caso difficile per LoRA!)",
]


def _generate_target_matrix(pattern_name, size=16, seed=42):
    rng = np.random.default_rng(int(seed))

    if pattern_name == LORA_PATTERNS[0]:
        # Simula un vero deltaW di fine-tuning: forte componente a rango 3 + piccolo rumore
        true_A = rng.normal(0, 1.0, size=(size, 3))
        true_B = rng.normal(0, 1.0, size=(3, size))
        noise = rng.normal(0, 0.12, size=(size, size))
        return true_A @ true_B + noise
    elif pattern_name == LORA_PATTERNS[1]:
        # Pattern strutturato a blocchi + gradiente diagonale
        x = np.linspace(-1, 1, size)
        X_g, Y_g = np.meshgrid(x, x)
        W = np.sin(2.5 * X_g) * np.cos(2.0 * Y_g) + 0.8 * (X_g * Y_g)
        W[:size // 2, :size // 2] += 1.2
        W[size // 2:, size // 2:] -= 1.0
        return W
    else:
        # Rumore bianco i.i.d.: tutti i 16 ranghi portano la stessa informazione
        return rng.normal(0, 1.0, size=(size, size))


def run_lora_experiment(pattern_name, rank, seed):
    size = 16
    r = int(np.clip(rank, 1, size))

    W_target = _generate_target_matrix(pattern_name, size=size, seed=seed)

    # Decomposizione SVD per trovare le migliori matrici sottili A (16 x r) e B (r x 16)
    U, S, Vt = np.linalg.svd(W_target, full_matrices=False)
    sqrt_S = np.sqrt(S[:r])
    A = U[:, :r] * sqrt_S[None, :]        # (16 x r)
    B = sqrt_S[:, None] * Vt[:r, :]       # (r x 16)

    W_approx = A @ B                      # (16 x 16)
    W_error = np.abs(W_target - W_approx)

    # Metriche numeriche
    total_energy = float(np.sum(S ** 2))
    captured_energy = float(np.sum(S[:r] ** 2) / total_energy * 100.0) if total_energy > 0 else 100.0
    rmse = float(np.sqrt(np.mean((W_target - W_approx) ** 2)))

    params_orig = size * size
    params_lora = (size * r) + (r * size)
    saving_16 = (1.0 - params_lora / params_orig) * 100.0

    # Proiezione su una vera matrice LLM 4096 x 4096 con lo stesso rango r
    real_d = 4096
    real_orig = real_d * real_d
    real_lora = 2 * real_d * r
    real_saving = (1.0 - real_lora / real_orig) * 100.0

    vabs = max(float(np.max(np.abs(W_target))), 0.1)

    # --- GRAFICO 1, 2, 3: Originale, Ricostruita A·B, Errore ---
    fig_orig = go.Figure(
        data=go.Heatmap(z=W_target, colorscale="RdBu", zmid=0, zmin=-vabs, zmax=vabs)
    )
    fig_orig.update_layout(
        title=dict(text=f"Matrice Target ΔW ({size}×{size} = {params_orig} parametri)", x=0.5),
        yaxis=dict(autorange="reversed"),
        height=330,
        margin=dict(l=35, r=15, t=45, b=30),
    )

    fig_rec = go.Figure(
        data=go.Heatmap(z=W_approx, colorscale="RdBu", zmid=0, zmin=-vabs, zmax=vabs)
    )
    fig_rec.update_layout(
        title=dict(text=f"Approssimazione LoRA A·B (rango r={r})", x=0.5),
        yaxis=dict(autorange="reversed"),
        height=330,
        margin=dict(l=35, r=15, t=45, b=30),
    )

    fig_err = go.Figure(
        data=go.Heatmap(z=W_error, colorscale="Reds", zmin=0, zmax=vabs)
    )
    fig_err.update_layout(
        title=dict(text=f"Errore |ΔW - A·B| (RMSE: {rmse:.3f})", x=0.5),
        yaxis=dict(autorange="reversed"),
        height=330,
        margin=dict(l=35, r=15, t=45, b=30),
    )

    # --- GRAFICO 4: Spettro dei Valori Singolari ---
    colors = ["#2563eb" if i < r else "#cbd5e1" for i in range(size)]
    fig_sv = go.Figure(
        data=go.Bar(
            x=[f"r={i+1}" for i in range(size)],
            y=S,
            marker_color=colors,
            hovertemplate="Componente %{x}<br>Valore Singolare σ: %{y:.2f}<extra></extra>",
        )
    )
    fig_sv.update_layout(
        title=dict(text=f"Valori Singolari (blu = inclusi in r={r}, grigio = scartati)", x=0.5),
        yaxis_title="Importanza (σ)",
        height=330,
        margin=dict(l=45, r=20, t=45, b=35),
    )

    # --- GRAFICO 5: Le due matrici sottili A (16 x r) e B (r x 16) ---
    fig_ab = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(f"Matrice sottile A ({size} × {r})", f"Matrice sottile B ({r} × {size})"),
    )
    fig_ab.add_trace(
        go.Heatmap(z=A, colorscale="RdBu", zmid=0, showscale=False),
        row=1, col=1,
    )
    fig_ab.add_trace(
        go.Heatmap(z=B, colorscale="RdBu", zmid=0, showscale=False),
        row=1, col=2,
    )
    fig_ab.update_yaxes(autorange="reversed")
    fig_ab.update_layout(height=330, margin=dict(l=35, r=20, t=45, b=35))

    # --- RIEPILOGO NUMERICO ---
    saving_label = f"**risparmio del {saving_16:.1f}%**" if saving_16 >= 0 else f"**+{abs(saving_16):.1f}%** (qui r è troppo grande per una 16×16!)"
    info_md = f"""
### Bilancio LoRA con Rango `r = {r}`
$$\\Delta W \\approx A \\cdot B \\quad \\text{{con }} A \\in \\mathbb{{R}}^{{16 \\times {r}}},\\; B \\in \\mathbb{{R}}^{{{r} \\times 16}}$$

| Scala | Parametri Matrice Piena $\\Delta W$ | Parametri LoRA ($A + B$) | Risparmio Memoria | Informazione catturata |
| :--- | :---: | :---: | :---: | :---: |
| **Questo laboratorio (`16 × 16`)** | `{params_orig}` | `{params_lora}` (`{size}×{r} + {r}×{size}`) | {saving_label} | **`{captured_energy:.1f}%`** |
| **Vero LLM (`4096 × 4096`) con stesso `r={r}`** | `{real_orig:,}` | **`{real_lora:,}`** | **-{real_saving:.2f}%** 🚀 | *(dipende dal task)* |
"""
    return fig_orig, fig_rec, fig_err, fig_sv, fig_ab, info_md