import argparse
import numpy as np
import plotly.graph_objects as go
import gradio as gr

from math_engine import default_matrices, random_weights, compute_self_attention


def to_float_matrix(data):
    """Converte in sicurezza i dati delle tabelle Gradio in array NumPy float."""
    arr = np.asarray(data, dtype=object)
    cleaned = np.zeros(arr.shape, dtype=float)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            try:
                cleaned[i, j] = float(arr[i, j])
            except (TypeError, ValueError):
                cleaned[i, j] = 0.0
    return cleaned


def parse_tokens(tokens_str, expected_len):
    tokens = [t.strip() for t in tokens_str.split(",") if t.strip()]
    while len(tokens) < expected_len:
        tokens.append(f"tok_{len(tokens)+1}")
    return tokens[:expected_len]


def make_heatmap(matrix, title, x_labels, y_labels, colorscale="RdBu", zmin=None, zmax=None):
    """Disegna una heatmap Plotly interattiva con i valori stampati in ogni cella."""
    # Sostituisce -inf con NaN per non alterare la scala colori nei grafici mascherati
    plot_data = np.where(np.isfinite(matrix), matrix, np.nan)
    text_labels = [
        ["-∞" if not np.isfinite(val) else f"{val:.2f}" for val in row]
        for row in matrix
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=plot_data,
            x=x_labels,
            y=y_labels,
            text=text_labels,
            texttemplate="%{text}",
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            hovertemplate="Riga: %{y}<br>Colonna: %{x}<br>Valore: %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, x=0.5),
        yaxis=dict(autorange="reversed"),
        margin=dict(l=40, r=20, t=45, b=35),
        height=320,
    )
    return fig


def run_experiment(tokens_str, X_in, WQ_in, WK_in, WV_in, use_scaling, use_causal_mask, temperature):
    X = to_float_matrix(X_in)
    W_Q = to_float_matrix(WQ_in)
    W_K = to_float_matrix(WK_in)
    W_V = to_float_matrix(WV_in)

    tokens = parse_tokens(tokens_str, X.shape[0])
    dim_labels = [f"d{i+1}" for i in range(X.shape[1])]

    res = compute_self_attention(
        X, W_Q, W_K, W_V,
        use_scaling=use_scaling,
        use_causal_mask=use_causal_mask,
        temperature=temperature,
    )

    fig_q = make_heatmap(res["Q"], "Q = X · W_Q (Query)", dim_labels, tokens, colorscale="Teal")
    fig_k = make_heatmap(res["K"], "K = X · W_K (Key)", dim_labels, tokens, colorscale="Purp")
    fig_v = make_heatmap(res["V"], "V = X · W_V (Value)", dim_labels, tokens, colorscale="Greens")

    fig_scores = make_heatmap(
        res["masked_scores"],
        f"Punteggi (Q · Kᵀ) / {res['scale_factor'] * temperature:.2f}",
        tokens,
        tokens,
        colorscale="RdBu",
    )
    fig_attn = make_heatmap(
        res["attention_weights"],
        "Pesi di Attenzione (dopo Softmax)",
        tokens,
        tokens,
        colorscale="Blues",
        zmin=0.0,
        zmax=1.0,
    )
    fig_out = make_heatmap(
        res["output"],
        "Output Finale = Attenzione · V",
        dim_labels,
        tokens,
        colorscale="Viridis",
    )

    # Spiegazione leggibile dell'ultima riga (l'ultimo token della frase)
    last_tok = tokens[-1]
    weights_last = res["attention_weights"][-1]
    breakdown = " + ".join([f"**{w*100:.1f}%** `{t}`" for t, w in zip(tokens, weights_last)])
    summary = (
        f"### Cosa sta succedendo all'ultimo token (`{last_tok}`)?\n"
        f"Il suo nuovo vettore di output è una combinazione lineare dei vettori **V**:\n\n"
        f"> `{last_tok}` = {breakdown}\n\n"
        f"*Prova a cambiare i numeri nelle matrici qui sotto o a muovere lo slider della Temperatura per vedere come cambia il calcolo!*"
    )

    return fig_q, fig_k, fig_v, fig_scores, fig_attn, fig_out, summary


def reset_all():
    X, W_Q, W_K, W_V = default_matrices()
    return "Il, gatto, dorme, bene", X, W_Q, W_K, W_V, True, True, 1.0


def randomize_w():
    W_Q, W_K, W_V = random_weights(4)
    return W_Q, W_K, W_V


X0, WQ0, WK0, WV0 = default_matrices()
dim_headers = ["d1", "d2", "d3", "d4"]

with gr.Blocks(title="LLM Matrix Lab") as demo:
    gr.Markdown(
        """
        # LLM Matrix Lab — Modulo 1: Self-Attention al Microscopio
        Esplora passo dopo passo come la formula fondamentale dei Transformer trasforma le matrici:
        $$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{Q \\cdot K^T}{\\sqrt{d_k}} + M\\right) \\cdot V$$
        """
    )

    with gr.Row():
        tokens_input = gr.Textbox(
            label="Token della frase (4 parole separate da virgola)",
            value="Il, gatto, dorme, bene",
            scale=2,
        )
        scaling_chk = gr.Checkbox(label="Scaling (1 / √d_k)", value=True)
        mask_chk = gr.Checkbox(label="Maschera Causale (GPT)", value=True)
        temp_slider = gr.Slider(
            label="Temperatura (effetto su Softmax)",
            minimum=0.1,
            maximum=3.0,
            step=0.1,
            value=1.0,
        )

    with gr.Row():
        btn_run = gr.Button("Ricalcola Matrici", variant="primary")
        btn_rand = gr.Button("Pesi W Casuali")
        btn_reset = gr.Button("Ripristina Esempio")

    summary_md = gr.Markdown()

    with gr.Row():
        plot_scores = gr.Plot(label="Q · K^T")
        plot_attn = gr.Plot(label="Softmax (Attenzione)")
        plot_out = gr.Plot(label="Output Finale")

    with gr.Accordion("Visualizza le matrici intermedie Q, K, V", open=False):
        with gr.Row():
            plot_q = gr.Plot()
            plot_k = gr.Plot()
            plot_v = gr.Plot()

    with gr.Accordion("Modifica a mano le matrici di ingresso (X, W_Q, W_K, W_V)", open=True):
        with gr.Row():
            df_x = gr.Dataframe(value=X0, headers=dim_headers, datatype="number", type="numpy", interactive=True, label="X (Embeddings 4x4)")
            df_wq = gr.Dataframe(value=WQ0, headers=dim_headers, datatype="number", type="numpy", interactive=True, label="W_Q (Pesi Query 4x4)")
        with gr.Row():
            df_wk = gr.Dataframe(value=WK0, headers=dim_headers, datatype="number", type="numpy", interactive=True, label="W_K (Pesi Key 4x4)")
            df_wv = gr.Dataframe(value=WV0, headers=dim_headers, datatype="number", type="numpy", interactive=True, label="W_V (Pesi Value 4x4)")

    inputs = [tokens_input, df_x, df_wq, df_wk, df_wv, scaling_chk, mask_chk, temp_slider]
    outputs = [plot_q, plot_k, plot_v, plot_scores, plot_attn, plot_out, summary_md]

    # Ricalcola automaticamente all'avvio e quando si clicca o si muovono i controlli
    demo.load(run_experiment, inputs=inputs, outputs=outputs)
    btn_run.click(run_experiment, inputs=inputs, outputs=outputs)
    scaling_chk.change(run_experiment, inputs=inputs, outputs=outputs)
    mask_chk.change(run_experiment, inputs=inputs, outputs=outputs)
    temp_slider.change(run_experiment, inputs=inputs, outputs=outputs)
    tokens_input.submit(run_experiment, inputs=inputs, outputs=outputs)

    btn_rand.click(randomize_w, outputs=[df_wq, df_wk, df_wv]).then(
        run_experiment, inputs=inputs, outputs=outputs
    )
    btn_reset.click(reset_all, outputs=inputs).then(
        run_experiment, inputs=inputs, outputs=outputs
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--colab", action="store_true", help="Crea un link pubblico (usalo su Colab)")
    args = parser.parse_args()
    demo.launch(share=args.colab)