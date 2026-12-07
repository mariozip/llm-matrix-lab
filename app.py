import argparse
import numpy as np
import plotly.graph_objects as go
import gradio as gr

from math_engine import default_matrices, random_weights, compute_self_attention
from llm_inspector import (
    AVAILABLE_MODELS,
    DEFAULT_PROMPT,
    get_backend_status,
    analyze_sentence,
    step_generate_token,
    render_inspector_views,
)
from advanced_modules import (
    default_mlp_input,
    run_mlp_experiment,
    LORA_PATTERNS,
    run_lora_experiment,
)


# ==========================================
# FUNZIONI DI SUPPORTO — MODULO 1 (MICROSCOPIO)
# ==========================================
def to_float_matrix(data):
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


def run_microscope(tokens_str, X_in, WQ_in, WK_in, WV_in, use_scaling, use_causal_mask, temperature):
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
        tokens, tokens, colorscale="RdBu",
    )
    fig_attn = make_heatmap(
        res["attention_weights"],
        "Pesi di Attenzione (dopo Softmax)",
        tokens, tokens, colorscale="Blues", zmin=0.0, zmax=1.0,
    )
    fig_out = make_heatmap(
        res["output"],
        "Output Finale = Attenzione · V",
        dim_labels, tokens, colorscale="Viridis",
    )

    last_tok = tokens[-1]
    weights_last = res["attention_weights"][-1]
    breakdown = " + ".join([f"**{w*100:.1f}%** `{t}`" for t, w in zip(tokens, weights_last)])
    summary = (
        f"### Cosa sta succedendo all'ultimo token (`{last_tok}`)?\n"
        f"Il suo nuovo vettore di output è una combinazione lineare dei vettori **V**:\n\n"
        f"> `{last_tok}` = {breakdown}"
    )
    return fig_q, fig_k, fig_v, fig_scores, fig_attn, fig_out, summary


def reset_microscope():
    X, W_Q, W_K, W_V = default_matrices()
    return "Il, gatto, dorme, bene", X, W_Q, W_K, W_V, True, True, 1.0


def randomize_w():
    return random_weights(4)


# ==========================================
# FUNZIONI DI SUPPORTO — MODULO 2 (LLM REALE)
# ==========================================
def run_real_llm(model_label, text, layer_idx, head_idx, avg_heads):
    run_data, err = analyze_sentence(model_label, text)
    if err:
        empty = go.Figure()
        return gr.update(), gr.update(), empty, empty, empty, err

    max_l = run_data["meta"]["num_layers"] - 1
    max_h = run_data["meta"]["num_heads"] - 1
    new_l = min(int(layer_idx), max_l)
    new_h = min(int(head_idx), max_h)

    fig_attn, fig_pred, fig_hs, info_md = render_inspector_views(new_l, new_h, avg_heads)
    return (
        gr.update(maximum=max_l, value=new_l),
        gr.update(maximum=max_h, value=new_h),
        fig_attn,
        fig_pred,
        fig_hs,
        info_md,
    )


def run_step_generate(model_label, text, gen_temp, layer_idx, head_idx, avg_heads):
    new_text, run_data, err = step_generate_token(model_label, text, temperature=gen_temp)
    if err or run_data is None:
        empty = go.Figure()
        return text, gr.update(), gr.update(), empty, empty, empty, err or "Errore durante la generazione."

    max_l = run_data["meta"]["num_layers"] - 1
    max_h = run_data["meta"]["num_heads"] - 1
    new_l = min(int(layer_idx), max_l)
    new_h = min(int(head_idx), max_h)

    fig_attn, fig_pred, fig_hs, info_md = render_inspector_views(new_l, new_h, avg_heads)
    return (
        new_text,
        gr.update(maximum=max_l, value=new_l),
        gr.update(maximum=max_h, value=new_h),
        fig_attn,
        fig_pred,
        fig_hs,
        info_md,
    )


def reset_prompt_text():
    return DEFAULT_PROMPT


def next_seed(current_seed):
    return int(current_seed) + 1


# ==========================================
# INTERFACCIA GRADIO COMPLETA (4 MODULI)
# ==========================================
X0, WQ0, WK0, WV0 = default_matrices()
MLP_X0 = default_mlp_input()
dim_headers = ["d1", "d2", "d3", "d4"]

with gr.Blocks(title="LLM Matrix Lab") as demo:
    gr.Markdown("# LLM Matrix Lab — Laboratorio Completo di Calcolo Matriciale per AI")

    with gr.Tabs():
        # =========================================
        # SCHEDA 1: SELF-ATTENTION AL MICROSCOPIO
        # =========================================
        with gr.Tab("1. Self-Attention (4x4)"):
            gr.Markdown(
                "Esplora a mano la formula dei Transformer: "
                "$$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{Q \\cdot K^T}{\\sqrt{d_k}} + M\\right) \\cdot V$$"
            )
            with gr.Row():
                tokens_input = gr.Textbox(
                    label="Token della frase (4 parole separate da virgola)",
                    value="Il, gatto, dorme, bene",
                    scale=2,
                )
                scaling_chk = gr.Checkbox(label="Scaling (1 / √d_k)", value=True)
                mask_chk = gr.Checkbox(label="Maschera Causale (GPT)", value=True)
                temp_slider = gr.Slider(label="Temperatura", minimum=0.1, maximum=3.0, step=0.1, value=1.0)

            with gr.Row():
                btn_run = gr.Button("Ricalcola Matrici", variant="primary")
                btn_rand = gr.Button("Pesi W Casuali")
                btn_reset = gr.Button("Ripristina Esempio")

            summary_md = gr.Markdown()

            with gr.Row():
                plot_scores = gr.Plot()
                plot_attn = gr.Plot()
                plot_out = gr.Plot()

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

            m1_inputs = [tokens_input, df_x, df_wq, df_wk, df_wv, scaling_chk, mask_chk, temp_slider]
            m1_outputs = [plot_q, plot_k, plot_v, plot_scores, plot_attn, plot_out, summary_md]

            demo.load(run_microscope, inputs=m1_inputs, outputs=m1_outputs)
            btn_run.click(run_microscope, inputs=m1_inputs, outputs=m1_outputs)
            scaling_chk.change(run_microscope, inputs=m1_inputs, outputs=m1_outputs)
            mask_chk.change(run_microscope, inputs=m1_inputs, outputs=m1_outputs)
            temp_slider.change(run_microscope, inputs=m1_inputs, outputs=m1_outputs)
            tokens_input.submit(run_microscope, inputs=m1_inputs, outputs=m1_outputs)
            btn_rand.click(randomize_w, outputs=[df_wq, df_wk, df_wv]).then(
                run_microscope, inputs=m1_inputs, outputs=m1_outputs
            )
            btn_reset.click(reset_microscope, outputs=m1_inputs).then(
                run_microscope, inputs=m1_inputs, outputs=m1_outputs
            )

        # =========================================
        # SCHEDA 2: VERO LLM AI RAGGI X (COLAB)
        # =========================================
        with gr.Tab("2. LLM Reale ai Raggi X (Colab)"):
            gr.Markdown(
                "Inserisci una frase reale per ispezionare le **vere matrici di attenzione** e clicca "
                "**+ Genera 1 token** per vedere dal vivo il ciclo autoregressivo far crescere le matrici passo dopo passo!"
            )
            llm_info_md = gr.Markdown(value=get_backend_status())

            with gr.Row():
                model_dd = gr.Dropdown(
                    choices=list(AVAILABLE_MODELS.keys()),
                    value=list(AVAILABLE_MODELS.keys())[0],
                    label="Modello LLM Open-Source",
                    scale=2,
                )
                prompt_tb = gr.Textbox(
                    label="Frase di input (si allunga a ogni passo di generazione!)",
                    value=DEFAULT_PROMPT,
                    scale=3,
                )

            with gr.Row():
                btn_analyze = gr.Button("Analizza frase", variant="secondary")
                btn_step = gr.Button("+ Genera 1 token (Passo successivo)", variant="primary")
                btn_reset_prompt = gr.Button("↺ Ripristina frase")
                gen_temp_slider = gr.Slider(
                    label="Temperatura generazione (0 = sempre la #1)",
                    minimum=0.0, maximum=1.5, step=0.1, value=0.0,
                )

            with gr.Row():
                layer_slider = gr.Slider(label="Layer (strato del Transformer)", minimum=0, maximum=23, step=1, value=0)
                head_slider = gr.Slider(label="Head (testa di attenzione)", minimum=0, maximum=13, step=1, value=0)
                avg_heads_chk = gr.Checkbox(label="Mostra media di tutte le Head", value=False)

            with gr.Row():
                real_attn_plot = gr.Plot(label="Matrice di Attenzione Reale")
                real_pred_plot = gr.Plot(label="Predizione Token Successivo")

            with gr.Accordion("Evoluzione della matrice Hidden State X^(l) al Layer selezionato", open=True):
                real_hs_plot = gr.Plot()

            btn_analyze.click(
                run_real_llm,
                inputs=[model_dd, prompt_tb, layer_slider, head_slider, avg_heads_chk],
                outputs=[layer_slider, head_slider, real_attn_plot, real_pred_plot, real_hs_plot, llm_info_md],
            )
            prompt_tb.submit(
                run_real_llm,
                inputs=[model_dd, prompt_tb, layer_slider, head_slider, avg_heads_chk],
                outputs=[layer_slider, head_slider, real_attn_plot, real_pred_plot, real_hs_plot, llm_info_md],
            )
            btn_step.click(
                run_step_generate,
                inputs=[model_dd, prompt_tb, gen_temp_slider, layer_slider, head_slider, avg_heads_chk],
                outputs=[prompt_tb, layer_slider, head_slider, real_attn_plot, real_pred_plot, real_hs_plot, llm_info_md],
            )
            btn_reset_prompt.click(reset_prompt_text, outputs=[prompt_tb]).then(
                run_real_llm,
                inputs=[model_dd, prompt_tb, layer_slider, head_slider, avg_heads_chk],
                outputs=[layer_slider, head_slider, real_attn_plot, real_pred_plot, real_hs_plot, llm_info_md],
            )

            for ctrl in [layer_slider, head_slider, avg_heads_chk]:
                ctrl.change(
                    render_inspector_views,
                    inputs=[layer_slider, head_slider, avg_heads_chk],
                    outputs=[real_attn_plot, real_pred_plot, real_hs_plot, llm_info_md],
                )

        # =========================================
        # SCHEDA 3: MLP & NON-LINEARITÀ
        # =========================================
        with gr.Tab("3. MLP & Non-linearità"):
            gr.Markdown(
                "Subito dopo l'Attenzione, ogni token attraversa un blocco **MLP** che espande lo spazio ($d \\rightarrow 4d$), "
                "applica una funzione **non-lineare** e poi ricomprime ($4d \\rightarrow d$). "
                "Prova a scegliere **'Nessuna — Solo Lineare'** per vedere cosa succede!"
            )
            mlp_seed_state = gr.State(value=42)

            with gr.Row():
                mlp_act_dd = gr.Dropdown(
                    choices=[
                        "GELU (GPT / BERT)",
                        "SiLU / Swish (Qwen / Llama)",
                        "ReLU (Classica)",
                        "Nessuna — Solo Lineare",
                    ],
                    value="GELU (GPT / BERT)",
                    label="Funzione di Attivazione",
                    scale=2,
                )
                mlp_exp_slider = gr.Slider(
                    label="Fattore di espansione (d → k·d)",
                    minimum=2, maximum=6, step=1, value=4,
                )
                mlp_res_chk = gr.Checkbox(label="Connessione Residua (+ X)", value=True)
                btn_mlp_rand = gr.Button("Rigenera pesi W1, W2")
                btn_mlp_run = gr.Button("Ricalcola", variant="primary")

            mlp_info_md = gr.Markdown()

            with gr.Row():
                mlp_curve_plot = gr.Plot()
                mlp_out_plot = gr.Plot()

            mlp_hidden_plot = gr.Plot()

            with gr.Accordion("Modifica a mano la matrice di ingresso X (4×4)", open=False):
                mlp_x_df = gr.Dataframe(
                    value=MLP_X0, headers=dim_headers, datatype="number", type="numpy",
                    interactive=True, label="Matrice X in ingresso all'MLP (4 token × 4 dim)",
                )

            m3_inputs = [mlp_x_df, mlp_act_dd, mlp_exp_slider, mlp_res_chk, mlp_seed_state]
            m3_outputs = [mlp_curve_plot, mlp_hidden_plot, mlp_out_plot, mlp_info_md]

            demo.load(run_mlp_experiment, inputs=m3_inputs, outputs=m3_outputs)
            btn_mlp_run.click(run_mlp_experiment, inputs=m3_inputs, outputs=m3_outputs)
            for ctrl in [mlp_act_dd, mlp_exp_slider, mlp_res_chk]:
                ctrl.change(run_mlp_experiment, inputs=m3_inputs, outputs=m3_outputs)
            btn_mlp_rand.click(next_seed, inputs=[mlp_seed_state], outputs=[mlp_seed_state]).then(
                run_mlp_experiment, inputs=m3_inputs, outputs=m3_outputs
            )

        # =========================================
        # SCHEDA 4: LoRA & RANGO DELLE MATRICI
        # =========================================
        with gr.Tab("4. LoRA & Rango Matrici"):
            gr.Markdown(
                "Come fa **LoRA** ad addestrare modelli da miliardi di parametri su una sola GPU? "
                "Approssima la matrice di aggiornamento $\\Delta W$ moltiplicando due **matrici sottili** "
                "$A \\cdot B$ di basso rango $r$. Muovi lo slider del rango `r` e confronta i 3 tipi di matrice!"
            )
            lora_seed_state = gr.State(value=7)

            with gr.Row():
                lora_pattern_dd = gr.Dropdown(
                    choices=LORA_PATTERNS,
                    value=LORA_PATTERNS[0],
                    label="Tipo di Matrice Target ΔW (16×16)",
                    scale=3,
                )
                lora_rank_slider = gr.Slider(
                    label="Rango LoRA (r)",
                    minimum=1, maximum=16, step=1, value=3,
                    scale=2,
                )
                btn_lora_rand = gr.Button("Nuova matrice casuale")

            lora_info_md = gr.Markdown()

            with gr.Row():
                lora_orig_plot = gr.Plot()
                lora_rec_plot = gr.Plot()
                lora_err_plot = gr.Plot()

            with gr.Row():
                lora_sv_plot = gr.Plot()
                lora_ab_plot = gr.Plot()

            m4_inputs = [lora_pattern_dd, lora_rank_slider, lora_seed_state]
            m4_outputs = [lora_orig_plot, lora_rec_plot, lora_err_plot, lora_sv_plot, lora_ab_plot, lora_info_md]

            demo.load(run_lora_experiment, inputs=m4_inputs, outputs=m4_outputs)
            lora_pattern_dd.change(run_lora_experiment, inputs=m4_inputs, outputs=m4_outputs)
            lora_rank_slider.change(run_lora_experiment, inputs=m4_inputs, outputs=m4_outputs)
            btn_lora_rand.click(next_seed, inputs=[lora_seed_state], outputs=[lora_seed_state]).then(
                run_lora_experiment, inputs=m4_inputs, outputs=m4_outputs
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--colab", action="store_true", help="Crea un link pubblico Gradio")
    args = parser.parse_args()
    demo.launch(share=args.colab)