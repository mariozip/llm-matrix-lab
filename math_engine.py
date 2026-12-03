import numpy as np


def default_matrices():
    """Restituisce matrici giocattolo 4x4 (4 token, embedding di dimensione 4)."""
    # Ogni riga è il vettore (embedding) di un token
    X = np.array([
        [1.0, 0.2, 0.0, 0.5],  # Token 1 (es. Il)
        [0.1, 1.0, 0.8, 0.2],  # Token 2 (es. gatto)
        [0.0, 0.7, 1.0, 0.4],  # Token 3 (es. dorme)
        [0.5, 0.1, 0.3, 1.0],  # Token 4 (es. bene)
    ])

    # Pesi per proiettare X in Query (cosa cerco), Key (cosa offro), Value (cosa trasmetto)
    W_Q = np.array([
        [0.8, 0.1, 0.0, 0.2],
        [0.2, 0.9, 0.3, 0.0],
        [0.0, 0.4, 0.8, 0.1],
        [0.1, 0.0, 0.2, 0.9],
    ])

    W_K = np.array([
        [0.7, 0.2, 0.1, 0.0],
        [0.1, 0.8, 0.4, 0.2],
        [0.0, 0.5, 0.9, 0.1],
        [0.2, 0.0, 0.1, 0.8],
    ])

    W_V = np.array([
        [1.0, 0.0, 0.2, 0.0],
        [0.0, 1.0, 0.1, 0.3],
        [0.2, 0.3, 1.0, 0.0],
        [0.0, 0.1, 0.0, 1.0],
    ])

    return X, W_Q, W_K, W_V


def random_weights(dim=4):
    """Genera matrici casuali W_Q, W_K, W_V arrotondate a 2 decimali."""
    rng = np.random.default_rng()
    W_Q = np.round(rng.uniform(-1.0, 1.0, (dim, dim)), 2)
    W_K = np.round(rng.uniform(-1.0, 1.0, (dim, dim)), 2)
    W_V = np.round(rng.uniform(-1.0, 1.0, (dim, dim)), 2)
    return W_Q, W_K, W_V


def softmax(x, axis=-1):
    """Softmax numericamente stabile (gestisce correttamente anche -inf dalla maschera)."""
    x_max = np.max(x, axis=axis, keepdims=True)
    # Evita NaN se un'intera riga fosse -inf
    x_max = np.where(np.isfinite(x_max), x_max, 0.0)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def compute_self_attention(X, W_Q, W_K, W_V, use_scaling=True, use_causal_mask=True, temperature=1.0):
    """
    Esegue tutti i passaggi matriciali della Scaled Dot-Product Self-Attention:
    Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(d_k) + Mask) @ V
    """
    d_k = W_Q.shape[1]

    # 1. Proiezioni lineari (moltiplicazione tra matrici)
    Q = X @ W_Q
    K = X @ W_K
    V = X @ W_V

    # 2. Prodotto scalare tra tutte le Query e tutte le Key (affinità tra token)
    raw_scores = Q @ K.T

    # 3. Scaling per evitare che i valori esplodano prima della Softmax
    scale_factor = np.sqrt(d_k) if use_scaling else 1.0
    temp = max(float(temperature), 0.05)
    scaled_scores = raw_scores / (scale_factor * temp)

    # 4. Maschera Causale (stile GPT: impedisce di guardare i token futuri)
    if use_causal_mask:
        seq_len = X.shape[0]
        mask = np.triu(np.ones((seq_len, seq_len)), k=1).astype(bool)
        masked_scores = np.where(mask, -np.inf, scaled_scores)
    else:
        masked_scores = scaled_scores.copy()

    # 5. Softmax riga per riga: trasforma i punteggi in probabilità (somma = 1)
    attention_weights = softmax(masked_scores, axis=-1)

    # 6. Output finale: media pesata dei vettori Value
    output = attention_weights @ V

    return {
        "Q": Q,
        "K": K,
        "V": V,
        "raw_scores": raw_scores,
        "scaled_scores": scaled_scores,
        "masked_scores": masked_scores,
        "attention_weights": attention_weights,
        "output": output,
        "scale_factor": scale_factor,
    }