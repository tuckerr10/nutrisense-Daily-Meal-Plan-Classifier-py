import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend untuk Streamlit

def plot_mse_curve(history_adaline, history_backprop):
    """
    Plot MSE training untuk kedua model dalam satu figur.
    Returns matplotlib Figure object (untuk st.pyplot).
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.patch.set_facecolor("#0e1117")  # dark background

    for ax, history, title, color in zip(
        axes,
        [history_adaline, history_backprop],
        ["Adaline — MSE Training", "Backpropagation — MSE Training"],
        ["#00d4ff", "#ff6b6b"]
    ):
        ax.plot(history, color=color, linewidth=1.8)
        ax.set_facecolor("#1a1a2e")
        ax.set_title(title, color="white", fontsize=12, fontweight="bold")
        ax.set_xlabel("Epoch", color="white")
        ax.set_ylabel("MSE", color="white")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")
        ax.grid(True, linestyle="--", alpha=0.3, color="white")

    plt.tight_layout()
    return fig


def plot_prediction_bar(probabilities, class_names):
    """
    Bar chart probabilitas prediksi Backpropagation.
    Returns matplotlib Figure.
    """
    # Color palette matching: Sangat Sehat -> Green (#00c851), Cukup Sehat -> Yellow/Orange (#ffbb33), Tidak Sehat -> Red (#ff4444)
    colors = ["#00c851", "#ffbb33", "#ff4444"]
    fig, ax = plt.subplots(figsize=(6, 3))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#1a1a2e")

    # Invert the display order so Sangat Sehat is at the top of the horizontal bar chart
    display_names = list(reversed(class_names))
    display_probs = list(reversed(probabilities[0] * 100))
    display_colors = list(reversed(colors))

    bars = ax.barh(display_names, display_probs, color=display_colors, edgecolor="none", height=0.5)
    ax.set_xlabel("Probabilitas (%)", color="white")
    ax.set_xlim(0, 100)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")

    # Tampilkan nilai di ujung bar
    for bar, val in zip(bars, display_probs):
        ax.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", color="white", fontsize=10, fontweight="bold")

    plt.tight_layout()
    return fig


def plot_weight_heatmap(weights, title="Bobot W1 (Hidden Layer)"):
    """
    Heatmap visualisasi bobot jaringan Backpropagation.
    Returns matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#0e1117")
    im = ax.imshow(weights, cmap="RdYlGn", aspect="auto")
    
    # Customize the colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(plt.getp(cbar.ax.axes, 'yticklabels'), color='white')

    ax.set_title(title, color="white", fontsize=11, fontweight="bold")
    ax.set_xlabel("Hidden Neurons (Neuron Tersembunyi)", color="white")
    ax.set_ylabel("Input Features (Fitur Input)", color="white")
    ax.tick_params(colors="white")
    feature_labels = ["Kalori", "Gula", "Serat", "Protein", "Lemak"]
    ax.set_yticks(range(len(feature_labels)))
    ax.set_yticklabels(feature_labels, color="white")
    plt.tight_layout()
    return fig
