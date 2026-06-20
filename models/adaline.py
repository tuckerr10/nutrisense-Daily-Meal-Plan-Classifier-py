import numpy as np

# ============================================================
# ADALINE - Adaptive Linear Neuron
# Algoritma: Delta Rule / LMS (Least Mean Squares)
# Fungsi Aktivasi: Linear (untuk training), Sign (untuk prediksi)
# Update Rule: w(t+1) = w(t) + η * (y - y_hat) * x
# ============================================================

class Adaline:
    def __init__(self, learning_rate=0.01, epochs=1000, threshold=0.01):
        """
        Args:
            learning_rate : η - langkah update bobot
            epochs        : jumlah iterasi training
            threshold     : batas konvergensi MSE
        """
        self.lr      = learning_rate
        self.epochs  = epochs
        self.thresh  = threshold
        self.weights = None   # bobot [w1, w2, ..., wn]
        self.bias    = None   # bias b
        self.history_mse = [] # log MSE tiap epoch

    def _net_input(self, X):
        """Hitung net = X·w + b (aktivasi linier)."""
        return np.dot(X, self.weights) + self.bias

    def _activation(self, net):
        """Fungsi aktivasi linier (identitas) — dipakai saat training."""
        return net

    def predict(self, X):
        """Prediksi dengan fungsi aktivasi sign: +1 atau -1."""
        net = self._net_input(X)
        return np.where(net >= 0.0, 1, -1)

    def predict_raw(self, X):
        """Kembalikan nilai net mentah (untuk analisis)."""
        return self._net_input(X)

    def train(self, X, y):
        """
        Training Adaline dengan Gradient Descent Batch.

        Matematika:
            y_hat = X·w + b          (forward, aktivasi linier)
            error = y - y_hat
            MSE   = (1/n) * Σ error²
            Δw    = η * Xᵀ · error / n
            Δb    = η * mean(error)

        Returns:
            self (untuk method chaining)
        """
        n_samples, n_features = X.shape
        # Inisialisasi bobot kecil acak
        np.random.seed(42)
        self.weights = np.random.uniform(-0.5, 0.5, size=(n_features, 1))
        self.bias    = np.random.uniform(-0.5, 0.5)
        self.history_mse = []

        for epoch in range(self.epochs):
            # --- Forward: hitung output linier ---
            net    = self._net_input(X)          # shape (n,1)
            output = self._activation(net)

            # --- Hitung error dan MSE ---
            error  = y - output                  # shape (n,1)
            mse    = np.mean(np.square(error))
            self.history_mse.append(mse)

            # --- Update bobot (Delta Rule) ---
            self.weights += self.lr * X.T.dot(error) / n_samples
            self.bias    += self.lr * np.mean(error)

            # --- Early stopping jika MSE sudah konvergen ---
            if mse <= self.thresh:
                print(f"[Adaline] Konvergen di epoch {epoch+1}, MSE={mse:.6f}")
                break

        return self

    def get_weights_info(self):
        """Kembalikan info bobot untuk tampilan laporan."""
        return {
            "weights": self.weights.flatten().tolist() if self.weights is not None else [],
            "bias"   : float(self.bias) if self.bias is not None else 0.0,
            "final_mse": self.history_mse[-1] if self.history_mse else None
        }

