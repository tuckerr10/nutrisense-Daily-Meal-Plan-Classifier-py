import numpy as np

# ============================================================
# BACKPROPAGATION - Multi-Layer Perceptron (MLP)
# Arsitektur : Input(5) → Hidden(8) → Output(3)
# Aktivasi   : Sigmoid untuk hidden & output
# Update     : Gradient Descent + Chain Rule
#
# Forward:
#   z1 = X·W1 + b1
#   a1 = sigmoid(z1)
#   z2 = a1·W2 + b2
#   a2 = sigmoid(z2)  ← prediksi
#
# Backward:
#   δ2 = (y - a2) * sigmoid'(a2)
#   δ1 = (δ2·W2ᵀ) * sigmoid'(a1)
#   ΔW2 = a1ᵀ · δ2 * η
#   ΔW1 = Xᵀ  · δ1 * η
# ============================================================

class BackpropANN:
    def __init__(self, input_size=5, hidden_size=8, output_size=3,
                 learning_rate=0.1, epochs=10000):
        """
        Args:
            input_size   : jumlah neuron input
            hidden_size  : jumlah neuron hidden layer
            output_size  : jumlah neuron output (= jumlah kelas)
            learning_rate: η
            epochs       : iterasi training
        """
        self.n_in   = input_size
        self.n_hid  = hidden_size
        self.n_out  = output_size
        self.lr     = learning_rate
        self.epochs = epochs
        self.history_mse = []

        # Inisialisasi bobot Xavier / random kecil
        np.random.seed(42)
        self.W1 = np.random.uniform(-0.5, 0.5, (input_size,  hidden_size))
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.uniform(-0.5, 0.5, (hidden_size, output_size))
        self.b2 = np.zeros((1, output_size))

    # ---- Fungsi Aktivasi ----
    def _sigmoid(self, x):
        """f(x) = 1 / (1 + e^-x)"""
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    def _sigmoid_deriv(self, a):
        """f'(x) = f(x) * (1 - f(x))  — dihitung dari output a=f(x)"""
        return a * (1.0 - a)

    # ---- Forward Propagation ----
    def _forward(self, X):
        """
        Forward pass seluruh jaringan.
        Returns: (a1, a2) — output hidden layer dan output layer
        """
        z1 = np.dot(X, self.W1) + self.b1   # net hidden
        a1 = self._sigmoid(z1)               # output hidden
        z2 = np.dot(a1, self.W2) + self.b2  # net output
        a2 = self._sigmoid(z2)               # output final
        return a1, a2

    # ---- Training ----
    def train(self, X, y):
        """
        Training loop dengan Backpropagation.

        Untuk setiap epoch:
          1. Forward propagation
          2. Hitung error & MSE
          3. Backward propagation (delta output & delta hidden)
          4. Update W1, b1, W2, b2
        """
        n = X.shape[0]
        self.history_mse = []

        for epoch in range(self.epochs):
            # --- Forward ---
            a1, a2 = self._forward(X)

            # --- Error & MSE ---
            error = y - a2
            mse   = np.mean(np.square(error))
            self.history_mse.append(mse)

            # --- Backpropagation ---
            # Delta output layer
            delta2 = error * self._sigmoid_deriv(a2)          # (n, n_out)

            # Delta hidden layer (error dipropagasi balik)
            error_hid = delta2.dot(self.W2.T)                 # (n, n_hid)
            delta1    = error_hid * self._sigmoid_deriv(a1)   # (n, n_hid)

            # --- Update Weights ---
            self.W2 += a1.T.dot(delta2) * self.lr
            self.b2 += np.sum(delta2, axis=0, keepdims=True) * self.lr
            self.W1 += X.T.dot(delta1) * self.lr
            self.b1 += np.sum(delta1, axis=0, keepdims=True) * self.lr

            # Log tiap 1000 epoch (diredam agar tidak memenuhi console tapi log training tetap jalan)
            if (epoch + 1) % 1000 == 0:
                print(f"[Backprop] Epoch {epoch+1}/{self.epochs} | MSE: {mse:.6f}")

        return self

    def predict(self, X):
        """Prediksi kelas: argmax dari output layer."""
        _, a2 = self._forward(X)
        return np.argmax(a2, axis=1)

    def predict_proba(self, X):
        """Kembalikan probabilitas tiap kelas (nilai sigmoid output)."""
        _, a2 = self._forward(X)
        return a2

    def get_architecture_info(self):
        """Info arsitektur jaringan untuk laporan."""
        return {
            "input_layer"  : self.n_in,
            "hidden_layer" : self.n_hid,
            "output_layer" : self.n_out,
            "activation"   : "Sigmoid",
            "total_weights": (self.n_in * self.n_hid) + self.n_hid + \
                             (self.n_hid * self.n_out) + self.n_out
        }
