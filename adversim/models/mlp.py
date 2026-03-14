"""MLP Neural Network IDS backend with ART compatibility."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, classification_report

from adversim.models.base import IDSModel


class MLPNetwork(nn.Module):
    """Feed-forward neural network for binary classification.

    Architecture: Linear(n_in, 256) → ReLU → Dropout(0.3)
                → Linear(256, 128) → ReLU → Dropout(0.3)
                → Linear(128, 2)

    Two output neurons for ART PyTorchClassifier compatibility
    (ART expects multi-class output with softmax/logits).
    """

    def __init__(self, n_features: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPIDS(IDSModel):
    """MLP-based IDS with PyTorch backend.

    Designed for ART compatibility — wraps in PyTorchClassifier for
    gradient-based attacks (FGSM, PGD, JSMA).
    """

    def __init__(
        self,
        n_features: int = 122,
        lr: float = 1e-3,
        batch_size: int = 512,
        epochs: int = 50,
        patience: int = 5,
        device: str = "cpu",
    ):
        self.n_features = n_features
        self.lr = lr
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.device = torch.device(device)
        self.model = MLPNetwork(n_features).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int | None = None) -> None:
        if seed is not None:
            # Deterministic training so the released checkpoint is reproducible:
            # pins weight init and DataLoader shuffle order (CPU).
            import os, random
            os.environ["PYTHONHASHSEED"] = str(seed)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.use_deterministic_algorithms(True, warn_only=True)
        self.n_features = X.shape[1]
        self.model = MLPNetwork(self.n_features).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        # 90/10 train/val split for early stopping
        n_val = int(len(X) * 0.1)
        indices = np.random.RandomState(42).permutation(len(X))
        val_idx, train_idx = indices[:n_val], indices[n_val:]

        X_t = torch.FloatTensor(X[train_idx]).to(self.device)
        y_t = torch.LongTensor(y[train_idx]).to(self.device)
        X_v = torch.FloatTensor(X[val_idx]).to(self.device)
        y_v = torch.LongTensor(y[val_idx]).to(self.device)

        train_loader = DataLoader(
            TensorDataset(X_t, y_t), batch_size=self.batch_size, shuffle=True
        )

        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(self.epochs):
            self.model.train()
            epoch_loss = 0.0
            for X_batch, y_batch in train_loader:
                self.optimizer.zero_grad()
                logits = self.model(X_batch)
                loss = self.criterion(logits, y_batch)
                loss.backward()
                self.optimizer.step()
                epoch_loss += loss.item()

            # Validation
            self.model.eval()
            with torch.no_grad():
                val_logits = self.model(X_v)
                val_loss = self.criterion(val_logits, y_v).item()
                val_preds = val_logits.argmax(dim=1).cpu().numpy()
                val_acc = accuracy_score(y_v.cpu().numpy(), val_preds)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1

            if (epoch + 1) % 5 == 0:
                print(
                    f"  Epoch {epoch+1}/{self.epochs} — "
                    f"train_loss: {epoch_loss/len(train_loader):.4f}, "
                    f"val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}"
                )

            if patience_counter >= self.patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(self.device)
            logits = self.model(X_t)
            preds = logits.argmax(dim=1).cpu().numpy()
        return preds.astype(np.int32)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(self.device)
            logits = self.model(X_t)
            proba = torch.softmax(logits, dim=1).cpu().numpy()
        # Return probability of attack class
        return proba[:, 1].astype(np.float32)

    def predict_proba_full(self, X: np.ndarray) -> np.ndarray:
        """Return full (N, 2) probability matrix — needed by ART."""
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(self.device)
            logits = self.model(X_t)
            proba = torch.softmax(logits, dim=1).cpu().numpy()
        return proba.astype(np.float32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": self.model.state_dict(),
                "n_features": self.n_features,
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.n_features = checkpoint["n_features"]
        self.model = MLPNetwork(self.n_features).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])

    @property
    def name(self) -> str:
        return "mlp"

    def get_art_classifier(self):
        """Wrap this model in ART's PyTorchClassifier for gradient attacks."""
        from art.estimators.classification import PyTorchClassifier

        art_model = PyTorchClassifier(
            model=self.model,
            loss=self.criterion,
            optimizer=self.optimizer,
            input_shape=(self.n_features,),
            nb_classes=2,
            device_type="cpu",
        )
        return art_model

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        preds = self.predict(X)
        acc = accuracy_score(y, preds)
        report = classification_report(y, preds, output_dict=True)
        return {"accuracy": acc, "report": report}
