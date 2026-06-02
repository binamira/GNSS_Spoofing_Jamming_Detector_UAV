"""
src/models/lstm.py

LSTM classifier for 3-class UAV GNSS attack detection.
Classes: 0=benign, 1=spoofing, 2=jamming

Architecture
------------
Input   : (batch, seq_len=50, input_size=22)
LSTM    : 2 stacked layers, hidden_size=128, dropout between layers
Dropout : 0.3 applied to LSTM output before classifier
FC      : 128 → 3 logits (one per class)

Why this architecture
---------------------
- 2 LSTM layers: first layer learns low-level temporal patterns
  (step-to-step changes in innovations), second layer learns
  higher-level patterns (sustained drift, transition phases)
- hidden_size=128: large enough to capture the three distinct
  attack signatures, small enough to avoid overfitting on 197
  training windows
- dropout=0.3: regularisation for small dataset — randomly zeros
  30% of LSTM outputs during training to prevent memorisation
- Single FC layer: simple classifier on top of learned features,
  no hidden layer needed since LSTM already extracts rich features

Input/Output
------------
Input  : float32 tensor (batch, 50, 22) — scaled windows
Output : float32 tensor (batch, 3)      — raw logits (not softmax)
         Pass to CrossEntropyLoss during training
         Pass to softmax for probability output at inference
"""

import torch
import torch.nn as nn


class GNSSAttackLSTM(nn.Module):
    """
    LSTM-based classifier for GNSS attack detection on UAVs.

    Parameters
    ----------
    input_size  : int   Number of features per timestep (22)
    hidden_size : int   LSTM hidden state size (128)
    num_layers  : int   Number of stacked LSTM layers (2)
    n_classes   : int   Number of output classes (3)
    dropout     : float Dropout probability between LSTM layers (0.3)
    """

    def __init__(
        self,
        input_size:  int   = 22,
        hidden_size: int   = 128,
        num_layers:  int   = 2,
        n_classes:   int   = 3,
        dropout:     float = 0.3,
    ):
        super().__init__()

        self.input_size  = input_size
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.n_classes   = n_classes
        self.dropout     = dropout

        # ── LSTM ──────────────────────────────────────────────────────────────
        # batch_first=True means input shape is (batch, seq_len, features)
        # which matches our (batch, 50, 22) tensor directly
        # dropout only applied between layers, not after the last layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # ── Dropout after LSTM output ──────────────────────────────────────────
        # Applied to the final hidden state before the classifier
        self.drop = nn.Dropout(p=dropout)

        # ── Classifier head ───────────────────────────────────────────────────
        # Takes the last timestep's hidden state → 3 class logits
        self.fc = nn.Linear(hidden_size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor  shape (batch, seq_len, input_size)
            Scaled input windows.

        Returns
        -------
        torch.Tensor  shape (batch, n_classes)
            Raw logits. Apply softmax for probabilities, or pass
            directly to CrossEntropyLoss during training.
        """
        # lstm_out : (batch, seq_len, hidden_size) — output at every timestep
        # h_n      : (num_layers, batch, hidden_size) — final hidden state
        # c_n      : (num_layers, batch, hidden_size) — final cell state
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Take the output at the LAST timestep only
        # This is the LSTM's summary of the entire 10-second window
        # Shape: (batch, hidden_size)
        last_output = lstm_out[:, -1, :]

        # Apply dropout for regularisation
        out = self.drop(last_output)

        # Classify → (batch, n_classes)
        logits = self.fc(out)

        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return class probabilities (softmax of logits).
        Use this at inference time, not during training.

        Parameters
        ----------
        x : torch.Tensor  shape (batch, seq_len, input_size)

        Returns
        -------
        torch.Tensor  shape (batch, n_classes)
            Probabilities summing to 1.0 per sample.
        """
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return predicted class indices (argmax of logits).
        Use this at inference time for hard classification.

        Parameters
        ----------
        x : torch.Tensor  shape (batch, seq_len, input_size)

        Returns
        -------
        torch.Tensor  shape (batch,)
            Predicted class indices: 0=benign, 1=spoofing, 2=jamming
        """
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        return (
            f'GNSSAttackLSTM(\n'
            f'  input_size  = {self.input_size}\n'
            f'  hidden_size = {self.hidden_size}\n'
            f'  num_layers  = {self.num_layers}\n'
            f'  n_classes   = {self.n_classes}\n'
            f'  dropout     = {self.dropout}\n'
            f'  parameters  = {self.count_parameters():,}\n'
            f')'
        )


# ── Standalone test ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('=== GNSSAttackLSTM architecture test ===\n')

    # Instantiate with exact dimensions from pipeline
    model = GNSSAttackLSTM(
        input_size  = 22,
        hidden_size = 128,
        num_layers  = 2,
        n_classes   = 3,
        dropout     = 0.3,
    )
    print(model)

    # Test forward pass with a dummy batch
    batch_size = 16
    seq_len    = 50
    n_features = 22

    dummy_input = torch.randn(batch_size, seq_len, n_features)
    print(f'\nDummy input shape  : {dummy_input.shape}')

    model.eval()
    with torch.no_grad():
        logits = model(dummy_input)
        probs  = model.predict_proba(dummy_input)
        preds  = model.predict(dummy_input)

    print(f'Logits shape       : {logits.shape}   (batch, n_classes)')
    print(f'Probs shape        : {probs.shape}    (batch, n_classes)')
    print(f'Predictions shape  : {preds.shape}    (batch,)')
    print(f'\nSample logits  (batch[0]): {logits[0].tolist()}')
    print(f'Sample probs   (batch[0]): {[round(p, 4) for p in probs[0].tolist()]}')
    print(f'Sample pred    (batch[0]): {preds[0].item()}')
    print(f'\nProbs sum to 1.0: {probs.sum(dim=1)[:3].tolist()}')

    # Verify shapes
    assert logits.shape == (batch_size, 3),  f'Wrong logits shape: {logits.shape}'
    assert probs.shape  == (batch_size, 3),  f'Wrong probs shape: {probs.shape}'
    assert preds.shape  == (batch_size,),    f'Wrong preds shape: {preds.shape}'
    assert abs(probs.sum(dim=1).mean().item() - 1.0) < 1e-5, 'Probs do not sum to 1'

    print('\n✓ All shape checks passed.')
    print(f'✓ Total trainable parameters: {model.count_parameters():,}')