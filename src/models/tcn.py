"""
src/models/tcn.py

Temporal Convolutional Network (TCN) classifier for 3-class UAV GNSS
attack detection.
Classes: 0=benign, 1=spoofing, 2=jamming

Architecture overview
---------------------
TCN applies 1D dilated causal convolutions along the time axis.
Each TCN block doubles the dilation rate, exponentially expanding
the receptive field without increasing parameter count.

    Block 0: dilation=1  → receptive field = kernel_size
    Block 1: dilation=2  → receptive field grows
    Block 2: dilation=4  → receptive field grows further
    ...

With kernel_size=3 and 3 blocks:
    Total receptive field = 1 + 2*(kernel_size-1)*(1+2+4) = 29 timesteps
    At 5 Hz: covers ~5.8 seconds of context per prediction

Why TCN instead of or alongside LSTM
--------------------------------------
- No vanishing gradient: dilated convolutions have direct gradient paths
- Parallelisable: all timesteps computed simultaneously (faster training)
- Explicit receptive field: you know exactly how far back the model looks
- Better for short-burst signatures: the spoofing spike in gps_hpos[0]
  is a local pattern — convolutions are well suited to detect it

Input shape difference from LSTM
----------------------------------
LSTM expects : (batch, seq_len, features)  = (batch, 50, 22)
TCN expects  : (batch, features, seq_len)  = (batch, 22, 50)

The DataLoader produces (batch, 50, 22) to match LSTM convention.
The TCN forward() method transposes internally — you do not need to
change your DataLoader or data pipeline.

Architecture
------------
Input   : (batch, seq_len=50, input_size=22)
Transpose: → (batch, 22, 50)
TCN blocks: 3 blocks, channels=64, kernel=3, dilation=[1,2,4]
Global avg pool: → (batch, 64)
Dropout : 0.3
FC      : 64 → 3 logits
"""

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm


class CausalConv1d(nn.Module):
    """
    1D causal convolution — output at time t depends only on
    inputs at times t, t-1, t-2, ..., t-(kernel_size-1).
    Causality is enforced by padding the left side only and
    trimming the right side of the output.

    Parameters
    ----------
    in_channels  : int   input feature channels
    out_channels : int   output feature channels
    kernel_size  : int   convolution kernel size
    dilation     : int   dilation rate (doubles per TCN block)
    """

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        kernel_size:  int,
        dilation:     int = 1,
    ):
        super().__init__()

        # Causal padding: pad left by (kernel_size-1)*dilation
        # so output[t] only sees input[t] and earlier
        self.padding = (kernel_size - 1) * dilation

        self.conv = weight_norm(nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            dilation=dilation,
            padding=self.padding,
        ))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, channels, seq_len)

        Returns
        -------
        (batch, out_channels, seq_len)
        """
        out = self.conv(x)
        # Remove the extra padding added on the right
        # to maintain seq_len dimension
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        return out


class TCNBlock(nn.Module):
    """
    One TCN residual block consisting of:
        CausalConv1d → ReLU → Dropout →
        CausalConv1d → ReLU → Dropout →
        residual connection (with 1x1 conv if channels change)

    The residual connection allows gradients to flow directly through
    the network, preventing vanishing gradients even in deep TCNs.

    Parameters
    ----------
    in_channels  : int   input channels
    out_channels : int   output channels
    kernel_size  : int   convolution kernel size
    dilation     : int   dilation rate for this block
    dropout      : float dropout probability
    """

    def __init__(
        self,
        in_channels:  int,
        out_channels: int,
        kernel_size:  int  = 3,
        dilation:     int  = 1,
        dropout:      float = 0.2,
    ):
        super().__init__()

        self.conv1 = CausalConv1d(in_channels,  out_channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)

        self.relu1   = nn.ReLU()
        self.relu2   = nn.ReLU()
        self.drop1   = nn.Dropout(dropout)
        self.drop2   = nn.Dropout(dropout)

        # 1x1 convolution to match channels for residual connection
        # Only needed when in_channels != out_channels
        self.residual_conv = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else None
        )

        self.relu_out = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, in_channels, seq_len)

        Returns
        -------
        (batch, out_channels, seq_len)
        """
        # Main path
        out = self.relu1(self.conv1(x))
        out = self.drop1(out)
        out = self.relu2(self.conv2(out))
        out = self.drop2(out)

        # Residual path
        residual = x if self.residual_conv is None else self.residual_conv(x)

        return self.relu_out(out + residual)


class GNSSAttackTCN(nn.Module):
    """
    TCN-based classifier for GNSS attack detection on UAVs.

    Parameters
    ----------
    input_size   : int    number of features per timestep (22)
    n_channels   : int    number of channels in each TCN block (64)
    kernel_size  : int    convolution kernel size (3)
    n_blocks     : int    number of TCN blocks (3)
    n_classes    : int    number of output classes (3)
    dropout      : float  dropout probability (0.2)

    Receptive field
    ---------------
    With kernel_size=3, n_blocks=3, dilations=[1,2,4]:
    RF = 1 + 2 * (kernel_size-1) * sum(dilations)
       = 1 + 2 * 2 * 7 = 29 timesteps = 5.8 seconds at 5Hz

    This covers enough context to detect:
    - Spoofing spike onset (sharp, 1-3 timestep change)
    - Jamming early phase transition (gradual over 5-10 timesteps)
    """

    def __init__(
        self,
        input_size:  int   = 22,
        n_channels:  int   = 64,
        kernel_size: int   = 3,
        n_blocks:    int   = 3,
        n_classes:   int   = 3,
        dropout:     float = 0.2,
    ):
        super().__init__()

        self.input_size  = input_size
        self.n_channels  = n_channels
        self.kernel_size = kernel_size
        self.n_blocks    = n_blocks
        self.n_classes   = n_classes
        self.dropout     = dropout

        # ── TCN blocks with exponentially increasing dilation ─────────────────
        blocks = []
        for i in range(n_blocks):
            dilation    = 2 ** i           # 1, 2, 4, 8, ...
            in_ch       = input_size if i == 0 else n_channels
            out_ch      = n_channels
            blocks.append(TCNBlock(
                in_channels  = in_ch,
                out_channels = out_ch,
                kernel_size  = kernel_size,
                dilation     = dilation,
                dropout      = dropout,
            ))
        self.tcn_blocks = nn.Sequential(*blocks)

        # ── Global average pooling ────────────────────────────────────────────
        # Averages across the time dimension → (batch, n_channels)
        # This summarises the entire sequence into one feature vector
        # Alternative: take only the last timestep (like LSTM)
        # Global avg pool is more robust for TCN as it considers all timesteps
        self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

        # ── Classifier head ───────────────────────────────────────────────────
        self.drop = nn.Dropout(dropout)
        self.fc   = nn.Linear(n_channels, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor  shape (batch, seq_len, input_size)
            Same shape as LSTM input — DataLoader convention.
            Internally transposed to (batch, input_size, seq_len).

        Returns
        -------
        torch.Tensor  shape (batch, n_classes)
            Raw logits. Apply softmax for probabilities.
        """
        # Transpose: (batch, seq_len, features) → (batch, features, seq_len)
        # Required because Conv1d operates on (batch, channels, length)
        x = x.transpose(1, 2)                    # (batch, 22, 50)

        # TCN blocks
        out = self.tcn_blocks(x)                  # (batch, n_channels, 50)

        # Global average pooling over time dimension
        out = self.global_avg_pool(out)           # (batch, n_channels, 1)
        out = out.squeeze(-1)                     # (batch, n_channels)

        # Classify
        out    = self.drop(out)
        logits = self.fc(out)                     # (batch, n_classes)

        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return class probabilities (softmax of logits).
        Use at inference time, not during training.
        """
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return predicted class indices (argmax of logits).
        Use at inference time for hard classification.
        """
        logits = self.forward(x)
        return torch.argmax(logits, dim=1)

    def receptive_field(self) -> int:
        """Return the total receptive field in timesteps."""
        rf = 1
        for i in range(self.n_blocks):
            dilation = 2 ** i
            rf += 2 * (self.kernel_size - 1) * dilation
        return rf

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def __repr__(self) -> str:
        rf_rows = self.receptive_field()
        rf_secs = rf_rows / 5.0
        return (
            f'GNSSAttackTCN(\n'
            f'  input_size   = {self.input_size}\n'
            f'  n_channels   = {self.n_channels}\n'
            f'  kernel_size  = {self.kernel_size}\n'
            f'  n_blocks     = {self.n_blocks}  '
            f'(dilations={[2**i for i in range(self.n_blocks)]})\n'
            f'  n_classes    = {self.n_classes}\n'
            f'  dropout      = {self.dropout}\n'
            f'  receptive_field = {rf_rows} timesteps = {rf_secs:.1f}s at 5Hz\n'
            f'  parameters   = {self.count_parameters():,}\n'
            f')'
        )


# ── Standalone test ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('=== GNSSAttackTCN architecture test ===\n')

    model = GNSSAttackTCN(
        input_size  = 22,
        n_channels  = 64,
        kernel_size = 3,
        n_blocks    = 3,
        n_classes   = 3,
        dropout     = 0.2,
    )
    print(model)

    # Test with same input shape as LSTM — (batch, seq_len, features)
    batch_size = 16
    seq_len    = 50
    n_features = 22

    dummy_input = torch.randn(batch_size, seq_len, n_features)
    print(f'\nDummy input shape  : {dummy_input.shape}  '
          f'(same as LSTM — batch, seq_len, features)')

    model.eval()
    with torch.no_grad():
        logits = model(dummy_input)
        probs  = model.predict_proba(dummy_input)
        preds  = model.predict(dummy_input)

    print(f'Logits shape       : {logits.shape}')
    print(f'Probs shape        : {probs.shape}')
    print(f'Predictions shape  : {preds.shape}')
    print(f'\nSample probs  (batch[0]): '
          f'{[round(p, 4) for p in probs[0].tolist()]}')
    print(f'Sample pred   (batch[0]): {preds[0].item()}')
    print(f'Probs sum to 1.0: {probs.sum(dim=1)[:3].tolist()}')

    # Shape assertions
    assert logits.shape == (batch_size, 3)
    assert probs.shape  == (batch_size, 3)
    assert preds.shape  == (batch_size,)
    assert abs(probs.sum(dim=1).mean().item() - 1.0) < 1e-5

    # Compare with LSTM parameter count
    from pathlib import Path
    print(f'\n✓ All shape checks passed.')
    print(f'✓ Trainable parameters: {model.count_parameters():,}')
    print(f'  (LSTM has ~214,531 params — TCN is lighter)')
    print(f'\n✓ Receptive field: {model.receptive_field()} timesteps = '
          f'{model.receptive_field()/5:.1f}s at 5Hz')