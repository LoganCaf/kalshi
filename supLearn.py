import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader, random_split

from pytorch_lightning.loggers import TensorBoardLogger



torch.set_float32_matmul_precision("high")  # or "medium"
# "high" = usually safe + fast
# "medium" = fastest, slightly less accurate



# -----------------------------
# 1) Data: loading .npz + making (x, y) pairs
# -----------------------------

class NpzTimeSeriesDataset(Dataset):
    """
    Loads a .npz where *each key is one independent time series*.

    Example keys:
      - "KXHIGHDEN-24NOV20"
      - "KXHIGHDEN-24NOV21"
      - ...

    Each key stores a numpy array, usually:
      - shape [L]          (single feature)
      - OR shape [L, C]    (multi-feature time series)

    We build training windows of length (seq_len + 1):
      x = chunk[:-1]
      y = chunk[1:]
    """

    def __init__(
        self,
        npz_path: str,
        seq_len: int,
        keys: Optional[list[str]] = None,
        stride: int = 1,
        normalize: bool = True,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.stride = stride

        z = np.load(npz_path)

        # If user doesn't specify keys, we load *all* arrays in the .npz
        all_keys = list(z.files)
        if keys is None:
            keys = all_keys
        else:
            # Keep only keys that actually exist in the file
            keys = [k for k in keys if k in z.files]

        if len(keys) == 0:
            raise ValueError(f"No valid keys found. Available keys include: {all_keys[:10]} ...")

        # ---- Load every series into a list of tensors ----
        self.series_list = []
        for k in keys:
            arr = z[k]

            # Ensure float32
            arr = arr.astype(np.float32)

            # If shape is [L], convert to [L, 1] so all series have feature dim
            if arr.ndim == 1:
                arr = arr[:, None]  # [L, 1]

            # Now we expect [L, C]
            if arr.ndim != 2:
                raise ValueError(f"Key '{k}' has unexpected shape {arr.shape}. Expected [L] or [L, C].")

            ts = torch.from_numpy(arr)  # [L, C]

            # Optional normalization PER series (good for training stability)
            if normalize:
                mean = ts.mean(dim=0, keepdim=True)           # [1, C]
                std = ts.std(dim=0, keepdim=True).clamp_min(1e-6)
                ts = (ts - mean) / std

            self.series_list.append(ts)

        # ---- Build window index mapping: dataset_idx -> (series_id, start_pos) ----
        # This supports series of different lengths.
        self.index = []
        window = seq_len + 1

        for sid, ts in enumerate(self.series_list):
            L = ts.shape[0]
            # need at least seq_len+1 points to build one training example
            if L < window:
                continue

            for s in range(0, L - window + 1, stride):
                self.index.append((sid, s))

        if len(self.index) == 0:
            raise ValueError(
                f"No training windows could be created. "
                f"Check your seq_len={seq_len}, or your time series lengths."
            )

        # Save feature dimension (C) for convenience
        self.in_dim = self.series_list[0].shape[1]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        sid, s = self.index[idx]
        ts = self.series_list[sid]  # [L, C]

        chunk = ts[s : s + self.seq_len + 1]  # [seq_len+1, C]
        x = chunk[:-1]  # [seq_len, C]
        y = chunk[1:]   # [seq_len, C]
        return x, y


# -----------------------------
# 2) RoPE (Rotary Positional Embedding) utilities
# -----------------------------

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Split last dim into two halves and rotate (x1, x2) -> (-x2, x1).
    This is a trick that implements 2D rotation efficiently.
    """
    d = x.shape[-1]
    assert d % 2 == 0, "RoPE requires an even head dimension."
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create cos/sin caches for RoPE.

    Returns:
      cos: [seq_len, head_dim]
      sin: [seq_len, head_dim]

    Idea:
      For each position t and each frequency, compute angle = t * inv_freq.
      Then apply cos(angle) and sin(angle) to rotate Q and K.
    """
    assert head_dim % 2 == 0, "head_dim must be even."

    half = head_dim // 2
    # inv_freq shape: [half]
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=dtype) / half))
    # positions shape: [seq_len]
    positions = torch.arange(seq_len, device=device, dtype=dtype)

    # freqs shape: [seq_len, half]
    freqs = torch.einsum("t,d->td", positions, inv_freq)

    # duplicate to match [seq_len, head_dim] so rotate_half matches layout
    emb = torch.cat([freqs, freqs], dim=-1)  # [seq_len, head_dim]
    cos = emb.cos()
    sin = emb.sin()
    return cos, sin


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply RoPE to Q and K.

    Expected shapes:
      q, k: [B, H, T, Dh]
      cos, sin: [T, Dh]

    Returns rotated q, k.
    """
    # Broadcast cos/sin across batch and heads:
    # [T, Dh] -> [1, 1, T, Dh]
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)

    q = (q * cos) + (rotate_half(q) * sin)
    k = (k * cos) + (rotate_half(k) * sin)
    return q, k


# -----------------------------
# 3) Causal multi-head attention WITH RoPE
# -----------------------------

class CausalSelfAttentionRoPE(nn.Module):
    """
    A small, readable implementation of multi-head self-attention:
      - causal mask (can't look into the future)
      - RoPE applied to Q and K
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # Single linear to create Q, K, V at once (common and efficient)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

        # We'll build RoPE caches lazily (first forward) and reuse if seq_len doesn't change
        self.register_buffer("rope_cos", None, persistent=False)
        self.register_buffer("rope_sin", None, persistent=False)
        self.cached_seq_len: Optional[int] = None

    def _get_rope(self, T: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if (self.rope_cos is None) or (self.cached_seq_len != T) or (self.rope_cos.device != device) or (self.rope_cos.dtype != dtype):
            cos, sin = build_rope_cache(T, self.head_dim, device=device, dtype=dtype)
            self.rope_cos = cos
            self.rope_sin = sin
            self.cached_seq_len = T
        return self.rope_cos, self.rope_sin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, d_model]
        returns: [B, T, d_model]
        """
        B, T, _ = x.shape

        # 1) Project to Q,K,V
        qkv = self.qkv(x)  # [B, T, 3*d_model]
        q, k, v = qkv.chunk(3, dim=-1)  # each [B, T, d_model]

        # 2) Reshape for multi-head: [B, H, T, Dh]
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # 3) Apply RoPE to Q and K
        cos, sin = self._get_rope(T, device=x.device, dtype=x.dtype)
        q, k = apply_rope(q, k, cos, sin)

        # 4) Scaled dot-product attention: scores = QK^T / sqrt(Dh)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B,H,T,T]

        # 5) Causal mask: block attending to future tokens.
        # Create an upper-triangular mask where positions j>i are masked.
        causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)  # [T,T]
        scores = scores.masked_fill(causal, float("-inf"))

        # 6) Softmax to get attention weights
        att = F.softmax(scores, dim=-1)
        att = self.dropout(att)

        # 7) Weighted sum of values
        y = torch.matmul(att, v)  # [B,H,T,Dh]

        # 8) Merge heads back: [B,T,d_model]
        y = y.transpose(1, 2).contiguous().view(B, T, self.d_model)
        y = self.out(y)
        y = self.dropout(y)
        return y


# -----------------------------
# 4) Transformer block (pre-norm)
# -----------------------------

class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_mult: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttentionRoPE(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)

        hidden = mlp_mult * d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm: normalize BEFORE each sublayer (stable)
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


# -----------------------------
# 5) The full model for next-step regression
# -----------------------------

class TimeSeriesTransformer(nn.Module):
    """
    For 1D time series regression.

    Input x: [B, T, 1]
    Output y_hat: [B, T, 1] (predict next value at each step)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_layers: int,
        mlp_mult: int,
        dropout: float,
        in_dim: int = 1,
        out_dim: int = 1,
    ):
        super().__init__()

        # Project the raw numeric input into a higher-dimensional embedding space
        self.in_proj = nn.Linear(in_dim, d_model)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, mlp_mult, dropout)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)

        # Final projection back to a single number
        self.out_proj = nn.Linear(d_model, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(x)   # [B,T,d_model]
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        y_hat = self.out_proj(x)  # [B,T,1]
        return y_hat


# -----------------------------
# 6) Lightning module: training / validation logic
# -----------------------------

class LitTimeSeries(pl.LightningModule):
    def __init__(
        self,
        in_dim: int = 30,
        out_dim: int = 30,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        mlp_mult: int = 4,
        dropout: float = 0.1,
        lr: float = 3e-4,
        weight_decay: float = 0.01,
        predict_last_only: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.model = TimeSeriesTransformer(
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            mlp_mult=mlp_mult,
            dropout=dropout,
            in_dim=in_dim,
            out_dim=out_dim,
        )

        self.predict_last_only = predict_last_only
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Lightning uses forward() when you call model(x).
        """
        return self.model(x)

    def _loss(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Compute the training loss.

        y_hat and y are usually [B, T, C] where C=30 in your case.
        """
        if self.predict_last_only:
            # Only compare the final timestep: [B, C]
            return F.mse_loss(y_hat[:, -1, :], y[:, -1, :])
        else:
            # Compare all timesteps: [B, T, C]
            return F.mse_loss(y_hat, y)
    
    def _mae(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Mean Absolute Error (MAE).
        For your data: y_hat and y are [B, T, 30].
        """
        if self.predict_last_only:
            return (y_hat[:, -1, :] - y[:, -1, :]).abs().mean()
        else:
            return (y_hat - y).abs().mean()


    def training_step(self, batch, batch_idx):
        """
        One training step = one mini-batch.

        batch = (x, y)
        x: [B, T, 30]
        y: [B, T, 30]  (next-step targets)
        """
        x, y = batch
        y_hat = self(x)  # calls forward()

        loss = self._loss(y_hat, y)
        mae = self._mae(y_hat, y)
        mae_last = (y_hat[:, -1, :] - y[:, -1, :]).abs().mean()


        # Log training loss (shows in progress bar)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train_mae", mae,   prog_bar=True, on_step=True, on_epoch=True)
        self.log("train_mae_last", mae_last, prog_bar=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        """
        Same as training_step but without optimizer updates.
        """
        x, y = batch
        y_hat = self(x)
        loss = self._loss(y_hat, y)
        mae = self._mae(y_hat, y)
        mae_last = (y_hat[:, -1, :] - y[:, -1, :]).abs().mean()

        self.log("val_loss", loss, prog_bar=True, on_epoch=True)
        self.log("val_mae",  mae,  prog_bar=True, on_epoch=True)
        self.log("val_mae_last", mae_last, prog_bar=True, on_epoch=True)
        return loss

    def configure_optimizers(self):
        """
        Lightning calls this once to get your optimizer (and schedulers).

        AdamW is the standard optimizer for transformers.
        """
        opt = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )

        # Simple cosine scheduler (optional but helpful)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=100)

        return {"optimizer": opt, "lr_scheduler": sch}




# -----------------------------
# 7) Lightning DataModule: clean way to manage dataloaders
# -----------------------------

class TimeSeriesDataModule(pl.LightningDataModule):
    def __init__(
        self,
        npz_path: str,
        seq_len: int,
        batch_size: int,
        key: str = "data",
        stride: int = 1,
        normalize: bool = True,
        num_workers: int = 0,
        val_split: float = 0.1,
    ):
        super().__init__()
        self.npz_path = npz_path
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.key = key
        self.stride = stride
        self.normalize = normalize
        self.num_workers = num_workers
        self.val_split = val_split

    def setup(self, stage: Optional[str] = None):
        full = NpzTimeSeriesDataset(
            npz_path=self.npz_path,
            seq_len=self.seq_len,
            keys=None,
            stride=self.stride,
            normalize=self.normalize,
        )


        n_val = int(len(full) * self.val_split)
        n_train = len(full) - n_val
        self.train_ds, self.val_ds = random_split(full, [n_train, n_val])

    def train_dataloader(self):
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )


# -----------------------------
# 8) A simple "main" training entry point
# -----------------------------

def main():
    npz_path = "markets_by_event.npz"

    seq_len = 64
    batch_size = 128

    # Load *all series keys* automatically:
    dataset = NpzTimeSeriesDataset(
        npz_path=npz_path,
        seq_len=seq_len,
        keys=None,        # <-- loads all keys in the npz
        stride=1,
        normalize=False,
    )

    print("Number of windows:", len(dataset))
    print("Feature dim (in_dim):", dataset.in_dim)  # usually 1

    # Then split into train/val
    n_val = int(0.1 * len(dataset))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=16,
        pin_memory=True,
        persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=16,
        pin_memory=True,
        persistent_workers=True,
    )

    logger = TensorBoardLogger(
        save_dir="tb_logs",
        name="timeseries_rope",
    )


    model = LitTimeSeries(
        d_model=512,
        n_heads=8,
        n_layers=16,
        dropout=0.1,
        lr=3e-4,
        weight_decay=0.01,
        predict_last_only=False,
    )

    trainer = pl.Trainer(
        max_epochs=20,
        accelerator="auto",
        devices="auto",
        precision="16-mixed" if torch.cuda.is_available() else 32,
        gradient_clip_val=1.0,
        log_every_n_steps=20,
        logger=logger,
    )

    trainer.fit(model, train_loader, val_loader)



if __name__ == "__main__":
    main()
