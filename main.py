import math
import random
from dataclasses import dataclass
from typing import Optional, Tuple, Deque, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader

# Your environment (Gymnasium style)
from game import Game

from pytorch_lightning.loggers import TensorBoardLogger



# ------------------------------------------------------------
# 0) Performance tweak: use Tensor Cores better on recent GPUs
# ------------------------------------------------------------
torch.set_float32_matmul_precision("high")


# ============================================================
# 1) RoPE helpers (same idea as the supervised transformer)
# ============================================================

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Split last dim into two halves and rotate:
      (x1, x2) -> (-x2, x1)
    """
    d = x.shape[-1]
    assert d % 2 == 0, "RoPE head_dim must be even"
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def build_rope_cache(seq_len: int, head_dim: int, device, dtype, base: float = 10000.0):
    """
    Returns cos,sin: [T, head_dim]
    """
    assert head_dim % 2 == 0
    half = head_dim // 2

    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=dtype) / half))
    positions = torch.arange(seq_len, device=device, dtype=dtype)

    freqs = torch.einsum("t,d->td", positions, inv_freq)   # [T, half]
    emb = torch.cat([freqs, freqs], dim=-1)               # [T, head_dim]

    return emb.cos(), emb.sin()


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """
    q,k: [B, H, T, Dh]
    cos,sin: [T, Dh]
    """
    cos = cos.unsqueeze(0).unsqueeze(0)  # [1,1,T,Dh]
    sin = sin.unsqueeze(0).unsqueeze(0)

    q = (q * cos) + (rotate_half(q) * sin)
    k = (k * cos) + (rotate_half(k) * sin)
    return q, k


# ============================================================
# 2) Causal attention with RoPE
# ============================================================

class CausalSelfAttentionRoPE(nn.Module):
    """
    A readable MHA implementation:
      - RoPE on Q/K
      - causal mask (optional)
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float, causal: bool = True):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.causal = causal

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

        # cache RoPE (rebuild if T changes)
        self.register_buffer("rope_cos", None, persistent=False)
        self.register_buffer("rope_sin", None, persistent=False)
        self.cached_T: Optional[int] = None

    def _get_rope(self, T: int, device, dtype):
        if (
            self.rope_cos is None
            or self.cached_T != T
            or self.rope_cos.device != device
            or self.rope_cos.dtype != dtype
        ):
            cos, sin = build_rope_cache(T, self.head_dim, device=device, dtype=dtype)
            self.rope_cos = cos
            self.rope_sin = sin
            self.cached_T = T
        return self.rope_cos, self.rope_sin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, d_model]
        """
        B, T, _ = x.shape

        qkv = self.qkv(x)              # [B,T,3*d_model]
        q, k, v = qkv.chunk(3, dim=-1) # each [B,T,d_model]

        # reshape into heads: [B,H,T,Dh]
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # apply RoPE
        cos, sin = self._get_rope(T, device=x.device, dtype=x.dtype)
        q, k = apply_rope(q, k, cos, sin)

        # attention scores
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B,H,T,T]

        # causal mask = prevent attending to future within the window
        if self.causal:
            causal_mask = torch.triu(
                torch.ones(T, T, device=x.device, dtype=torch.bool),
                diagonal=1,
            )
            scores = scores.masked_fill(causal_mask, float("-inf"))

        att = F.softmax(scores, dim=-1)
        att = self.drop(att)

        y = att @ v  # [B,H,T,Dh]
        y = y.transpose(1, 2).contiguous().view(B, T, self.d_model)

        y = self.out(y)
        y = self.drop(y)
        return y


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_mult: int, dropout: float, causal: bool = True):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttentionRoPE(d_model, n_heads, dropout, causal=causal)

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
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


# ============================================================
# 3) Transformer Q-network (Dueling DQN style)
# ============================================================

class TransformerDuelingQ(nn.Module):
    """
    Input: a window of observations  [B, T, obs_dim]
    Output: Q-values for each action [B, n_actions]

    We encode the whole sequence then pool to one vector,
    then use dueling heads: Value + Advantage.
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        T: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        mlp_mult: int = 4,
        dropout: float = 0.1,
        causal: bool = False,
        dueling: bool = True,
        pool: str = "last",   # "last" or "mean"
    ):
        super().__init__()
        assert pool in ["last", "mean"]

        self.T = T
        self.d_model = d_model
        self.n_actions = n_actions
        self.dueling = dueling
        self.pool = pool

        self.in_proj = nn.Linear(obs_dim, d_model)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, mlp_mult, dropout, causal=causal)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)

        if dueling:
            self.value = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, 1),
            )
            self.adv = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, n_actions),
            )
        else:
            self.head = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, n_actions),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, obs_dim]
        """
        h = self.in_proj(x)  # [B,T,d_model]
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h)

        # Pool sequence -> single vector
        if self.pool == "last":
            z = h[:, -1, :]        # [B, d_model] last timestep
        else:
            z = h.mean(dim=1)      # [B, d_model] mean pooling

        if self.dueling:
            V = self.value(z)                  # [B,1]
            A = self.adv(z)                    # [B,n_actions]
            Q = V + (A - A.mean(dim=1, keepdim=True))
            return Q
        else:
            return self.head(z)


# ============================================================
# 4) Replay buffer (simple + stable)
# ============================================================

@dataclass
class Transition:
    s: np.ndarray     # [T, obs_dim]
    a: int
    r: float
    s2: np.ndarray    # [T, obs_dim]
    done: float       # 1.0 if terminal else 0.0


class ReplayBuffer:
    """
    Simple uniform replay buffer.
    """
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buf: List[Transition] = []
        self.pos = 0

    def __len__(self):
        return len(self.buf)

    def push(self, tr: Transition):
        if len(self.buf) < self.capacity:
            self.buf.append(tr)
        else:
            self.buf[self.pos] = tr
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int) -> List[Transition]:
        return random.sample(self.buf, batch_size)


# ============================================================
# 5) Dummy Dataset to drive Lightning "steps"
# ============================================================

class DummyStepDataset(Dataset):
    """
    Lightning expects a dataloader.
    In RL, we don't really have supervised batches.

    This dataset just provides N steps so Lightning knows how long to train.
    """
    def __init__(self, total_steps: int):
        self.total_steps = total_steps

    def __len__(self):
        return self.total_steps

    def __getitem__(self, idx):
        return 0  # unused


# ============================================================
# 6) LightningModule: DQN training loop (env + replay inside)
# ============================================================

class LitTransformerDQN(pl.LightningModule):
    """
    This LightningModule implements DQN:

      - Collect experience from env with epsilon-greedy policy
      - Store transitions in replay buffer
      - Sample minibatches from replay
      - Train online Q-network with Double-DQN target
      - Periodically copy online -> target network

    IMPORTANT:
      We use MANUAL optimization because in RL we don't always train every step.
    """
    def __init__(
        self,
        obs_dim: int = 30,
        n_actions: int = 13,
        T: int = 50,

        # model hyperparams
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        dropout: float = 0.1,
        dueling: bool = True,
        pool: str = "last",
        causal: bool = False,

        # DQN hyperparams
        lr: float = 3e-4,
        gamma: float = 0.99,
        batch_size: int = 256,
        replay_capacity: int = 200_000,
        warmup_steps: int = 10_000,
        collect_per_step: int = 1,         # how many env steps to collect each training_step
        train_every: int = 1,              # how often to train (in Lightning steps)
        target_update_every: int = 2000,   # how often to update target network (in env steps)

        # exploration schedule
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay_steps: int = 200_000,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.automatic_optimization = False  # we call backward/step manually

        self.q_online = TransformerDuelingQ(
            obs_dim=obs_dim,
            n_actions=n_actions,
            T=T,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            causal=causal,
            dueling=dueling,
            pool=pool,
        )
        self.q_target = TransformerDuelingQ(
            obs_dim=obs_dim,
            n_actions=n_actions,
            T=T,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
            causal=causal,
            dueling=dueling,
            pool=pool,
        )
        self.q_target.load_state_dict(self.q_online.state_dict())
        self.q_target.eval()

        self.replay = ReplayBuffer(replay_capacity)

        # env state (initialized in on_train_start)
        self.env = None
        self.obs = None
        self.ep_reward = 0.0
        self.ep_len = 0

        self.env_steps = 0  # count real env steps (not lightning steps)

    # --------------------------
    # epsilon schedule
    # --------------------------
    def epsilon(self) -> float:
        t = self.env_steps
        # exponential-ish decay
        eps = self.hparams.eps_end + (self.hparams.eps_start - self.hparams.eps_end) * math.exp(
            -t / float(self.hparams.eps_decay_steps)
        )
        return float(eps)

    # --------------------------
    # environment init/reset
    # --------------------------
    def on_train_start(self):
        # Create env here so it's on the correct process/device context
        self.env = Game()
        obs, _ = self.env.reset()

        # obs should be [T, obs_dim]
        self.obs = obs
        self.ep_reward = 0.0
        self.ep_len = 0

    # --------------------------
    # choose action (epsilon greedy)
    # --------------------------
    @torch.no_grad()
    def act(self, obs: np.ndarray, eps: float) -> int:
        if random.random() < eps:
            return random.randrange(self.hparams.n_actions)

        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)  # [1,T,obs_dim]
        q = self.q_online(x)  # [1, A]
        return int(q.argmax(dim=1).item())

    # --------------------------
    # one env step + store transition
    # --------------------------
    def collect_experience(self):
        eps = self.epsilon()
        action = self.act(self.obs, eps)

        next_obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated

        self.ep_reward += float(reward)
        self.ep_len += 1
        self.env_steps += 1

        # store transition in replay buffer
        tr = Transition(
            s=self.obs.astype(np.float32),
            a=int(action),
            r=float(reward),
            s2=next_obs.astype(np.float32),
            done=float(done),
        )
        self.replay.push(tr)

        # advance
        self.obs = next_obs

        # if episode ends, reset
        if done:
            # log episode stats
            self.log("episode_reward", self.ep_reward, prog_bar=True)
            self.log("episode_len", float(self.ep_len), prog_bar=False)

            obs, _ = self.env.reset()
            self.obs = obs
            self.ep_reward = 0.0
            self.ep_len = 0

    # --------------------------
    # sample batch from replay and do one DQN update
    # --------------------------
    def train_from_replay(self) -> Optional[torch.Tensor]:
        if len(self.replay) < self.hparams.warmup_steps:
            return None

        batch = self.replay.sample(self.hparams.batch_size)

        # convert batch -> tensors
        s  = torch.as_tensor(np.stack([b.s for b in batch]),  dtype=torch.float32, device=self.device)  # [B,T,obs_dim]
        a  = torch.as_tensor([b.a for b in batch],            dtype=torch.long,    device=self.device)  # [B]
        r  = torch.as_tensor([b.r for b in batch],            dtype=torch.float32, device=self.device)  # [B]
        s2 = torch.as_tensor(np.stack([b.s2 for b in batch]), dtype=torch.float32, device=self.device)
        d  = torch.as_tensor([b.done for b in batch],         dtype=torch.float32, device=self.device)  # [B]

        # Q(s, a) from online
        q = self.q_online(s).gather(1, a.unsqueeze(1)).squeeze(1)  # [B]

        # Double DQN target:
        # action chosen by online, value from target
        with torch.no_grad():
            a2 = self.q_online(s2).argmax(dim=1)  # [B]
            q2 = self.q_target(s2).gather(1, a2.unsqueeze(1)).squeeze(1)  # [B]
            y = r + self.hparams.gamma * (1.0 - d) * q2

        # Huber loss (SmoothL1) is more stable than MSE for Q-learning
        loss = F.smooth_l1_loss(q, y)

        # Some useful metrics
        td_abs = (y - q).abs().mean()
        q_mean = q.mean()

        self.log("loss", loss, prog_bar=True)
        self.log("td_abs", td_abs, prog_bar=False)
        self.log("q_mean", q_mean, prog_bar=False)
        self.log("epsilon", self.epsilon(), prog_bar=True)

        return loss

    # --------------------------
    # main Lightning training_step
    # --------------------------
    def training_step(self, batch, batch_idx):
        """
        batch is unused (dummy), but Lightning calls us for each step.

        We'll:
          1) collect a few env transitions
          2) maybe train from replay
          3) maybe update target network
        """
        # 1) collect experience
        for _ in range(self.hparams.collect_per_step):
            self.collect_experience()

        # 2) only train every N Lightning steps
        if (batch_idx % self.hparams.train_every) != 0:
            return None

        # 3) sample replay + update
        loss = self.train_from_replay()
        if loss is None:
            return None

        opt = self.optimizers()
        opt.zero_grad()
        self.manual_backward(loss)
        torch.nn.utils.clip_grad_norm_(self.q_online.parameters(), 1.0)
        opt.step()

        # 4) update target net occasionally (based on ENV steps)
        if self.env_steps % self.hparams.target_update_every == 0:
            self.q_target.load_state_dict(self.q_online.state_dict())

        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.q_online.parameters(), lr=self.hparams.lr, weight_decay=1e-9)


# ============================================================
# 7) Main: run training
# ============================================================

def main():
    # Key RL knobs
    total_lightning_steps = 200_000  # how many times training_step is called
    T = 50
    obs_dim = 30
    n_actions = 13

    # Dataloader: dummy steps (RL data comes from env inside the LightningModule)
    ds = DummyStepDataset(total_lightning_steps)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)

    model = LitTransformerDQN(
        obs_dim=obs_dim,
        n_actions=n_actions,
        T=T,

        # Transformer size (start small!)
        d_model=512,
        n_heads=8,
        n_layers=16,
        dropout=0.1,
        dueling=True,
        pool="last",
        causal=False,  # "False" usually better for RL since whole window is past anyway

        # DQN hyperparams
        lr=3e-4,
        gamma=0.99,
        batch_size=256,
        replay_capacity=200_000,
        warmup_steps=10_000,
        collect_per_step=1,
        train_every=1,
        target_update_every=2000,

        # Exploration
        eps_start=1.0,
        eps_end=0.05,
        eps_decay_steps=200_000,
    )

    logger = TensorBoardLogger(
        save_dir="tb_logs",
        name="dqn_rope",
    )

    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="auto",
        devices="auto",
        precision="16-mixed" if torch.cuda.is_available() else 32,
        log_every_n_steps=50,
        enable_checkpointing=False,
        logger=logger,   # ✅ this enables TensorBoard output
    )


    trainer.fit(model, train_dataloaders=dl)


if __name__ == "__main__":
    main()
