import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from collections import deque
import math
import torch.optim as optim
import time
import numpy as np
import threading
import queue
from game import Game
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


torch.set_float32_matmul_precision("high")



class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class DuelingTransformerDQN(nn.Module):
    def __init__(self, obs_dim=30, n_actions=13, T=50, d_model=256, nhead=4, num_layers=4, dropout=0.0):
        super().__init__()
        self.inp = nn.Linear(obs_dim, d_model)
        self.pos = PositionalEncoding(d_model, max_len=T)

        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        self.norm = nn.LayerNorm(d_model)

        # Dueling heads
        self.value = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
        self.adv   = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, n_actions))

    def forward(self, x):
        # x: (B, 40, 30)
        h = self.inp(x)
        h = self.pos(h)
        h = self.enc(h)
        #z = self.norm(h[:, -1, :])  # last-step pooling
        z = h.mean(dim=1)

        V = self.value(z)           # (B, 1)
        A = self.adv(z)             # (B, A)
        Q = V + (A - A.mean(dim=1, keepdim=True))
        return Q


class SumTree:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float32)
        self.data = np.empty(capacity, dtype=object)
        self.write = 0
        self.n_entries = 0

    def total(self):
        return float(self.tree[0])

    def add(self, p: float, item):
        idx = self.write + self.capacity - 1
        self.data[self.write] = item
        self.update(idx, p)
        self.write = (self.write + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def update(self, idx: int, p: float):
        change = p - self.tree[idx]
        self.tree[idx] = p
        while idx != 0:
            idx = (idx - 1) // 2
            self.tree[idx] += change

    def get(self, s: float):
        idx = 0
        while True:
            left = 2 * idx + 1
            right = left + 1
            if left >= len(self.tree):
                break
            if s <= self.tree[left]:
                idx = left
            else:
                s -= self.tree[left]
                idx = right
        data_idx = idx - (self.capacity - 1)
        return idx, self.tree[idx], self.data[data_idx]

class PrioritizedReplayBuffer:
    def __init__(self, capacity: int, alpha: float = 0.6, eps: float = 1e-5):
        self.tree = SumTree(capacity)
        self.alpha = alpha
        self.eps = eps
        self.max_p = 1.0

    def __len__(self):
        return self.tree.n_entries

    def push(self, transition):
        p = max(self.max_p, 1e-3)
        self.tree.add(p, transition)


    def sample(self, batch_size: int, beta: float = 0.4):
        total = self.tree.total()
        N = self.tree.n_entries
        if N == 0 or not np.isfinite(total) or total <= 0:
            return None

        batch, idxs, ps = [], [], []
        segment = total / batch_size

        for i in range(batch_size):
            # resample a few times until we hit a real transition
            for _ in range(20):
                a = segment * i
                b = segment * (i + 1)
                s = random.random() * (b - a) + a

                idx, p, data = self.tree.get(s)

                if data is None:
                    continue
                if not np.isfinite(p) or p <= 0:
                    continue

                batch.append(data)
                idxs.append(idx)
                ps.append(p)
                break
            else:
                # couldn't find a valid sample
                return None

        ps = np.asarray(ps, dtype=np.float32)
        ps = np.maximum(ps, 1e-12)

        probs = ps / (total + 1e-8)
        probs = np.maximum(probs, 1e-12)

        weights = (N * probs) ** (-beta)
        weights = weights / (weights.max() + 1e-8)
        weights = np.nan_to_num(weights, nan=1.0, posinf=1.0, neginf=1.0).astype(np.float32)

        return idxs, batch, weights


    def update_priorities(self, idxs, td_errors):
        td_errors = np.asarray(td_errors, dtype=np.float32)
        td_errors = np.nan_to_num(td_errors, nan=1.0, posinf=1.0, neginf=1.0)

        ps = (np.abs(td_errors) + self.eps) ** self.alpha
        ps = np.maximum(ps, 1e-3)  # never 0

        for idx, p in zip(idxs, ps):
            self.tree.update(idx, float(p))

        self.max_p = max(self.max_p, float(ps.max()))

class Replay:
    def __init__(self, cap):
        self.buf = deque(maxlen=cap)
    def __len__(self): return len(self.buf)
    def push(self, tr): self.buf.append(tr)
    def sample(self, bs):
        batch = random.sample(self.buf, bs)
        return batch

class NStepAdder:
    def __init__(self, n: int, gamma: float, replay: Replay):
        self.n = n
        self.gamma = gamma
        self.replay = replay
        self.q = deque()

    def reset(self):
        self.q.clear()

    def add(self, s, a, r, s2, done):
        self.q.append((s, a, r, s2, done))

        if len(self.q) < self.n:
            if done:
                self._flush()
            return

        R, s_n, done_n = self._compute_n_step()
        s0, a0 = self.q[0][0], self.q[0][1]
        transition = (s0.astype(np.float32), int(a0), float(R), s_n.astype(np.float32), float(done_n))
        self.replay.push(transition)

        self.q.popleft()

        if done:
            self._flush()

    def _compute_n_step(self):
        R = 0.0
        s_n = self.q[-1][3]
        done_n = self.q[-1][4]
        for i, (_, _, r, _, d) in enumerate(self.q):
            R += (self.gamma ** i) * float(r)
            if d:
                done_n = True
                s_n = self.q[i][3]
                break
        return R, s_n, done_n

    def _flush(self):
        while len(self.q) > 0:
            R = 0.0
            s_n = self.q[-1][3]
            done_n = self.q[-1][4]
            for i, (_, _, r, _, d) in enumerate(self.q):
                R += (self.gamma ** i) * float(r)
                if d:
                    done_n = True
                    s_n = self.q[i][3]
                    break
            s0, a0 = self.q[0][0], self.q[0][1]
            self.replay.push((s0.astype(np.float32), int(a0), float(R), s_n.astype(np.float32), float(done_n)))
            self.q.popleft()


def dqn_update_per_nstep(online, target, optimizer, batch, weights,
                        gamma=0.99, n_step=3, device="cuda"):

    s, a, r, s2, done = zip(*batch)

    s   = torch.from_numpy(np.stack(s)).to(device)            # (B,40,30)
    s2  = torch.from_numpy(np.stack(s2)).to(device)
    a   = torch.tensor(a, dtype=torch.long, device=device)    # (B,)
    r   = torch.tensor(r, dtype=torch.float32, device=device)
    done= torch.tensor(done, dtype=torch.float32, device=device)
    w   = torch.from_numpy(weights).to(device)                # (B,)

    # Q(s,a)
    q = online(s).gather(1, a.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        a2 = online(s2).argmax(dim=1)
        q2 = target(s2).gather(1, a2.unsqueeze(1)).squeeze(1)
        y = r + (gamma ** n_step) * (1.0 - done) * q2

    td = y - q
    loss = (w * F.smooth_l1_loss(q, y, reduction="none")).mean()

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(online.parameters(), 1.0)
    optimizer.step()

    return float(loss.item()), td.detach().abs().cpu().numpy()

device = "cuda"

# --- Models ---
online = DuelingTransformerDQN().to(device)
target = DuelingTransformerDQN().to(device)
target.load_state_dict(online.state_dict())
target.eval()

# actor is used ONLY for action selection in collector/eval threads
actor = DuelingTransformerDQN().to(device)
actor.load_state_dict(online.state_dict())
actor.eval()

optimizer = optim.AdamW(online.parameters(), lr=1e-3, weight_decay=1e-9)

# --- Replay ---
capacity = 200_000
replay = Replay(capacity)

gamma = 0.99
n_step = 3
batch_size = 1024
warmup = 10_000
target_update_every = 2_000

# Train frequency knobs (IMPORTANT for speed)
train_every_steps = 4          # learner updates every N collected steps
updates_per_train = 1           # how many gradient steps each time
actor_sync_every = 20         # copy online->actor every N learner updates (or steps)

# --- Epsilon schedule for collector ---
eps_start, eps_end, eps_decay = 1.0, 0.05, 200_000
global_step = 0
global_step_lock = threading.Lock()

def epsilon_by_step(t):
    return eps_end + (eps_start - eps_end) * math.exp(-t / eps_decay)

# --- Locks ---
replay_lock = threading.Lock()
actor_lock = threading.Lock()

# --- Queues for logging ---
ep_log_q = queue.Queue(maxsize=1000)     # (episode, ep_reward, ep_return_minus1, steps, eps, seconds)
eval_log_q = queue.Queue(maxsize=1000)   # (eval_id, eval_reward, eval_return_minus1)
loss_log_q = queue.Queue(maxsize=100)

stop_event = threading.Event()

if 1:
    ckpt = torch.load("checkpoints/dqn_latest.pt", map_location=device)

    online.load_state_dict(ckpt["model_state_dict"])
    target.load_state_dict(ckpt["target_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    #lobal_step = ckpt.get("global_step", 0)
    start_episode = ckpt.get("episode", 0) + 1

    online.to(device).train()
    target.to(device).eval()

    actor.load_state_dict(online.state_dict())
    actor.to(device).eval()


    #print("loaded:", "episode", start_episode-1, "global_step", global_step)

def collector_thread_fn():
    """Runs episodes, pushes transitions into replay."""
    global global_step

    env = Game()
    nstep_adder = NStepAdder(n=n_step, gamma=gamma, replay=replay)

    episode = 0
    while not stop_event.is_set():
        episode += 1
        st = time.time()

        obs, _ = env.reset()
        nstep_adder.reset()
        done = False
        ep_reward = 0.0
        #ep_growth = 1.0
        steps = 0
        sworth = env.getWorth()

        # eps=0 every 10th episode like you did
        with global_step_lock:
            gs = global_step
        eps = 0.0 if (episode % 10 == 0) else float(epsilon_by_step(gs))

        while not done and not stop_event.is_set():
            # choose action using actor model
            if random.random() < eps:
                action = random.randrange(13)
            else:
                with torch.no_grad():
                    with actor_lock:
                        x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                        action = int(actor(x).argmax(dim=1).item())

            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            ep_reward += float(reward)
            #ep_growth *= float(np.exp(reward))

            # push n-step transition (needs replay lock inside replay.push via NStepAdder)
            # easiest: lock around nstep_adder.add (it calls replay.push)
            with replay_lock:
                nstep_adder.add(obs, action, reward, next_obs, done)

            obs = next_obs
            steps += 1

            with global_step_lock:
                global_step += 1

        try:
            ep_log_q.put_nowait((episode, min(ep_reward,5), min((env.getWorth()/sworth) - 1.0,100), steps, eps, time.time() - st))
        except queue.Full:
            pass


def learner_thread_fn():
    """Samples replay and performs training on GPU."""
    global global_step

    learn_updates = 0
    last_target_sync_step = 0

    while not stop_event.is_set():
        # check if enough data
        with replay_lock:
            buf_len = len(replay)
        if buf_len < warmup:
            time.sleep(0.01)
            continue

        # only train every N env steps
        with global_step_lock:
            gs = global_step
        if gs % train_every_steps != 0:
            time.sleep(0.001)
            continue

        for _ in range(updates_per_train):
            # sample
            with replay_lock:
                # re-check length under lock
                if len(replay) < batch_size:
                    continue
                batch = replay.sample(batch_size)
            weights = np.ones(batch_size, dtype=np.float32)

            # update
            loss_t, td_t = dqn_update_per_nstep(
                online, target, optimizer, batch, weights,
                gamma=gamma, n_step=n_step, device=device
            )
            learn_updates += 1

            # Get max Q for monitoring
            with torch.no_grad():
                sample_s, _, _, _, _ = zip(*batch)
                sample_s = torch.from_numpy(np.stack(sample_s)).to(device)
                current_max_q = online(sample_s).max().item()

            # target update based on env steps (like you had)
            # do it in learner thread (single writer)
            if gs - last_target_sync_step >= target_update_every:
                target.load_state_dict(online.state_dict())
                last_target_sync_step = gs

            # periodically sync actor weights
            if learn_updates % (actor_sync_every // max(1, train_every_steps)) == 0:
                with actor_lock:
                    actor.load_state_dict(online.state_dict())
            
            try:
                loss_log_q.put_nowait((loss_t, current_max_q))
            except queue.Full:
                pass

        # tiny yield
        time.sleep(0.001)


def evaluator_thread_fn():
    """Runs occasional evaluation episodes with eps=0 using actor model."""
    env = Game()
    eval_id = 0
    nstep_adder = NStepAdder(n=n_step, gamma=gamma, replay=replay)
    while not stop_event.is_set():
        time.sleep(5.0)  # evaluate every 10 seconds (adjust)
        if stop_event.is_set():
            break
        
        nstep_adder.reset()
        eval_id += 1
        obs, _ = env.reset()
        done = False
        ep_reward = 0.0
        ep_growth = 1.0

        while not done and not stop_event.is_set():
            with torch.no_grad():
                with actor_lock:
                    x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                    action = int(actor(x).argmax(dim=1).item())
            #action = 12
            
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            ep_reward += float(reward)
            ep_growth *= float(np.exp(reward))

            # push n-step transition (needs replay lock inside replay.push via NStepAdder)
            # easiest: lock around nstep_adder.add (it calls replay.push)
            with replay_lock:
                nstep_adder.add(obs, action, reward, next_obs, done)

            obs = next_obs

        try:
            pass
            eval_log_q.put_nowait((eval_id, ep_reward, ep_growth - 1.0))
        except queue.Full:
            pass


# --- Start threads ---
collector_t = threading.Thread(target=collector_thread_fn, daemon=True)
learner_t   = threading.Thread(target=learner_thread_fn, daemon=True)
evaluator_t = threading.Thread(target=evaluator_thread_fn, daemon=True)

collector_t.start()
learner_t.start()
evaluator_t.start()

# --- Main logging loop ---
allRewards = []
allReturns = []
cur_loss = 0.0
cur_q = 0.0

try:
    while True:
        while not loss_log_q.empty():
            try:
                cur_loss, cur_q = loss_log_q.get_nowait()
            except queue.Empty:
                break
        
        # consume episode logs
        try:
            with global_step_lock:
                gs = global_step
            episode, ep_reward, ep_ret, steps, eps, secs = ep_log_q.get(timeout=1.0)
            print(f"ep={episode} | loss={cur_loss:.6f} | max_q={cur_q:.4f} | "
                  f"reward={ep_reward:.2f} | return={ep_ret:.2f} | steps={steps} | epsilon={float(epsilon_by_step(gs)):.4f}")

            # smoothing like your code
            if len(allRewards) == 0:
                allRewards.append(ep_reward)
                allReturns.append(ep_ret)
            else:
                use = 1 / min(30, episode)
                allRewards.append(allRewards[-1] * (1 - use) + ep_reward * use)
                allReturns.append(allReturns[-1] * (1 - use) + ep_ret * use)

            # plot every 10 eps
            if episode % 10 == 0:
                rewards_arr = np.asarray(allRewards, dtype=np.float32)
                returns_arr = np.asarray(allReturns, dtype=np.float32)

                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
                ax1.axhline(0, linestyle='--')
                ax1.plot(rewards_arr)
                ax1.set_title("Smoothed episode log-reward")
                ax1.set_ylabel("log reward")

                ax2.axhline(0, linestyle='--')
                ax2.plot(returns_arr)
                ax2.set_title("Smoothed episode arithmetic return")
                ax2.set_xlabel("episode")
                ax2.set_ylabel("return")

                fig.tight_layout()
                fig.savefig("rewards_and_returns.png", dpi=200)
                plt.close(fig)

            # checkpoints every 100 eps (safe: only learner writes weights; but saving can happen here)
            if episode % 100 == 0:
                ckpt = {
                    "model_state_dict": online.state_dict(),
                    "target_state_dict": target.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "global_step": global_step,
                    "episode": episode,
                }
                torch.save(ckpt, "checkpoints/dqn_latest.pt")
                torch.save(ckpt, f"checkpoints/dqn_point_{episode}_{allRewards[-1]}_{allReturns[-1]}.pt")

        except queue.Empty:
            pass

        # consume eval logs
        while True:
            try:
                eval_id, er, eret = eval_log_q.get_nowait()
                print(f"[EVAL] id={eval_id} reward={er:.2f} arith_return={eret:.2f}")
            except queue.Empty:
                break

except KeyboardInterrupt:
    print("Stopping...")
    stop_event.set()
    collector_t.join(timeout=1.0)
    learner_t.join(timeout=1.0)
    evaluator_t.join(timeout=1.0)
