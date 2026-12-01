"""CartPole-v1: matched vanilla DQN / Double DQN comparison.

Install: pip install gymnasium torch numpy matplotlib
Smoke test: python cartpole_dqn_comparison.py --steps 1000 --eval-every 500 --checkpoint-episodes 2 --final-episodes 2 --seeds 51
Full run: python cartpole_dqn_comparison.py
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))

    def forward(self, x):
        return self.net(x)


class Replay:
    def __init__(self, capacity):
        self.s = np.zeros((capacity, 4), np.float32)
        self.ns = np.zeros((capacity, 4), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.done = np.zeros(capacity, np.float32)
        self.capacity, self.size, self.pos = capacity, 0, 0

    def add(self, s, a, r, ns, done):
        i = self.pos
        self.s[i], self.a[i], self.r[i], self.ns[i], self.done[i] = s, a, r, ns, done
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n, rng):
        ix = rng.choice(self.size, size=n, replace=False)
        return tuple(torch.as_tensor(x[ix]) for x in (self.s, self.a, self.r, self.ns, self.done))


def evaluate(network, seeds, episodes):
    env = gym.make('CartPole-v1')
    values = []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            episode_values = []
            for episode in range(episodes):
                if episode:
                    obs, _ = env.reset()
                total = 0.0
                while True:
                    with torch.no_grad():
                        action = int(network(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).argmax(dim=1).item())
                    obs, reward, terminated, truncated, _ = env.step(action)
                    total += reward
                    if terminated or truncated:
                        break
                episode_values.append(total)
            values.append(float(np.mean(episode_values)))
    finally:
        env.close()
    return values


def write_csv(path, rows):
    if rows:
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def train(algorithm, seed, args, output):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(1)
    online, target = QNetwork(), QNetwork()
    target.load_state_dict(online.state_dict())
    optimizer = torch.optim.Adam(online.parameters(), lr=0.0005)
    replay = Replay(50_000)
    env = gym.make('CartPole-v1')
    obs, _ = env.reset(seed=seed)
    checkpoints, final_rows = [], []
    td_window, episode_return, episodes, updates = [], 0.0, 0, 0
    started = time.perf_counter()
    try:
        for step in range(1, args.steps + 1):
            eps = 1.0 + min((step - 1) / 20_000, 1.0) * (0.05 - 1.0)
            if rng.random() < eps:
                action = int(rng.integers(2))
            else:
                with torch.no_grad():
                    action = int(online(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).argmax(dim=1).item())
            next_obs, reward, terminated, truncated, _ = env.step(action)
            replay.add(obs, action, reward, next_obs, terminated)
            obs, episode_return = next_obs, episode_return + reward
            if terminated or truncated:
                episodes += 1
                obs, _ = env.reset()
                episode_return = 0.0
            if replay.size >= 1_000 and step % 4 == 0:
                s, a, r, ns, done = replay.sample(64, rng)
                with torch.no_grad():
                    if algorithm == 'Double DQN':
                        best = online(ns).argmax(dim=1, keepdim=True)
                        continuation = target(ns).gather(1, best).squeeze(1)
                    else:
                        continuation = target(ns).max(dim=1).values
                    y = r + 0.99 * (1.0 - done) * continuation
                prediction = online(s).gather(1, a.unsqueeze(1)).squeeze(1)
                td = y - prediction
                loss = nn.functional.smooth_l1_loss(prediction, y)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(online.parameters(), 10.0)
                optimizer.step()
                updates += 1
                td_window.append(float(td.detach().abs().mean()))
            if step % 1_000 == 0:
                target.load_state_dict(online.state_dict())
            if step % args.eval_every == 0 or step == args.steps:
                elapsed = time.perf_counter() - started
                eval_start = time.perf_counter()
                score = evaluate(online, [13000], args.checkpoint_episodes)[0]
                # Exclude checkpoint evaluation time from training wall time.
                started += time.perf_counter() - eval_start
                checkpoints.append({'algorithm': algorithm, 'training_seed': seed, 'environment_steps': step, 'completed_episodes': episodes, 'epsilon': eps, 'checkpoint_mean_return': score, 'mean_abs_td_error': float(np.mean(td_window)) if td_window else None, 'gradient_updates': updates, 'training_seconds': elapsed})
                td_window.clear()
                print(f'{algorithm} seed={seed} steps={step} return={score:.2f}', flush=True)
    finally:
        env.close()
    for seed_eval, score in zip([12000, 12001, 12002, 12003, 12004], evaluate(online, [12000, 12001, 12002, 12003, 12004], args.final_episodes)):
        final_rows.append({'algorithm': algorithm, 'training_seed': seed, 'evaluation_seed': seed_eval, 'episodes': args.final_episodes, 'mean_return': score})
    torch.save({'state_dict': online.state_dict(), 'algorithm': algorithm, 'seed': seed}, output / f"{algorithm.lower().replace(' ', '_')}_seed_{seed}.pt")
    return checkpoints, final_rows


def plot(rows, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for algorithm in ['DQN', 'Double DQN']:
        subset = [r for r in rows if r['algorithm'] == algorithm]
        seeds = sorted({r['training_seed'] for r in subset})
        data = [[r for r in subset if r['training_seed'] == seed] for seed in seeds]
        x = [r['environment_steps'] for r in data[0]]
        for ax, field in zip(axes, ['checkpoint_mean_return', 'mean_abs_td_error']):
            a = np.array([[np.nan if r[field] is None else r[field] for r in run] for run in data])
            mean = np.nanmean(a, axis=0)
            sd = np.nanstd(a, axis=0, ddof=1) if len(seeds) > 1 else np.zeros_like(mean)
            ax.plot(x, mean, label=algorithm)
            ax.fill_between(x, mean - sd, mean + sd, alpha=.15)
            ax.set_xlabel('Training environment steps')
            ax.grid(alpha=.25)
            ax.legend()
    axes[0].set_ylabel('Greedy checkpoint mean return')
    axes[1].set_ylabel('Mean absolute minibatch TD error')
    fig.tight_layout()
    fig.savefig(output / 'dqn_learning_diagnostics.png', dpi=300)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--steps', type=int, default=100_000)
    p.add_argument('--eval-every', type=int, default=10_000)
    p.add_argument('--checkpoint-episodes', type=int, default=100)
    p.add_argument('--final-episodes', type=int, default=500)
    p.add_argument('--seeds', type=int, nargs='+', default=[51, 52, 53, 54, 55])
    p.add_argument('--output', default='cartpole_dqn_results')
    args = p.parse_args()
    if min(args.steps, args.eval_every, args.checkpoint_episodes, args.final_episodes) < 1 or not args.seeds:
        p.error('All budgets must be positive and at least one seed is required.')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = vars(args) | {'architecture': [4, 64, 64, 2], 'optimizer': 'Adam', 'learning_rate': 0.0005, 'discount': 0.99, 'replay_capacity': 50000, 'batch_size': 64, 'learning_starts': 1000, 'update_every_steps': 4, 'target_sync_steps': 1000, 'epsilon_start': 1.0, 'epsilon_end': 0.05, 'epsilon_decay_steps': 20000, 'checkpoint_seed': 13000, 'final_evaluation_seeds': [12000, 12001, 12002, 12003, 12004], 'truncation_bootstrap': True, 'torch_version': torch.__version__, 'gymnasium_version': gym.__version__}
    (output / 'config.json').write_text(json.dumps(config, indent=2))
    checkpoints, final = [], []
    for algorithm in ['DQN', 'Double DQN']:
        for seed in args.seeds:
            c, f = train(algorithm, seed, args, output)
            checkpoints.extend(c)
            final.extend(f)
            write_csv(output / 'checkpoints.csv', checkpoints)
            write_csv(output / 'final_evaluations.csv', final)
    summaries = []
    for algorithm in ['DQN', 'Double DQN']:
        means = [np.mean([r['mean_return'] for r in final if r['algorithm'] == algorithm and r['training_seed'] == seed]) for seed in args.seeds]
        summaries.append({'algorithm': algorithm, 'mean_return': float(np.mean(means)), 'sample_std_across_models': float(np.std(means, ddof=1)) if len(means) > 1 else ''})
        print(f'{algorithm}: model-level mean={np.mean(means):.2f}, model means={means}')
    write_csv(output / 'summary.csv', summaries)
    plot(checkpoints, output)
    print(f'Saved results to {output}')


if __name__ == '__main__':
    main()
