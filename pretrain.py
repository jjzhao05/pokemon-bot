import argparse
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from config import ENCODERS, N_ACTIONS, DQNConfig, TrainConfig, apply_encoder_paths
from dqn import ARCH_VERSION, DEVICE, QNetwork, encoder_meta
from features import OBS_SIZE

DATASET_DIR = "replay_data/dataset"
EPOCHS = 10
BATCH_SIZE = 256
LR = 1e-3
VAL_FRACTION = 0.05


def load_dataset(dataset_dir: str):
    shard_paths = sorted(glob.glob(os.path.join(dataset_dir, "shard_*.npz")))
    if not shard_paths:
        raise RuntimeError(f"No shard files found in {dataset_dir}. Run build_replay_dataset.py first.")

    obs_parts, action_parts, mask_parts = [], [], []
    for path in shard_paths:
        data = np.load(path)
        obs_parts.append(data["observations"])
        action_parts.append(data["actions"])
        mask_parts.append(data["masks"])
        print(f"Loaded {path} ({data['observations'].shape[0]} samples)")

    obs = np.concatenate(obs_parts, axis=0)
    actions = np.concatenate(action_parts, axis=0)
    masks = np.concatenate(mask_parts, axis=0)
    return obs, actions, masks


def masked_cross_entropy(logits, actions, masks):
    masked_logits = logits.masked_fill(~masks, float("-1e9"))
    return F.cross_entropy(masked_logits, actions)


def evaluate(model, loader):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for obs, actions, masks in loader:
            obs, actions, masks = obs.to(DEVICE), actions.to(DEVICE), masks.to(DEVICE)
            logits = model.policy_logits(obs)
            loss = masked_cross_entropy(logits, actions, masks)
            loss_sum += loss.item() * obs.size(0)
            preds = logits.masked_fill(~masks, float("-1e9")).argmax(dim=1)
            correct += (preds == actions).sum().item()
            total += obs.size(0)
    return loss_sum / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="Behaviour-cloning pretraining from replays.")
    parser.add_argument("--encoder", choices=ENCODERS, default=DQNConfig.encoder)
    args = parser.parse_args()

    dqn_cfg, train_cfg = DQNConfig(encoder=args.encoder), TrainConfig()
    apply_encoder_paths(train_cfg, dqn_cfg)
    out_path = train_cfg.pretrained_path

    obs, actions, masks = load_dataset(DATASET_DIR)
    n = obs.shape[0]
    print(f"Total samples: {n}")

    rng = np.random.default_rng(101705)
    perm = rng.permutation(n)
    n_val = max(1, int(n * VAL_FRACTION))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    obs_t = torch.tensor(obs, dtype=torch.float32)
    actions_t = torch.tensor(actions, dtype=torch.long)
    masks_t = torch.tensor(masks, dtype=torch.bool)

    train_ds = TensorDataset(obs_t[train_idx], actions_t[train_idx], masks_t[train_idx])
    val_ds = TensorDataset(obs_t[val_idx], actions_t[val_idx], masks_t[val_idx])

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    if dqn_cfg.encoder == "gru":
        print("Note: replay shards have no battle boundaries, so the GRU is pretrained with empty history.")
    model = QNetwork(dqn_cfg).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        for obs_b, actions_b, masks_b in train_loader:
            obs_b, actions_b, masks_b = obs_b.to(DEVICE), actions_b.to(DEVICE), masks_b.to(DEVICE)
            logits = model.policy_logits(obs_b)
            loss = masked_cross_entropy(logits, actions_b, masks_b)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()

        val_loss, val_acc = evaluate(model, val_loader)
        print(f"Epoch {epoch + 1}/{EPOCHS} | val_loss={val_loss:.4f} | val_action_match={val_acc:.3f}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # The policy head is trained with cross-entropy; the Q (advantage) head is left at its
    # init so RL never inherits logits masquerading as Q-values. The shared body
    # (encoders + trunk) carries the pretrained knowledge into DQN training.
    meta = {"arch_version": ARCH_VERSION, "obs_size": OBS_SIZE, "n_actions": N_ACTIONS, **encoder_meta(dqn_cfg)}
    torch.save({"meta": meta, "state_dict": model.state_dict()}, out_path)
    print(f"Saved pretrained weights to {out_path}")


if __name__ == "__main__":
    main()
