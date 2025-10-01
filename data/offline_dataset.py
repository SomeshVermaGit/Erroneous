import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple
from pathlib import Path
import json
import pickle


class OfflineDataset(Dataset):
    """PyTorch Dataset for offline RL training from cluster traces"""

    def __init__(self, trace_files: List[str], normalize: bool = True):
        """
        Args:
            trace_files: List of trace file paths
            normalize: Whether to normalize observations and rewards
        """
        self.transitions = []
        self.normalize = normalize

        # Load all traces
        for trace_file in trace_files:
            self._load_trace_file(trace_file)

        print(f"Loaded {len(self.transitions)} transitions from {len(trace_files)} trace files")

        # Compute normalization statistics
        if self.normalize and self.transitions:
            self._compute_normalization_stats()

    def _load_trace_file(self, filepath: str):
        """Load transitions from a single trace file"""
        filepath = Path(filepath)

        # Try pickle first
        pickle_path = filepath.with_suffix('.pkl')
        if pickle_path.exists():
            with open(pickle_path, 'rb') as f:
                episodes = pickle.load(f)
        else:
            with open(filepath, 'r') as f:
                data = json.load(f)
                episodes = data.get('episodes', [])

        # Extract transitions
        for episode in episodes:
            for step in episode['steps']:
                transition = {
                    'observation': np.array(step['observation'], dtype=np.float32),
                    'action': np.array(step['action'], dtype=np.int64),
                    'reward': float(step['reward']),
                    'next_observation': np.array(step['next_observation'], dtype=np.float32),
                    'done': bool(step['done'])
                }
                self.transitions.append(transition)

    def _compute_normalization_stats(self):
        """Compute mean/std for normalization"""
        observations = np.array([t['observation'] for t in self.transitions])
        rewards = np.array([t['reward'] for t in self.transitions])

        self.obs_mean = observations.mean(axis=0)
        self.obs_std = observations.std(axis=0) + 1e-8
        self.reward_mean = rewards.mean()
        self.reward_std = rewards.std() + 1e-8

        print(f"Normalization stats computed:")
        print(f"  Observation mean: {self.obs_mean.mean():.4f}, std: {self.obs_std.mean():.4f}")
        print(f"  Reward mean: {self.reward_mean:.4f}, std: {self.reward_std:.4f}")

    def __len__(self) -> int:
        return len(self.transitions)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single transition"""
        transition = self.transitions[idx]

        obs = transition['observation']
        next_obs = transition['next_observation']
        reward = transition['reward']

        if self.normalize:
            obs = (obs - self.obs_mean) / self.obs_std
            next_obs = (next_obs - self.obs_mean) / self.obs_std
            reward = (reward - self.reward_mean) / self.reward_std

        return {
            'observation': torch.from_numpy(obs),
            'action': torch.tensor(transition['action'], dtype=torch.long),
            'reward': torch.tensor(reward, dtype=torch.float32),
            'next_observation': torch.from_numpy(next_obs),
            'done': torch.tensor(transition['done'], dtype=torch.float32)
        }

    def get_dataloader(self, batch_size: int = 256, shuffle: bool = True,
                      num_workers: int = 0) -> DataLoader:
        """Create a DataLoader for this dataset"""
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True
        )

    def split(self, train_ratio: float = 0.8) -> Tuple['OfflineDataset', 'OfflineDataset']:
        """Split dataset into train and validation sets"""
        n_train = int(len(self.transitions) * train_ratio)

        train_dataset = OfflineDataset.__new__(OfflineDataset)
        val_dataset = OfflineDataset.__new__(OfflineDataset)

        # Split transitions
        indices = np.random.permutation(len(self.transitions))
        train_indices = indices[:n_train]
        val_indices = indices[n_train:]

        train_dataset.transitions = [self.transitions[i] for i in train_indices]
        val_dataset.transitions = [self.transitions[i] for i in val_indices]

        # Share normalization stats
        train_dataset.normalize = self.normalize
        val_dataset.normalize = self.normalize

        if self.normalize:
            train_dataset.obs_mean = self.obs_mean
            train_dataset.obs_std = self.obs_std
            train_dataset.reward_mean = self.reward_mean
            train_dataset.reward_std = self.reward_std

            val_dataset.obs_mean = self.obs_mean
            val_dataset.obs_std = self.obs_std
            val_dataset.reward_mean = self.reward_mean
            val_dataset.reward_std = self.reward_std

        print(f"Split dataset: {len(train_dataset)} train, {len(val_dataset)} val")

        return train_dataset, val_dataset


def create_offline_dataset_from_directory(directory: str, pattern: str = "*.json",
                                         normalize: bool = True) -> OfflineDataset:
    """Helper function to create dataset from all traces in a directory"""
    directory = Path(directory)
    trace_files = list(directory.glob(pattern))

    if not trace_files:
        raise ValueError(f"No trace files found in {directory} matching pattern {pattern}")

    print(f"Found {len(trace_files)} trace files in {directory}")

    return OfflineDataset([str(f) for f in trace_files], normalize=normalize)
