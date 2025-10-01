import json
import pickle
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime
import numpy as np


class TraceCollector:
    """Collects and stores cluster traces for offline RL training"""

    def __init__(self, output_dir: str = "./data/traces"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.current_episode = []
        self.episodes = []

    def record_step(self, observation: np.ndarray, action: np.ndarray,
                    reward: float, next_observation: np.ndarray,
                    done: bool, info: Dict[str, Any]):
        """Record a single step in the trace"""
        step_data = {
            'observation': observation.tolist() if isinstance(observation, np.ndarray) else observation,
            'action': action.tolist() if isinstance(action, np.ndarray) else action,
            'reward': float(reward),
            'next_observation': next_observation.tolist() if isinstance(next_observation, np.ndarray) else next_observation,
            'done': bool(done),
            'info': info,
            'timestamp': datetime.now().isoformat()
        }
        self.current_episode.append(step_data)

        if done:
            self.finalize_episode()

    def finalize_episode(self):
        """Finalize and store the current episode"""
        if not self.current_episode:
            return

        episode_data = {
            'steps': self.current_episode,
            'episode_length': len(self.current_episode),
            'total_reward': sum(step['reward'] for step in self.current_episode),
            'timestamp': datetime.now().isoformat()
        }

        self.episodes.append(episode_data)
        self.current_episode = []

    def save_traces(self, filename: str = None):
        """Save collected traces to disk"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"traces_{timestamp}.json"

        filepath = self.output_dir / filename

        with open(filepath, 'w') as f:
            json.dump({
                'episodes': self.episodes,
                'num_episodes': len(self.episodes),
                'total_steps': sum(ep['episode_length'] for ep in self.episodes)
            }, f, indent=2)

        print(f"Saved {len(self.episodes)} episodes to {filepath}")

        # Also save as pickle for faster loading
        pickle_path = filepath.with_suffix('.pkl')
        with open(pickle_path, 'wb') as f:
            pickle.dump(self.episodes, f)

        return str(filepath)

    def load_traces(self, filepath: str):
        """Load traces from disk"""
        filepath = Path(filepath)

        # Try pickle first (faster)
        pickle_path = filepath.with_suffix('.pkl')
        if pickle_path.exists():
            with open(pickle_path, 'rb') as f:
                self.episodes = pickle.load(f)
        else:
            with open(filepath, 'r') as f:
                data = json.load(f)
                self.episodes = data['episodes']

        print(f"Loaded {len(self.episodes)} episodes from {filepath}")
        return self.episodes

    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about collected traces"""
        if not self.episodes:
            return {}

        episode_lengths = [ep['episode_length'] for ep in self.episodes]
        episode_rewards = [ep['total_reward'] for ep in self.episodes]

        return {
            'num_episodes': len(self.episodes),
            'total_steps': sum(episode_lengths),
            'avg_episode_length': np.mean(episode_lengths),
            'std_episode_length': np.std(episode_lengths),
            'avg_episode_reward': np.mean(episode_rewards),
            'std_episode_reward': np.std(episode_rewards),
            'min_reward': np.min(episode_rewards),
            'max_reward': np.max(episode_rewards)
        }


class K8sClusterTraceCollector(TraceCollector):
    """Specialized trace collector for real Kubernetes clusters"""

    def __init__(self, output_dir: str = "./data/traces", cluster_name: str = "default"):
        super().__init__(output_dir)
        self.cluster_name = cluster_name
        self.cluster_metadata = {
            'cluster_name': cluster_name,
            'start_time': datetime.now().isoformat()
        }

    def record_cluster_state(self, nodes: List[Dict], pods: List[Dict],
                            metrics: Dict[str, Any]):
        """Record full cluster state snapshot"""
        snapshot = {
            'timestamp': datetime.now().isoformat(),
            'nodes': nodes,
            'pods': pods,
            'metrics': metrics,
            'cluster_name': self.cluster_name
        }

        snapshot_file = self.output_dir / f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(snapshot_file, 'w') as f:
            json.dump(snapshot, f, indent=2)

        return snapshot_file

    def save_traces(self, filename: str = None):
        """Save with cluster metadata"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"cluster_{self.cluster_name}_traces_{timestamp}.json"

        filepath = self.output_dir / filename

        with open(filepath, 'w') as f:
            json.dump({
                'cluster_metadata': self.cluster_metadata,
                'episodes': self.episodes,
                'num_episodes': len(self.episodes),
                'total_steps': sum(ep['episode_length'] for ep in self.episodes)
            }, f, indent=2)

        print(f"Saved {len(self.episodes)} episodes from cluster '{self.cluster_name}' to {filepath}")

        return str(filepath)
