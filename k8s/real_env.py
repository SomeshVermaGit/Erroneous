import gymnasium as gym
import numpy as np
from gymnasium import spaces
from typing import Dict, Optional
import time
import logging

from k8s.cluster_client import K8sClusterClient

logger = logging.getLogger(__name__)


class K8sRealEnv(gym.Env):
    """
    Gymnasium environment for REAL Kubernetes cluster

    WARNING: This operates on a real cluster. Use with extreme caution.
    Recommended to use in a dedicated test cluster or shadow mode.
    """

    metadata = {'render_modes': ['human']}

    def __init__(self, config_path: str = "config.yaml", kubeconfig_path: Optional[str] = None):
        super().__init__()

        import yaml
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        k8s_config = self.config['kubernetes']
        self.namespace = k8s_config['namespace']
        self.metrics_interval = k8s_config['metrics_interval_sec']

        # Initialize Kubernetes client
        self.client = K8sClusterClient(
            kubeconfig_path=kubeconfig_path or k8s_config['kubeconfig_path'],
            namespace=self.namespace
        )

        # Verify connection
        if not self.client.health_check():
            raise RuntimeError("Failed to connect to Kubernetes cluster")

        # Get initial cluster info
        initial_state = self.client.get_cluster_state()
        self.num_nodes = initial_state['num_nodes']

        logger.info(f"Connected to real K8s cluster: {self.num_nodes} nodes")

        # Define action/observation spaces (same as simulation)
        action_config = self.config['action_space']
        self.action_space = spaces.MultiDiscrete([
            self.num_nodes + 1,
            13,
            4,
            4
        ])

        obs_window = self.config['state_space']['observation_window']
        obs_dim = 12
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(obs_dim * obs_window,),
            dtype=np.float32
        )

        self.observation_window = obs_window
        self.observation_history = []
        self.timestep = 0
        self.start_time = time.time()

        # Metrics tracking
        self.initial_pending_pods = 0
        self.actions_taken = 0
        self.successful_schedules = 0

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        """Reset environment (get current cluster state)"""
        super().reset(seed=seed)

        self.observation_history = []
        self.timestep = 0
        self.start_time = time.time()
        self.actions_taken = 0
        self.successful_schedules = 0

        # Get initial state
        cluster_state = self.client.get_cluster_state()
        self.initial_pending_pods = cluster_state['pending_pods']

        obs = self._state_to_observation(cluster_state)
        info = self._state_to_info(cluster_state)

        return obs, info

    def step(self, action: np.ndarray):
        """
        Execute action on real cluster

        IMPORTANT: This makes actual changes to the cluster!
        """
        self.timestep += 1
        self.actions_taken += 1

        # Parse action
        schedule_action = int(action[0])
        scale_action = int(action[1])
        cpu_limit_idx = int(action[2])
        mem_limit_idx = int(action[3])

        # Get current state
        cluster_state = self.client.get_cluster_state()

        # Execute scheduling action
        if schedule_action < self.num_nodes:
            pending_pods = [p for p in cluster_state['pods'] if p['is_pending']]
            if pending_pods:
                pod = pending_pods[0]
                node = cluster_state['nodes'][schedule_action]

                # Attempt to schedule
                success = self.client.schedule_pod(pod['name'], node['name'],
                                                  pod['namespace'])
                if success:
                    self.successful_schedules += 1

        # Execute scaling action (find deployments and scale)
        if scale_action < 12 and scale_action != 6:  # Not no-op
            # This is simplified - in production you'd need to track which deployment to scale
            logger.info(f"Scaling action {scale_action} (not implemented in this version)")

        # Wait for metrics interval
        time.sleep(self.metrics_interval)

        # Get new state
        new_cluster_state = self.client.get_cluster_state()

        # Calculate reward
        reward = self._calculate_reward(cluster_state, new_cluster_state)

        # Construct observation
        obs = self._state_to_observation(new_cluster_state)
        info = self._state_to_info(new_cluster_state)
        info['actions_taken'] = self.actions_taken
        info['successful_schedules'] = self.successful_schedules

        # No natural termination in real cluster
        terminated = False
        truncated = False

        return obs, reward, terminated, truncated, info

    def _state_to_observation(self, cluster_state: Dict) -> np.ndarray:
        """Convert cluster state to observation vector"""
        obs_vector = np.array([
            cluster_state['cpu_utilization'],
            cluster_state['memory_utilization'],
            cluster_state['pending_pods'] / max(cluster_state['total_pods'], 1),
            0.0,  # Latency (requires Prometheus integration)
            np.mean([n['cpu_capacity'] for n in cluster_state['nodes']]) / 10.0,  # Normalized
            np.mean([n['memory_capacity'] for n in cluster_state['nodes']]) / 100.0,
            cluster_state['num_healthy_nodes'] / cluster_state['num_nodes'],
            cluster_state['running_pods'] / max(cluster_state['total_pods'], 1),
            0.5,  # QoS placeholder
            cluster_state['total_pods'] / 100.0,  # Normalized
            0.0,  # Throughput placeholder
            0.0   # Failures placeholder
        ], dtype=np.float32)

        # Clip to valid range
        obs_vector = np.clip(obs_vector, 0.0, 1.0)

        # Maintain observation window
        self.observation_history.append(obs_vector)
        if len(self.observation_history) > self.observation_window:
            self.observation_history.pop(0)

        while len(self.observation_history) < self.observation_window:
            self.observation_history.append(np.zeros_like(obs_vector))

        return np.concatenate(self.observation_history)

    def _calculate_reward(self, old_state: Dict, new_state: Dict) -> float:
        """Calculate reward based on state transition"""
        reward = 0.0

        # Reward for reducing pending pods
        pending_reduction = old_state['pending_pods'] - new_state['pending_pods']
        reward += pending_reduction * 10.0

        # Reward for maintaining good utilization
        target_util = self.config['reward']['target_utilization']
        util_diff = abs(new_state['cpu_utilization'] - target_util)
        reward += (1.0 - util_diff) * 5.0

        # Penalty for unhealthy nodes
        if new_state['num_healthy_nodes'] < old_state['num_healthy_nodes']:
            reward -= 50.0

        return reward

    def _state_to_info(self, cluster_state: Dict) -> Dict:
        """Convert cluster state to info dict"""
        return {
            'timestep': self.timestep,
            'elapsed_time': time.time() - self.start_time,
            'total_pods': cluster_state['total_pods'],
            'pending_pods': cluster_state['pending_pods'],
            'running_pods': cluster_state['running_pods'],
            'num_nodes': cluster_state['num_nodes'],
            'healthy_nodes': cluster_state['num_healthy_nodes'],
            'cpu_utilization': cluster_state['cpu_utilization'],
            'memory_utilization': cluster_state['memory_utilization']
        }

    def render(self):
        """Render current state"""
        cluster_state = self.client.get_cluster_state()
        info = self._state_to_info(cluster_state)

        print(f"\n=== Real Cluster State (t={self.timestep}) ===")
        print(f"Pods: {info['running_pods']}/{info['total_pods']} running, {info['pending_pods']} pending")
        print(f"Nodes: {info['healthy_nodes']}/{info['num_nodes']} healthy")
        print(f"Utilization: CPU {info['cpu_utilization']:.2%}, Memory {info['memory_utilization']:.2%}")
        print(f"Actions taken: {self.actions_taken}, Successful schedules: {self.successful_schedules}")

    def close(self):
        """Cleanup"""
        logger.info("Closing real K8s environment")
