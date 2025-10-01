#!/usr/bin/env python3
"""
Shadow mode deployment

Runs RL agent alongside default K8s scheduler without making actual changes.
Compares decisions and tracks performance.
"""

import ray
from ray.rllib.algorithms.ppo import PPO
from ray.tune.registry import register_env
import time
import logging
import argparse
from pathlib import Path
import yaml

from k8s.cluster_client import K8sClusterClient
from k8s.real_env import K8sRealEnv
from safety.constraint_wrapper import SafetyConstraintWrapper
from safety.fallback_scheduler import FallbackScheduler, HybridScheduler
from metrics.prometheus_collector import PrometheusCollector
from data.trace_collector import K8sClusterTraceCollector

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def env_creator(env_config):
    """Create environment instance"""
    return K8sRealEnv(config_path=env_config.get('config_path', 'config.yaml'))


class ShadowModeRunner:
    """
    Runs RL agent in shadow mode

    - Observes cluster state
    - Computes what action RL agent would take
    - Observes what default scheduler actually does
    - Compares and logs differences
    - Does NOT make actual changes
    """

    def __init__(self, checkpoint_path: str, config_path: str = "config.yaml",
                 log_dir: str = "./logs/shadow"):
        """
        Args:
            checkpoint_path: Path to trained agent checkpoint
            config_path: Path to configuration file
            log_dir: Directory for shadow mode logs
        """
        self.checkpoint_path = checkpoint_path
        self.config_path = config_path
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # Initialize components
        self.client = K8sClusterClient(
            kubeconfig_path=self.config['kubernetes']['kubeconfig_path'],
            namespace=self.config['kubernetes']['namespace']
        )

        # Load RL agent
        ray.init(ignore_reinit_error=True)
        register_env("k8s_real", env_creator)

        logger.info(f"Loading agent checkpoint from {checkpoint_path}")
        self.agent = PPO.from_checkpoint(checkpoint_path)

        # Initialize environment (for observations only)
        self.env = K8sRealEnv(config_path)

        # Wrap with safety constraints (still check violations in shadow mode)
        self.env = SafetyConstraintWrapper(self.env, self.config)

        # Prometheus metrics
        self.prometheus = PrometheusCollector(
            self.config['kubernetes']['prometheus_url']
        )

        # Trace collector
        self.trace_collector = K8sClusterTraceCollector(
            output_dir=str(self.log_dir),
            cluster_name="shadow"
        )

        # Statistics
        self.decisions_compared = 0
        self.decisions_matched = 0
        self.decisions_differed = 0
        self.constraint_violations = 0

        logger.info("Shadow mode runner initialized")

    def run(self, duration_minutes: int = 60, interval_seconds: int = 15):
        """
        Run shadow mode for specified duration

        Args:
            duration_minutes: How long to run shadow mode
            interval_seconds: Interval between observations
        """
        logger.info(f"Starting shadow mode for {duration_minutes} minutes")
        logger.info(f"Observation interval: {interval_seconds} seconds")

        start_time = time.time()
        end_time = start_time + (duration_minutes * 60)

        obs, info = self.env.reset()

        while time.time() < end_time:
            # Get current cluster state
            cluster_state = self.client.get_cluster_state()

            # Get RL agent's decision
            rl_action = self.agent.compute_single_action(obs, explore=False)

            # Parse RL action
            rl_schedule_node = int(rl_action[0])
            rl_scale_action = int(rl_action[1])

            # Log what RL would do
            logger.info(f"\n=== Shadow Decision at t={self.decisions_compared} ===")
            logger.info(f"Cluster state: {cluster_state['running_pods']}/{cluster_state['total_pods']} pods running")
            logger.info(f"RL agent would schedule to node: {rl_schedule_node}")
            logger.info(f"RL agent scaling action: {rl_scale_action}")

            # Wait and observe what actually happened
            time.sleep(interval_seconds)

            # Get new cluster state
            new_cluster_state = self.client.get_cluster_state()

            # Compare (simplified - in production would track individual pod scheduling)
            self._compare_states(cluster_state, new_cluster_state, rl_action)

            # Update observation
            obs, reward, _, _, info = self.env.step(rl_action)

            # Record trace
            self.trace_collector.record_cluster_state(
                cluster_state['nodes'],
                cluster_state['pods'],
                {
                    'rl_action': rl_action.tolist(),
                    'cpu_utilization': cluster_state['cpu_utilization'],
                    'memory_utilization': cluster_state['memory_utilization']
                }
            )

            # Check for safety violations
            if info.get('safety_violation', False):
                self.constraint_violations += 1
                logger.warning(f"Safety violation detected: {info.get('violation_reason')}")

            self.decisions_compared += 1

            # Print progress
            if self.decisions_compared % 10 == 0:
                self._print_statistics()

        logger.info("\n=== Shadow Mode Complete ===")
        self._print_statistics()
        self._save_results()

    def _compare_states(self, old_state: dict, new_state: dict, rl_action):
        """Compare cluster states and RL action"""
        # Simplified comparison - check if pending pods changed
        old_pending = old_state['pending_pods']
        new_pending = new_state['pending_pods']

        if old_pending > 0 and new_pending < old_pending:
            # Default scheduler scheduled some pods
            rl_schedule_node = int(rl_action[0])

            if rl_schedule_node < self.env.num_nodes:
                # RL would also schedule
                self.decisions_matched += 1
                logger.info("✓ RL agent agrees with default scheduler")
            else:
                # RL would NOT schedule
                self.decisions_differed += 1
                logger.warning("✗ RL agent disagrees with default scheduler")
        else:
            # No scheduling happened
            self.decisions_matched += 1

    def _print_statistics(self):
        """Print current statistics"""
        match_rate = (self.decisions_matched / self.decisions_compared * 100
                     if self.decisions_compared > 0 else 0)

        logger.info(f"\n--- Shadow Mode Statistics ---")
        logger.info(f"Decisions compared: {self.decisions_compared}")
        logger.info(f"Matched with default scheduler: {self.decisions_matched} ({match_rate:.1f}%)")
        logger.info(f"Differed from default scheduler: {self.decisions_differed}")
        logger.info(f"Constraint violations: {self.constraint_violations}")

    def _save_results(self):
        """Save shadow mode results"""
        # Save traces
        trace_file = self.trace_collector.save_traces()
        logger.info(f"Traces saved to: {trace_file}")

        # Save statistics
        stats_file = self.log_dir / "shadow_statistics.yaml"
        with open(stats_file, 'w') as f:
            yaml.dump({
                'decisions_compared': self.decisions_compared,
                'decisions_matched': self.decisions_matched,
                'decisions_differed': self.decisions_differed,
                'match_rate': self.decisions_matched / self.decisions_compared if self.decisions_compared > 0 else 0,
                'constraint_violations': self.constraint_violations
            }, f)

        logger.info(f"Statistics saved to: {stats_file}")

    def cleanup(self):
        """Cleanup resources"""
        self.agent.stop()
        ray.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Run RL agent in shadow mode")
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to trained agent checkpoint')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--duration', type=int, default=60,
                       help='Duration in minutes')
    parser.add_argument('--interval', type=int, default=15,
                       help='Observation interval in seconds')
    parser.add_argument('--log-dir', type=str, default='./logs/shadow',
                       help='Directory for logs')

    args = parser.parse_args()

    runner = ShadowModeRunner(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        log_dir=args.log_dir
    )

    try:
        runner.run(duration_minutes=args.duration, interval_seconds=args.interval)
    except KeyboardInterrupt:
        logger.info("Shadow mode interrupted by user")
    finally:
        runner.cleanup()


if __name__ == "__main__":
    main()
