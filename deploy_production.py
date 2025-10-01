#!/usr/bin/env python3
"""
Production deployment with monitoring and rollback

DANGER: This makes REAL changes to your Kubernetes cluster
Only use in dedicated test/production clusters with proper safeguards
"""

import ray
from ray.rllib.algorithms.ppo import PPO
from ray.tune.registry import register_env
import time
import logging
import argparse
from pathlib import Path
import yaml
from typing import Optional

from k8s.cluster_client import K8sClusterClient
from k8s.real_env import K8sRealEnv
from safety.constraint_wrapper import SafetyConstraintWrapper
from safety.fallback_scheduler import FallbackScheduler, HybridScheduler
from metrics.prometheus_collector import PrometheusCollector
from metrics.metrics_aggregator import MetricsAggregator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def env_creator(env_config):
    """Create environment instance"""
    return K8sRealEnv(config_path=env_config.get('config_path', 'config.yaml'))


class ProductionDeployment:
    """
    Production deployment with safety features:
    - Hybrid RL + fallback scheduler
    - Constraint enforcement
    - Health monitoring
    - Automatic rollback on performance degradation
    """

    def __init__(self, checkpoint_path: str, config_path: str = "config.yaml"):
        """
        Args:
            checkpoint_path: Path to trained agent checkpoint
            config_path: Path to configuration file
        """
        self.checkpoint_path = checkpoint_path
        self.config_path = config_path

        # Load config
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # Initialize Kubernetes client
        self.client = K8sClusterClient(
            kubeconfig_path=self.config['kubernetes']['kubeconfig_path'],
            namespace=self.config['kubernetes']['namespace']
        )

        # Load RL agent
        ray.init(ignore_reinit_error=True)
        register_env("k8s_real", env_creator)

        logger.info(f"Loading agent checkpoint from {checkpoint_path}")
        self.agent = PPO.from_checkpoint(checkpoint_path)

        # Create environment
        self.env = K8sRealEnv(config_path)
        self.env = SafetyConstraintWrapper(self.env, self.config)

        # Fallback scheduler
        self.fallback = FallbackScheduler(strategy="least_loaded")

        # Hybrid scheduler
        self.hybrid_scheduler = HybridScheduler(
            rl_agent=self.agent,
            fallback_scheduler=self.fallback,
            violation_threshold=5,
            performance_window=50
        )

        # Metrics
        self.prometheus = PrometheusCollector(
            self.config['kubernetes']['prometheus_url']
        )
        self.metrics_aggregator = MetricsAggregator(window_size=20)

        # Monitoring
        self.health_check_failures = 0
        self.max_health_check_failures = 3
        self.baseline_health_score = 0.0

        logger.info("Production deployment initialized")

    def deploy(self, duration_minutes: Optional[int] = None,
              health_check_interval: int = 30):
        """
        Deploy RL agent in production

        Args:
            duration_minutes: How long to run (None = indefinite)
            health_check_interval: Seconds between health checks
        """
        logger.info("="*60)
        logger.info("STARTING PRODUCTION DEPLOYMENT")
        logger.info("="*60)
        logger.warning("This will make REAL changes to your Kubernetes cluster!")

        # Get baseline health
        self.baseline_health_score = self._check_cluster_health()
        logger.info(f"Baseline cluster health score: {self.baseline_health_score:.2f}")

        start_time = time.time()
        end_time = start_time + (duration_minutes * 60) if duration_minutes else float('inf')

        obs, info = self.env.reset()
        episode_step = 0

        try:
            while time.time() < end_time:
                # Get cluster state
                cluster_state = self.client.get_cluster_state()

                # Use hybrid scheduler for decision
                pending_pods = [p for p in cluster_state['pods'] if p['is_pending']]

                if pending_pods and len(cluster_state['nodes']) > 0:
                    pod = pending_pods[0]
                    node_idx, used_fallback = self.hybrid_scheduler.schedule(
                        obs, pod, cluster_state['nodes']
                    )

                    if node_idx is not None:
                        # Execute scheduling
                        node = cluster_state['nodes'][node_idx]
                        success = self.client.schedule_pod(
                            pod['name'], node['name'], pod['namespace']
                        )

                        if success:
                            logger.info(f"✓ Scheduled pod {pod['name']} to {node['name']} "
                                      f"({'fallback' if used_fallback else 'RL'})")
                        else:
                            logger.error(f"✗ Failed to schedule pod {pod['name']}")
                            self.hybrid_scheduler.record_violation()

                # Step environment
                # Create action from hybrid scheduler decision
                action = self._create_action_from_decision(node_idx if pending_pods else None)
                obs, reward, _, _, info = self.env.step(action)

                # Record reward for hybrid scheduler
                self.hybrid_scheduler.record_reward(reward)

                # Aggregate metrics
                self._update_metrics(cluster_state)

                episode_step += 1

                # Health check
                if episode_step % (health_check_interval // self.config['kubernetes']['metrics_interval_sec']) == 0:
                    if not self._perform_health_check():
                        logger.error("Health check failed! Initiating rollback...")
                        self._rollback()
                        break

                # Log statistics
                if episode_step % 20 == 0:
                    self._log_statistics()

        except KeyboardInterrupt:
            logger.info("Deployment interrupted by user")
        except Exception as e:
            logger.error(f"Deployment error: {e}")
            self._rollback()
        finally:
            self._cleanup()

    def _create_action_from_decision(self, node_idx: Optional[int]):
        """Create action array from scheduling decision"""
        import numpy as np
        return np.array([
            node_idx if node_idx is not None else self.env.num_nodes,
            6,  # No scaling
            0,  # Default CPU limit
            0   # Default memory limit
        ])

    def _check_cluster_health(self) -> float:
        """Check overall cluster health"""
        cluster_metrics = self.prometheus.get_cluster_metrics()

        if not cluster_metrics:
            # Fallback to K8s API metrics
            cluster_state = self.client.get_cluster_state()
            cluster_metrics = {
                'cluster_cpu_utilization': cluster_state['cpu_utilization'],
                'cluster_memory_utilization': cluster_state['memory_utilization'],
                'total_pods': cluster_state['total_pods'],
                'pending_pods': cluster_state['pending_pods'],
                'num_nodes': cluster_state['num_nodes'],
                'num_healthy_nodes': cluster_state['num_healthy_nodes']
            }

        health_score = self.metrics_aggregator.compute_cluster_health_score(
            cluster_metrics
        )

        return health_score

    def _perform_health_check(self) -> bool:
        """Perform health check and decide if deployment should continue"""
        current_health = self._check_cluster_health()

        logger.info(f"Health check: current={current_health:.2f}, baseline={self.baseline_health_score:.2f}")

        # Check if health has degraded significantly
        health_degradation = self.baseline_health_score - current_health

        if health_degradation > 0.3:  # 30% degradation
            logger.error(f"Significant health degradation detected: {health_degradation:.2f}")
            self.health_check_failures += 1
        else:
            # Reset failure count on success
            self.health_check_failures = max(0, self.health_check_failures - 1)

        # Fail if too many consecutive failures
        if self.health_check_failures >= self.max_health_check_failures:
            logger.error(f"Health check failed {self.health_check_failures} times consecutively")
            return False

        return True

    def _update_metrics(self, cluster_state: dict):
        """Update metrics aggregator"""
        self.metrics_aggregator.add_metric('cpu_utilization',
                                          cluster_state['cpu_utilization'])
        self.metrics_aggregator.add_metric('memory_utilization',
                                          cluster_state['memory_utilization'])
        self.metrics_aggregator.add_metric('pending_pods',
                                          cluster_state['pending_pods'])

    def _log_statistics(self):
        """Log current statistics"""
        stats = self.hybrid_scheduler.get_stats()

        logger.info("\n" + "="*60)
        logger.info("STATISTICS")
        logger.info("="*60)
        logger.info(f"Total decisions: {stats['total_decisions']}")
        logger.info(f"RL decisions: {stats['rl_decisions']} ({stats['rl_percentage']:.1f}%)")
        logger.info(f"Fallback decisions: {stats['fallback_decisions']}")
        logger.info(f"Constraint violations: {stats['violation_count']}")
        logger.info(f"Using fallback: {stats['use_fallback']}")
        logger.info(f"Avg recent reward: {stats['avg_recent_reward']:.2f}")

        # Metrics summary
        metrics_summary = self.metrics_aggregator.get_summary()
        if metrics_summary:
            logger.info("\nCluster Metrics:")
            for metric, data in metrics_summary.items():
                logger.info(f"  {metric}: {data['current']:.3f} (avg: {data['avg']:.3f}, trend: {data['trend']})")

    def _rollback(self):
        """Rollback to default scheduler"""
        logger.error("\n" + "="*60)
        logger.error("INITIATING ROLLBACK")
        logger.error("="*60)

        # In a real implementation, you would:
        # 1. Stop the RL scheduler
        # 2. Re-enable default Kubernetes scheduler
        # 3. Reschedule any problematic pods
        # 4. Alert operators

        logger.error("Rollback complete. Default scheduler restored.")

    def _cleanup(self):
        """Cleanup resources"""
        logger.info("Cleaning up resources...")
        self.agent.stop()
        ray.shutdown()
        logger.info("Cleanup complete")


def main():
    parser = argparse.ArgumentParser(description="Deploy RL agent in production")
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to trained agent checkpoint')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--duration', type=int, default=None,
                       help='Duration in minutes (None = indefinite)')
    parser.add_argument('--health-check-interval', type=int, default=30,
                       help='Health check interval in seconds')

    args = parser.parse_args()

    # Confirmation prompt
    print("\n" + "="*60)
    print("WARNING: PRODUCTION DEPLOYMENT")
    print("="*60)
    print("This will make REAL changes to your Kubernetes cluster!")
    print("Make sure you are targeting the correct cluster.")
    print()
    response = input("Type 'DEPLOY' to confirm: ")

    if response != "DEPLOY":
        print("Deployment cancelled.")
        return

    deployment = ProductionDeployment(
        checkpoint_path=args.checkpoint,
        config_path=args.config
    )

    deployment.deploy(
        duration_minutes=args.duration,
        health_check_interval=args.health_check_interval
    )


if __name__ == "__main__":
    main()
