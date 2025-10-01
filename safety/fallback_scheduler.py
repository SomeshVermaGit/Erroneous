import logging
from typing import List, Dict, Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)


class FallbackScheduler:
    """
    Fallback scheduler that uses traditional heuristics

    Used when RL agent violates constraints or fails
    Implements common scheduling strategies:
    - Best Fit: Schedule to node with least available resources that fits
    - Worst Fit: Schedule to node with most available resources
    - First Fit: Schedule to first node that fits
    - Least Loaded: Schedule to least utilized node
    """

    def __init__(self, strategy: str = "least_loaded"):
        """
        Args:
            strategy: Scheduling strategy ('best_fit', 'worst_fit', 'first_fit', 'least_loaded')
        """
        self.strategy = strategy
        self.decisions_made = 0

        valid_strategies = ['best_fit', 'worst_fit', 'first_fit', 'least_loaded']
        if strategy not in valid_strategies:
            raise ValueError(f"Invalid strategy: {strategy}. Must be one of {valid_strategies}")

        logger.info(f"FallbackScheduler initialized with strategy: {strategy}")

    def schedule_pod(self, pod: Dict, nodes: List[Dict]) -> Optional[int]:
        """
        Schedule a pod to a node using the fallback strategy

        Args:
            pod: Pod dict with 'cpu_request' and 'memory_request'
            nodes: List of node dicts with capacity and usage info

        Returns:
            Index of selected node, or None if no node fits
        """
        self.decisions_made += 1

        # Filter healthy nodes that can fit the pod
        feasible_nodes = []
        for idx, node in enumerate(nodes):
            if self._can_fit(pod, node):
                feasible_nodes.append((idx, node))

        if not feasible_nodes:
            logger.warning("No feasible nodes found for pod")
            return None

        # Apply strategy
        if self.strategy == "first_fit":
            return feasible_nodes[0][0]

        elif self.strategy == "best_fit":
            # Node with minimum remaining resources after placement
            best_node = min(feasible_nodes,
                          key=lambda x: self._remaining_resources(x[1], pod))
            return best_node[0]

        elif self.strategy == "worst_fit":
            # Node with maximum remaining resources
            worst_node = max(feasible_nodes,
                           key=lambda x: self._remaining_resources(x[1], pod))
            return worst_node[0]

        elif self.strategy == "least_loaded":
            # Node with minimum current utilization
            least_loaded = min(feasible_nodes,
                             key=lambda x: self._get_utilization(x[1]))
            return least_loaded[0]

        return None

    def scale_decision(self, current_pods: int, pending_pods: int,
                      target_utilization: float, current_utilization: float) -> int:
        """
        Make scaling decision using heuristics

        Args:
            current_pods: Current number of pods
            pending_pods: Number of pending pods
            target_utilization: Target utilization (0-1)
            current_utilization: Current utilization (0-1)

        Returns:
            Number of replicas to add (positive) or remove (negative)
        """
        # Simple heuristic-based scaling

        # Scale up if there are pending pods
        if pending_pods > 5:
            scale_amount = min(pending_pods // 2, 5)
            logger.info(f"Scaling up by {scale_amount} due to {pending_pods} pending pods")
            return scale_amount

        # Scale based on utilization
        util_diff = current_utilization - target_utilization

        if util_diff > 0.2:  # Over-utilized
            scale_amount = max(int(current_pods * 0.2), 1)
            logger.info(f"Scaling up by {scale_amount} due to high utilization: {current_utilization:.2%}")
            return scale_amount

        elif util_diff < -0.3:  # Under-utilized
            scale_amount = -max(int(current_pods * 0.1), 1)
            logger.info(f"Scaling down by {abs(scale_amount)} due to low utilization: {current_utilization:.2%}")
            return scale_amount

        # No scaling needed
        return 0

    @staticmethod
    def _can_fit(pod: Dict, node: Dict) -> bool:
        """Check if pod fits on node"""
        cpu_fits = (node.get('cpu_allocated', 0) + pod.get('cpu_request', 0)
                   <= node.get('cpu_capacity', 0))
        memory_fits = (node.get('memory_allocated', 0) + pod.get('memory_request', 0)
                      <= node.get('memory_capacity', 0))

        is_healthy = node.get('is_healthy', True)

        return cpu_fits and memory_fits and is_healthy

    @staticmethod
    def _remaining_resources(node: Dict, pod: Dict) -> float:
        """Calculate remaining resources after pod placement"""
        remaining_cpu = (node.get('cpu_capacity', 0) -
                        node.get('cpu_allocated', 0) -
                        pod.get('cpu_request', 0))

        remaining_memory = (node.get('memory_capacity', 0) -
                           node.get('memory_allocated', 0) -
                           pod.get('memory_request', 0))

        # Return combined score (normalized)
        return remaining_cpu + remaining_memory / 4.0  # Memory scaled down

    @staticmethod
    def _get_utilization(node: Dict) -> float:
        """Get node utilization (0-1)"""
        cpu_util = (node.get('cpu_usage', 0) / node.get('cpu_capacity', 1)
                   if node.get('cpu_capacity', 0) > 0 else 0)

        memory_util = (node.get('memory_usage', 0) / node.get('memory_capacity', 1)
                      if node.get('memory_capacity', 0) > 0 else 0)

        return max(cpu_util, memory_util)


class HybridScheduler:
    """
    Hybrid scheduler that uses RL agent with fallback

    Monitors agent performance and switches to fallback when:
    - Agent violates constraints repeatedly
    - Agent performance degrades
    - Cluster enters unstable state
    """

    def __init__(self, rl_agent, fallback_scheduler: FallbackScheduler,
                 violation_threshold: int = 5, performance_window: int = 100):
        """
        Args:
            rl_agent: Trained RL agent
            fallback_scheduler: Fallback scheduler instance
            violation_threshold: Number of violations before switching to fallback
            performance_window: Window size for performance tracking
        """
        self.rl_agent = rl_agent
        self.fallback = fallback_scheduler
        self.violation_threshold = violation_threshold

        self.violation_count = 0
        self.performance_window = performance_window
        self.recent_rewards = []
        self.use_fallback = False

        self.rl_decisions = 0
        self.fallback_decisions = 0

        logger.info("HybridScheduler initialized")

    def schedule(self, observation: np.ndarray, pod: Dict,
                nodes: List[Dict]) -> Tuple[int, bool]:
        """
        Make scheduling decision using RL or fallback

        Returns:
            (node_index, used_fallback)
        """
        # Check if should use fallback
        if self._should_use_fallback():
            node_idx = self.fallback.schedule_pod(pod, nodes)
            self.fallback_decisions += 1
            return node_idx, True

        # Try RL agent
        try:
            action = self.rl_agent.compute_single_action(observation, explore=False)
            schedule_action = int(action[0])

            # Validate action
            if schedule_action < len(nodes):
                self.rl_decisions += 1
                return schedule_action, False
            else:
                # Invalid action - use fallback
                logger.warning("RL agent produced invalid action, using fallback")
                self.violation_count += 1
                node_idx = self.fallback.schedule_pod(pod, nodes)
                self.fallback_decisions += 1
                return node_idx, True

        except Exception as e:
            logger.error(f"RL agent error: {e}, using fallback")
            self.violation_count += 1
            node_idx = self.fallback.schedule_pod(pod, nodes)
            self.fallback_decisions += 1
            return node_idx, True

    def record_reward(self, reward: float):
        """Record reward for performance monitoring"""
        self.recent_rewards.append(reward)
        if len(self.recent_rewards) > self.performance_window:
            self.recent_rewards.pop(0)

    def record_violation(self):
        """Record a constraint violation"""
        self.violation_count += 1
        logger.warning(f"Constraint violation recorded. Total: {self.violation_count}")

    def _should_use_fallback(self) -> bool:
        """Decide whether to use fallback scheduler"""
        # Switch to fallback if too many violations
        if self.violation_count >= self.violation_threshold:
            if not self.use_fallback:
                logger.warning(f"Switching to fallback due to {self.violation_count} violations")
                self.use_fallback = True
            return True

        # Check if performance is degrading
        if len(self.recent_rewards) >= self.performance_window:
            avg_reward = np.mean(self.recent_rewards)
            if avg_reward < -100:  # Threshold for poor performance
                if not self.use_fallback:
                    logger.warning(f"Switching to fallback due to poor performance: {avg_reward:.2f}")
                    self.use_fallback = True
                return True

        # Reset fallback if performance recovers
        if self.use_fallback and self.violation_count < self.violation_threshold // 2:
            logger.info("Performance recovered, switching back to RL agent")
            self.use_fallback = False
            self.violation_count = 0

        return self.use_fallback

    def get_stats(self) -> Dict:
        """Get scheduler statistics"""
        total_decisions = self.rl_decisions + self.fallback_decisions
        return {
            'total_decisions': total_decisions,
            'rl_decisions': self.rl_decisions,
            'fallback_decisions': self.fallback_decisions,
            'rl_percentage': self.rl_decisions / total_decisions * 100 if total_decisions > 0 else 0,
            'violation_count': self.violation_count,
            'use_fallback': self.use_fallback,
            'avg_recent_reward': np.mean(self.recent_rewards) if self.recent_rewards else 0
        }
