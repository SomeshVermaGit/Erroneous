import numpy as np
from typing import Dict, List, Deque
from collections import deque
import logging

logger = logging.getLogger(__name__)


class MetricsAggregator:
    """
    Aggregates and processes metrics for RL observations

    Features:
    - Moving averages
    - Percentile calculations
    - Trend detection
    - Anomaly detection
    """

    def __init__(self, window_size: int = 10):
        """
        Args:
            window_size: Size of sliding window for aggregation
        """
        self.window_size = window_size
        self.metric_buffers: Dict[str, Deque] = {}

        logger.info(f"MetricsAggregator initialized with window size: {window_size}")

    def add_metric(self, metric_name: str, value: float):
        """Add a metric value to the buffer"""
        if metric_name not in self.metric_buffers:
            self.metric_buffers[metric_name] = deque(maxlen=self.window_size)

        self.metric_buffers[metric_name].append(value)

    def get_moving_average(self, metric_name: str) -> float:
        """Get moving average of a metric"""
        if metric_name not in self.metric_buffers or not self.metric_buffers[metric_name]:
            return 0.0

        return np.mean(list(self.metric_buffers[metric_name]))

    def get_moving_std(self, metric_name: str) -> float:
        """Get moving standard deviation of a metric"""
        if metric_name not in self.metric_buffers or len(self.metric_buffers[metric_name]) < 2:
            return 0.0

        return np.std(list(self.metric_buffers[metric_name]))

    def get_percentile(self, metric_name: str, percentile: int = 95) -> float:
        """Get percentile value of a metric"""
        if metric_name not in self.metric_buffers or not self.metric_buffers[metric_name]:
            return 0.0

        return np.percentile(list(self.metric_buffers[metric_name]), percentile)

    def get_trend(self, metric_name: str) -> str:
        """
        Detect trend in metric (increasing, decreasing, stable)

        Returns:
            'increasing', 'decreasing', or 'stable'
        """
        if metric_name not in self.metric_buffers or len(self.metric_buffers[metric_name]) < 3:
            return 'stable'

        values = list(self.metric_buffers[metric_name])

        # Simple linear regression slope
        x = np.arange(len(values))
        y = np.array(values)

        if len(x) < 2:
            return 'stable'

        slope = np.polyfit(x, y, 1)[0]

        # Threshold for considering trend significant
        threshold = np.std(y) * 0.1

        if slope > threshold:
            return 'increasing'
        elif slope < -threshold:
            return 'decreasing'
        else:
            return 'stable'

    def detect_anomaly(self, metric_name: str, threshold: float = 2.0) -> bool:
        """
        Detect if current value is anomalous (z-score based)

        Args:
            metric_name: Name of metric
            threshold: Z-score threshold (default: 2.0 = 2 std devs)

        Returns:
            True if anomalous
        """
        if metric_name not in self.metric_buffers or len(self.metric_buffers[metric_name]) < 3:
            return False

        values = list(self.metric_buffers[metric_name])
        current = values[-1]

        mean = np.mean(values[:-1])  # Exclude current value
        std = np.std(values[:-1])

        if std == 0:
            return False

        z_score = abs((current - mean) / std)

        return z_score > threshold

    def get_rate_of_change(self, metric_name: str) -> float:
        """Get rate of change (derivative) of metric"""
        if metric_name not in self.metric_buffers or len(self.metric_buffers[metric_name]) < 2:
            return 0.0

        values = list(self.metric_buffers[metric_name])
        return values[-1] - values[-2]

    def aggregate_node_metrics(self, nodes: List[Dict]) -> Dict:
        """
        Aggregate metrics across all nodes

        Args:
            nodes: List of node dicts with metrics

        Returns:
            Dict with aggregated metrics
        """
        if not nodes:
            return {}

        cpu_utils = [n.get('cpu_utilization', 0) for n in nodes]
        mem_utils = [n.get('memory_utilization', 0) for n in nodes]

        return {
            'avg_cpu_utilization': np.mean(cpu_utils),
            'max_cpu_utilization': np.max(cpu_utils),
            'min_cpu_utilization': np.min(cpu_utils),
            'std_cpu_utilization': np.std(cpu_utils),
            'avg_memory_utilization': np.mean(mem_utils),
            'max_memory_utilization': np.max(mem_utils),
            'min_memory_utilization': np.min(mem_utils),
            'std_memory_utilization': np.std(mem_utils),
            'load_imbalance': np.std(cpu_utils),  # Higher = more imbalanced
        }

    def aggregate_pod_metrics(self, pods: List[Dict]) -> Dict:
        """
        Aggregate metrics across all pods

        Args:
            pods: List of pod dicts with metrics

        Returns:
            Dict with aggregated metrics
        """
        if not pods:
            return {}

        cpu_usages = [p.get('cpu_usage', 0) for p in pods if 'cpu_usage' in p]
        mem_usages = [p.get('memory_usage_bytes', 0) for p in pods if 'memory_usage_bytes' in p]

        return {
            'total_cpu_usage': sum(cpu_usages),
            'avg_cpu_usage': np.mean(cpu_usages) if cpu_usages else 0,
            'total_memory_usage': sum(mem_usages),
            'avg_memory_usage': np.mean(mem_usages) if mem_usages else 0,
            'num_pods': len(pods),
            'pods_with_metrics': len(cpu_usages)
        }

    def compute_cluster_health_score(self, cluster_metrics: Dict) -> float:
        """
        Compute overall cluster health score (0-1)

        Considers:
        - Resource utilization (target ~75%)
        - Pending pods (fewer is better)
        - Node health
        - Load balance

        Returns:
            Health score between 0 (unhealthy) and 1 (healthy)
        """
        score = 1.0

        # CPU utilization score (penalize both under and over utilization)
        cpu_util = cluster_metrics.get('cluster_cpu_utilization', 0.5)
        target_util = 0.75
        util_penalty = abs(cpu_util - target_util) / target_util
        score -= util_penalty * 0.3

        # Pending pods penalty
        pending_ratio = (cluster_metrics.get('pending_pods', 0) /
                        max(cluster_metrics.get('total_pods', 1), 1))
        score -= pending_ratio * 0.3

        # Node health
        healthy_ratio = (cluster_metrics.get('num_healthy_nodes', 0) /
                        max(cluster_metrics.get('num_nodes', 1), 1))
        score -= (1 - healthy_ratio) * 0.4

        # Clip to valid range
        score = max(0.0, min(1.0, score))

        return score

    def reset(self):
        """Clear all metric buffers"""
        self.metric_buffers.clear()
        logger.info("MetricsAggregator reset")

    def get_summary(self) -> Dict:
        """Get summary of all tracked metrics"""
        summary = {}

        for metric_name, buffer in self.metric_buffers.items():
            if buffer:
                summary[metric_name] = {
                    'current': buffer[-1],
                    'avg': np.mean(list(buffer)),
                    'std': np.std(list(buffer)),
                    'min': np.min(list(buffer)),
                    'max': np.max(list(buffer)),
                    'trend': self.get_trend(metric_name),
                    'anomaly': self.detect_anomaly(metric_name)
                }

        return summary
