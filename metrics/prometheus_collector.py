from prometheus_api_client import PrometheusConnect
from typing import Dict, List, Optional
from datetime import datetime, timedelta
import logging
import numpy as np

logger = logging.getLogger(__name__)


class PrometheusCollector:
    """
    Collects metrics from Prometheus for RL observations

    Provides cluster-wide and per-node/pod metrics:
    - CPU and memory utilization
    - Network throughput
    - Latency (p50, p95, p99)
    - Request rates
    - Error rates
    """

    def __init__(self, prometheus_url: str = "http://localhost:9090"):
        """
        Args:
            prometheus_url: URL of Prometheus server
        """
        self.prometheus_url = prometheus_url

        try:
            self.prom = PrometheusConnect(url=prometheus_url, disable_ssl=True)
            logger.info(f"Connected to Prometheus at {prometheus_url}")
        except Exception as e:
            logger.error(f"Failed to connect to Prometheus: {e}")
            self.prom = None

    def is_available(self) -> bool:
        """Check if Prometheus is available"""
        if not self.prom:
            return False

        try:
            self.prom.check_prometheus_connection()
            return True
        except:
            return False

    def get_node_metrics(self, node_name: str, window: str = "5m") -> Dict:
        """
        Get metrics for a specific node

        Args:
            node_name: Name of the node
            window: Time window for metrics (e.g., "5m", "1h")

        Returns:
            Dict with node metrics
        """
        if not self.prom:
            return self._default_node_metrics()

        try:
            metrics = {}

            # CPU utilization (1 - idle)
            cpu_query = f'''
            1 - avg(rate(node_cpu_seconds_total{{mode="idle", instance=~".*{node_name}.*"}}[{window}]))
            '''
            cpu_result = self.prom.custom_query(cpu_query)
            metrics['cpu_utilization'] = float(cpu_result[0]['value'][1]) if cpu_result else 0.0

            # Memory utilization
            mem_query = f'''
            1 - (node_memory_MemAvailable_bytes{{instance=~".*{node_name}.*"}} /
                 node_memory_MemTotal_bytes{{instance=~".*{node_name}.*"}})
            '''
            mem_result = self.prom.custom_query(mem_query)
            metrics['memory_utilization'] = float(mem_result[0]['value'][1]) if mem_result else 0.0

            # Network throughput (bytes/sec)
            net_query = f'''
            rate(node_network_transmit_bytes_total{{instance=~".*{node_name}.*"}}[{window}])
            '''
            net_result = self.prom.custom_query(net_query)
            metrics['network_throughput_bps'] = float(net_result[0]['value'][1]) if net_result else 0.0

            # Disk I/O
            disk_query = f'''
            rate(node_disk_written_bytes_total{{instance=~".*{node_name}.*"}}[{window}])
            '''
            disk_result = self.prom.custom_query(disk_query)
            metrics['disk_io_bps'] = float(disk_result[0]['value'][1]) if disk_result else 0.0

            return metrics

        except Exception as e:
            logger.error(f"Failed to get node metrics for {node_name}: {e}")
            return self._default_node_metrics()

    def get_pod_metrics(self, pod_name: str, namespace: str = "default",
                       window: str = "5m") -> Dict:
        """
        Get metrics for a specific pod

        Args:
            pod_name: Name of the pod
            namespace: Namespace of the pod
            window: Time window for metrics

        Returns:
            Dict with pod metrics
        """
        if not self.prom:
            return self._default_pod_metrics()

        try:
            metrics = {}

            # CPU usage (cores)
            cpu_query = f'''
            sum(rate(container_cpu_usage_seconds_total{{
                pod="{pod_name}",
                namespace="{namespace}",
                container!=""
            }}[{window}]))
            '''
            cpu_result = self.prom.custom_query(cpu_query)
            metrics['cpu_usage'] = float(cpu_result[0]['value'][1]) if cpu_result else 0.0

            # Memory usage (bytes)
            mem_query = f'''
            sum(container_memory_working_set_bytes{{
                pod="{pod_name}",
                namespace="{namespace}",
                container!=""
            }})
            '''
            mem_result = self.prom.custom_query(mem_query)
            metrics['memory_usage_bytes'] = float(mem_result[0]['value'][1]) if mem_result else 0.0

            # Network metrics
            net_rx_query = f'''
            sum(rate(container_network_receive_bytes_total{{
                pod="{pod_name}",
                namespace="{namespace}"
            }}[{window}]))
            '''
            net_rx_result = self.prom.custom_query(net_rx_query)
            metrics['network_rx_bps'] = float(net_rx_result[0]['value'][1]) if net_rx_result else 0.0

            return metrics

        except Exception as e:
            logger.error(f"Failed to get pod metrics for {pod_name}: {e}")
            return self._default_pod_metrics()

    def get_cluster_metrics(self, window: str = "5m") -> Dict:
        """
        Get cluster-wide metrics

        Returns:
            Dict with aggregated cluster metrics
        """
        if not self.prom:
            return self._default_cluster_metrics()

        try:
            metrics = {}

            # Overall cluster CPU utilization
            cluster_cpu_query = f'''
            1 - avg(rate(node_cpu_seconds_total{{mode="idle"}}[{window}]))
            '''
            cpu_result = self.prom.custom_query(cluster_cpu_query)
            metrics['cluster_cpu_utilization'] = float(cpu_result[0]['value'][1]) if cpu_result else 0.0

            # Overall cluster memory utilization
            cluster_mem_query = f'''
            1 - sum(node_memory_MemAvailable_bytes) / sum(node_memory_MemTotal_bytes)
            '''
            mem_result = self.prom.custom_query(cluster_mem_query)
            metrics['cluster_memory_utilization'] = float(mem_result[0]['value'][1]) if mem_result else 0.0

            # Pod count
            pod_count_query = 'count(kube_pod_info)'
            pod_result = self.prom.custom_query(pod_count_query)
            metrics['total_pods'] = int(pod_result[0]['value'][1]) if pod_result else 0

            # Pending pods
            pending_query = 'count(kube_pod_status_phase{phase="Pending"})'
            pending_result = self.prom.custom_query(pending_query)
            metrics['pending_pods'] = int(pending_result[0]['value'][1]) if pending_result else 0

            # Running pods
            running_query = 'count(kube_pod_status_phase{phase="Running"})'
            running_result = self.prom.custom_query(running_query)
            metrics['running_pods'] = int(running_result[0]['value'][1]) if running_result else 0

            return metrics

        except Exception as e:
            logger.error(f"Failed to get cluster metrics: {e}")
            return self._default_cluster_metrics()

    def get_application_latency(self, service_name: str, percentile: int = 95,
                               window: str = "5m") -> float:
        """
        Get application latency from service metrics

        Assumes service exposes latency histogram

        Args:
            service_name: Name of the service
            percentile: Latency percentile (50, 95, 99)
            window: Time window

        Returns:
            Latency in milliseconds
        """
        if not self.prom:
            return 0.0

        try:
            # Common histogram query for latency
            # Adjust based on your actual metric names
            query = f'''
            histogram_quantile(
                {percentile / 100},
                rate(http_request_duration_seconds_bucket{{
                    service="{service_name}"
                }}[{window}])
            ) * 1000
            '''

            result = self.prom.custom_query(query)
            latency = float(result[0]['value'][1]) if result else 0.0

            return latency

        except Exception as e:
            logger.warning(f"Failed to get latency for {service_name}: {e}")
            return 0.0

    def get_sla_violations(self, threshold_ms: float = 100, window: str = "5m") -> int:
        """
        Count SLA violations (requests exceeding latency threshold)

        Args:
            threshold_ms: SLA threshold in milliseconds
            window: Time window

        Returns:
            Number of violations
        """
        if not self.prom:
            return 0

        try:
            # This is a simplified query - adjust based on actual metrics
            query = f'''
            sum(increase(http_request_duration_seconds_bucket{{
                le="{threshold_ms / 1000}"
            }}[{window}]))
            '''

            result = self.prom.custom_query(query)
            violations = int(result[0]['value'][1]) if result else 0

            return violations

        except Exception as e:
            logger.warning(f"Failed to get SLA violations: {e}")
            return 0

    def get_metrics_range(self, query: str, start_time: datetime,
                         end_time: datetime, step: str = "15s") -> List:
        """
        Get time series data for a query

        Args:
            query: PromQL query
            start_time: Start time
            end_time: End time
            step: Step size (e.g., "15s", "1m")

        Returns:
            List of (timestamp, value) tuples
        """
        if not self.prom:
            return []

        try:
            result = self.prom.custom_query_range(
                query=query,
                start_time=start_time,
                end_time=end_time,
                step=step
            )

            if not result:
                return []

            # Extract values
            values = [(float(v[0]), float(v[1])) for v in result[0]['values']]
            return values

        except Exception as e:
            logger.error(f"Failed to get metrics range: {e}")
            return []

    @staticmethod
    def _default_node_metrics() -> Dict:
        """Return default node metrics when Prometheus unavailable"""
        return {
            'cpu_utilization': 0.5,
            'memory_utilization': 0.5,
            'network_throughput_bps': 0.0,
            'disk_io_bps': 0.0
        }

    @staticmethod
    def _default_pod_metrics() -> Dict:
        """Return default pod metrics when Prometheus unavailable"""
        return {
            'cpu_usage': 0.0,
            'memory_usage_bytes': 0.0,
            'network_rx_bps': 0.0
        }

    @staticmethod
    def _default_cluster_metrics() -> Dict:
        """Return default cluster metrics when Prometheus unavailable"""
        return {
            'cluster_cpu_utilization': 0.5,
            'cluster_memory_utilization': 0.5,
            'total_pods': 0,
            'pending_pods': 0,
            'running_pods': 0
        }
