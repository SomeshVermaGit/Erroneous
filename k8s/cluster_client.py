from kubernetes import client, config
from kubernetes.client.rest import ApiException
from typing import List, Dict, Optional, Tuple
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class K8sClusterClient:
    """Wrapper for Kubernetes Python client with safe operations"""

    def __init__(self, kubeconfig_path: Optional[str] = None, namespace: str = "default"):
        """
        Initialize Kubernetes client

        Args:
            kubeconfig_path: Path to kubeconfig file (None for in-cluster config)
            namespace: Default namespace to operate in
        """
        self.namespace = namespace

        try:
            if kubeconfig_path:
                config.load_kube_config(config_file=kubeconfig_path)
            else:
                # Try in-cluster config first, fall back to default kubeconfig
                try:
                    config.load_incluster_config()
                except:
                    config.load_kube_config()

            self.v1 = client.CoreV1Api()
            self.apps_v1 = client.AppsV1Api()
            self.batch_v1 = client.BatchV1Api()

            logger.info(f"Successfully connected to Kubernetes cluster")
            logger.info(f"Default namespace: {self.namespace}")

        except Exception as e:
            logger.error(f"Failed to initialize Kubernetes client: {e}")
            raise

    def get_nodes(self) -> List[Dict]:
        """Get all nodes in the cluster"""
        try:
            nodes = self.v1.list_node()
            node_data = []

            for node in nodes.items:
                # Extract node information
                node_info = {
                    'name': node.metadata.name,
                    'uid': node.metadata.uid,
                    'cpu_capacity': self._parse_resource(node.status.capacity.get('cpu', '0')),
                    'memory_capacity': self._parse_memory(node.status.capacity.get('memory', '0')),
                    'cpu_allocatable': self._parse_resource(node.status.allocatable.get('cpu', '0')),
                    'memory_allocatable': self._parse_memory(node.status.allocatable.get('memory', '0')),
                    'conditions': {c.type: c.status for c in node.status.conditions},
                    'is_ready': any(c.type == 'Ready' and c.status == 'True'
                                  for c in node.status.conditions),
                    'labels': node.metadata.labels or {},
                    'taints': node.spec.taints or []
                }
                node_data.append(node_info)

            return node_data

        except ApiException as e:
            logger.error(f"Failed to get nodes: {e}")
            return []

    def get_pods(self, namespace: Optional[str] = None) -> List[Dict]:
        """Get all pods in namespace"""
        ns = namespace or self.namespace

        try:
            pods = self.v1.list_namespaced_pod(ns)
            pod_data = []

            for pod in pods.items:
                # Calculate resource requests
                cpu_request = 0.0
                memory_request = 0.0

                for container in pod.spec.containers:
                    if container.resources and container.resources.requests:
                        cpu_request += self._parse_resource(
                            container.resources.requests.get('cpu', '0'))
                        memory_request += self._parse_memory(
                            container.resources.requests.get('memory', '0'))

                pod_info = {
                    'name': pod.metadata.name,
                    'uid': pod.metadata.uid,
                    'namespace': pod.metadata.namespace,
                    'node_name': pod.spec.node_name,
                    'phase': pod.status.phase,
                    'is_pending': pod.status.phase == 'Pending',
                    'is_running': pod.status.phase == 'Running',
                    'cpu_request': cpu_request,
                    'memory_request': memory_request,
                    'qos_class': pod.status.qos_class,
                    'labels': pod.metadata.labels or {},
                    'creation_timestamp': pod.metadata.creation_timestamp,
                    'conditions': {c.type: c.status for c in (pod.status.conditions or [])},
                }
                pod_data.append(pod_info)

            return pod_data

        except ApiException as e:
            logger.error(f"Failed to get pods: {e}")
            return []

    def schedule_pod(self, pod_name: str, node_name: str,
                    namespace: Optional[str] = None) -> bool:
        """
        Schedule a pending pod to a specific node via binding

        WARNING: This bypasses the default scheduler. Use with caution.
        """
        ns = namespace or self.namespace

        try:
            # Create binding
            binding = client.V1Binding(
                api_version="v1",
                kind="Binding",
                metadata=client.V1ObjectMeta(name=pod_name),
                target=client.V1ObjectReference(
                    api_version="v1",
                    kind="Node",
                    name=node_name
                )
            )

            self.v1.create_namespaced_pod_binding(pod_name, ns, binding)
            logger.info(f"Successfully scheduled pod {pod_name} to node {node_name}")
            return True

        except ApiException as e:
            logger.error(f"Failed to schedule pod {pod_name} to node {node_name}: {e}")
            return False

    def scale_deployment(self, deployment_name: str, replicas: int,
                        namespace: Optional[str] = None) -> bool:
        """Scale a deployment to specified number of replicas"""
        ns = namespace or self.namespace

        try:
            # Get current deployment
            deployment = self.apps_v1.read_namespaced_deployment(deployment_name, ns)

            # Update replicas
            deployment.spec.replicas = replicas

            # Patch deployment
            self.apps_v1.patch_namespaced_deployment(
                deployment_name, ns, deployment
            )

            logger.info(f"Scaled deployment {deployment_name} to {replicas} replicas")
            return True

        except ApiException as e:
            logger.error(f"Failed to scale deployment {deployment_name}: {e}")
            return False

    def update_pod_resources(self, pod_name: str, cpu_limit: str, memory_limit: str,
                            namespace: Optional[str] = None) -> bool:
        """
        Update pod resource limits

        Note: This requires pod restart in most cases
        """
        ns = namespace or self.namespace

        try:
            pod = self.v1.read_namespaced_pod(pod_name, ns)

            # Update container resources
            for container in pod.spec.containers:
                if not container.resources:
                    container.resources = client.V1ResourceRequirements()

                container.resources.limits = {
                    'cpu': cpu_limit,
                    'memory': memory_limit
                }

            # Patch pod (requires restart)
            self.v1.patch_namespaced_pod(pod_name, ns, pod)

            logger.info(f"Updated resources for pod {pod_name}")
            return True

        except ApiException as e:
            logger.error(f"Failed to update pod resources: {e}")
            return False

    def delete_pod(self, pod_name: str, namespace: Optional[str] = None) -> bool:
        """Delete a pod"""
        ns = namespace or self.namespace

        try:
            self.v1.delete_namespaced_pod(pod_name, ns)
            logger.info(f"Deleted pod {pod_name}")
            return True

        except ApiException as e:
            logger.error(f"Failed to delete pod {pod_name}: {e}")
            return False

    def get_cluster_state(self) -> Dict:
        """Get comprehensive cluster state"""
        nodes = self.get_nodes()
        pods = self.get_pods()

        # Calculate cluster-wide metrics
        total_cpu_capacity = sum(n['cpu_capacity'] for n in nodes)
        total_memory_capacity = sum(n['memory_capacity'] for n in nodes)

        total_cpu_requested = sum(p['cpu_request'] for p in pods if not p['is_pending'])
        total_memory_requested = sum(p['memory_request'] for p in pods if not p['is_pending'])

        return {
            'nodes': nodes,
            'pods': pods,
            'num_nodes': len(nodes),
            'num_healthy_nodes': sum(n['is_ready'] for n in nodes),
            'total_pods': len(pods),
            'pending_pods': sum(p['is_pending'] for p in pods),
            'running_pods': sum(p['is_running'] for p in pods),
            'total_cpu_capacity': total_cpu_capacity,
            'total_memory_capacity': total_memory_capacity,
            'total_cpu_requested': total_cpu_requested,
            'total_memory_requested': total_memory_requested,
            'cpu_utilization': total_cpu_requested / total_cpu_capacity if total_cpu_capacity > 0 else 0,
            'memory_utilization': total_memory_requested / total_memory_capacity if total_memory_capacity > 0 else 0
        }

    @staticmethod
    def _parse_resource(resource_str: str) -> float:
        """Parse CPU resource string (e.g., '2', '500m')"""
        if not resource_str:
            return 0.0

        resource_str = str(resource_str).strip()

        if resource_str.endswith('m'):
            # Millicores
            return float(resource_str[:-1]) / 1000.0
        else:
            return float(resource_str)

    @staticmethod
    def _parse_memory(memory_str: str) -> float:
        """Parse memory string to GB (e.g., '2Gi', '512Mi')"""
        if not memory_str:
            return 0.0

        memory_str = str(memory_str).strip()

        units = {
            'Ki': 1024 ** 1,
            'Mi': 1024 ** 2,
            'Gi': 1024 ** 3,
            'Ti': 1024 ** 4,
            'K': 1000 ** 1,
            'M': 1000 ** 2,
            'G': 1000 ** 3,
            'T': 1000 ** 4
        }

        for unit, multiplier in units.items():
            if memory_str.endswith(unit):
                value = float(memory_str[:-len(unit)])
                return (value * multiplier) / (1024 ** 3)  # Convert to GB

        # Assume bytes
        return float(memory_str) / (1024 ** 3)

    def health_check(self) -> bool:
        """Check if cluster is accessible"""
        try:
            self.v1.get_api_resources()
            return True
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False
