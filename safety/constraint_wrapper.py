import gymnasium as gym
import numpy as np
from typing import Dict, Any, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class SafetyConstraintWrapper(gym.Wrapper):
    """
    Gymnasium wrapper that enforces safety constraints on actions

    Implements Constrained MDP approach:
    - Monitors resource utilization limits
    - Blocks unsafe actions
    - Falls back to safe defaults when constraints violated
    """

    def __init__(self, env: gym.Env, config: Dict[str, Any]):
        super().__init__(env)

        self.safety_config = config.get('safety', {})
        self.enable_constraints = self.safety_config.get('enable_constraints', True)

        # Constraint thresholds
        self.max_cpu_util = self.safety_config.get('max_cpu_utilization', 0.95)
        self.max_memory_util = self.safety_config.get('max_memory_utilization', 0.90)
        self.min_available_nodes = self.safety_config.get('min_available_nodes', 2)

        # Fallback behavior
        self.fallback_enabled = self.safety_config.get('fallback_to_default_scheduler', True)

        # Tracking
        self.constraint_violations = 0
        self.actions_blocked = 0
        self.fallback_activations = 0

        logger.info(f"SafetyConstraintWrapper initialized with constraints:")
        logger.info(f"  Max CPU util: {self.max_cpu_util:.2%}")
        logger.info(f"  Max Memory util: {self.max_memory_util:.2%}")
        logger.info(f"  Min available nodes: {self.min_available_nodes}")

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute action with safety checks

        If action violates constraints:
        1. Block the action
        2. Apply safe default action
        3. Add penalty to reward
        """
        original_action = action.copy()

        # Check if action is safe
        is_safe, violation_reason = self._check_action_safety(action)

        if not is_safe:
            logger.warning(f"Action blocked due to: {violation_reason}")
            self.actions_blocked += 1
            self.constraint_violations += 1

            # Replace with safe default action
            action = self._get_safe_default_action()

            if self.fallback_enabled:
                self.fallback_activations += 1
                logger.info("Activated fallback to safe action")

        # Execute action
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Add safety penalty if action was blocked
        if not is_safe:
            safety_penalty = -50.0  # Large penalty for constraint violation
            reward += safety_penalty
            info['safety_violation'] = True
            info['violation_reason'] = violation_reason
            info['action_blocked'] = True
        else:
            info['safety_violation'] = False
            info['action_blocked'] = False

        # Add safety metrics to info
        info['constraint_violations'] = self.constraint_violations
        info['actions_blocked'] = self.actions_blocked
        info['fallback_activations'] = self.fallback_activations

        return obs, reward, terminated, truncated, info

    def _check_action_safety(self, action: np.ndarray) -> Tuple[bool, Optional[str]]:
        """
        Check if action satisfies safety constraints

        Returns:
            (is_safe, violation_reason)
        """
        if not self.enable_constraints:
            return True, None

        # Get current environment state
        try:
            current_info = self.env._get_info() if hasattr(self.env, '_get_info') else {}
        except:
            # If we can't get info, allow action (fail-open for availability)
            return True, None

        # Check 1: CPU utilization constraint
        current_cpu_util = current_info.get('avg_cpu_utilization', 0)
        if current_cpu_util > self.max_cpu_util:
            # Block actions that would add more load
            schedule_action = int(action[0])
            scale_action = int(action[1])

            # Block scheduling or scaling up
            if schedule_action < self.env.num_nodes or scale_action < 6:
                return False, f"CPU utilization too high: {current_cpu_util:.2%} > {self.max_cpu_util:.2%}"

        # Check 2: Memory utilization constraint
        current_mem_util = current_info.get('avg_memory_utilization', 0)
        if current_mem_util > self.max_memory_util:
            schedule_action = int(action[0])
            scale_action = int(action[1])

            if schedule_action < self.env.num_nodes or scale_action < 6:
                return False, f"Memory utilization too high: {current_mem_util:.2%} > {self.max_memory_util:.2%}"

        # Check 3: Minimum healthy nodes
        healthy_nodes = current_info.get('healthy_nodes', self.env.num_nodes)
        if healthy_nodes < self.min_available_nodes:
            # Block aggressive actions
            scale_action = int(action[1])
            if scale_action >= 6:  # Scaling down
                return False, f"Too few healthy nodes: {healthy_nodes} < {self.min_available_nodes}"

        # Check 4: Rate limiting (prevent too many rapid changes)
        # This would require tracking action history

        return True, None

    def _get_safe_default_action(self) -> np.ndarray:
        """
        Return a safe default action (no-op)

        Action format: [scheduling, scaling, cpu_limit, memory_limit]
        No-ops: [num_nodes, 6 (no scale), 0, 0]
        """
        return np.array([
            self.env.num_nodes,  # No scheduling
            6,                   # No scaling (middle value)
            0,                   # Default CPU limit
            0                    # Default memory limit
        ])

    def reset(self, **kwargs):
        """Reset wrapper and environment"""
        self.constraint_violations = 0
        self.actions_blocked = 0
        self.fallback_activations = 0
        return self.env.reset(**kwargs)


class ResourceBudgetConstraint(gym.Wrapper):
    """
    Enforces a resource budget constraint

    Limits total resources that can be allocated over an episode
    Useful for cost-constrained scenarios
    """

    def __init__(self, env: gym.Env, cpu_budget: float, memory_budget: float):
        super().__init__(env)
        self.total_cpu_budget = cpu_budget
        self.total_memory_budget = memory_budget
        self.cpu_spent = 0.0
        self.memory_spent = 0.0

    def step(self, action: np.ndarray):
        """Track resource usage and enforce budget"""
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Estimate resource cost of action
        # (Simplified - would need actual resource tracking)
        schedule_action = int(action[0])
        if schedule_action < self.env.num_nodes:
            # Scheduled a pod - add to budget
            self.cpu_spent += 1.0
            self.memory_spent += 2.0

        # Check budget constraints
        cpu_exceeded = self.cpu_spent > self.total_cpu_budget
        memory_exceeded = self.memory_spent > self.total_memory_budget

        if cpu_exceeded or memory_exceeded:
            # Apply penalty
            budget_penalty = -100.0
            reward += budget_penalty
            info['budget_exceeded'] = True
            info['cpu_budget_exceeded'] = cpu_exceeded
            info['memory_budget_exceeded'] = memory_exceeded

        info['cpu_spent'] = self.cpu_spent
        info['memory_spent'] = self.memory_spent
        info['cpu_budget_remaining'] = self.total_cpu_budget - self.cpu_spent
        info['memory_budget_remaining'] = self.total_memory_budget - self.memory_spent

        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        """Reset budget counters"""
        self.cpu_spent = 0.0
        self.memory_spent = 0.0
        return self.env.reset(**kwargs)


class ActionMaskingWrapper(gym.Wrapper):
    """
    Provides action masking to prevent invalid actions

    Compatible with algorithms that support action masking (e.g., Maskable PPO)
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)

    def step(self, action: np.ndarray):
        """Execute action with masking awareness"""
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Add action mask to observation
        action_mask = self._get_action_mask()
        info['action_mask'] = action_mask

        return obs, reward, terminated, truncated, info

    def _get_action_mask(self) -> np.ndarray:
        """
        Generate binary mask for valid actions

        Returns array of shape (action_space_size,) with 1 for valid, 0 for invalid
        """
        # Get current state
        try:
            info = self.env._get_info() if hasattr(self.env, '_get_info') else {}
        except:
            # If can't get info, allow all actions
            return np.ones(self.action_space.nvec.sum(), dtype=np.float32)

        # Create mask for each action dimension
        masks = []

        # Scheduling mask: can only schedule to healthy nodes
        healthy_nodes = info.get('healthy_nodes', self.env.num_nodes)
        schedule_mask = np.ones(self.env.num_nodes + 1, dtype=np.float32)
        # (Would need actual node health info to mask properly)

        masks.append(schedule_mask)

        # Scaling mask: all options valid (simplified)
        scale_mask = np.ones(13, dtype=np.float32)
        masks.append(scale_mask)

        # Resource limit masks: all valid
        cpu_mask = np.ones(4, dtype=np.float32)
        memory_mask = np.ones(4, dtype=np.float32)
        masks.append(cpu_mask)
        masks.append(memory_mask)

        return np.concatenate(masks)

    def reset(self, **kwargs):
        """Reset and provide initial action mask"""
        obs, info = self.env.reset(**kwargs)
        info['action_mask'] = self._get_action_mask()
        return obs, info
