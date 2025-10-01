#!/usr/bin/env python3
"""Evaluate trained RL agent"""

import ray
from ray.rllib.algorithms.ppo import PPO
from ray.tune.registry import register_env
import numpy as np
import argparse
from pathlib import Path

from env.k8s_sim_env import K8sSimulationEnv
from data.trace_collector import TraceCollector


def env_creator(env_config):
    """Create environment instance"""
    return K8sSimulationEnv(config_path=env_config.get('config_path', 'config.yaml'))


def evaluate_agent(checkpoint_path: str, num_episodes: int = 10,
                   config_path: str = "config.yaml", render: bool = True,
                   save_traces: bool = False):
    """Evaluate a trained agent"""

    ray.init(ignore_reinit_error=True)
    register_env("k8s_sim", env_creator)

    # Load checkpoint
    print(f"Loading checkpoint from: {checkpoint_path}")
    algo = PPO.from_checkpoint(checkpoint_path)

    # Create environment
    env = K8sSimulationEnv(config_path)

    # Trace collector (optional)
    trace_collector = TraceCollector() if save_traces else None

    # Run evaluation episodes
    episode_rewards = []
    episode_lengths = []
    episode_metrics = []

    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        episode_reward = 0
        episode_length = 0

        while not (done or truncated):
            # Get action from policy
            action = algo.compute_single_action(obs, explore=False)

            # Step environment
            next_obs, reward, done, truncated, info = env.step(action)

            episode_reward += reward
            episode_length += 1

            # Record trace
            if trace_collector:
                trace_collector.record_step(obs, action, reward, next_obs,
                                           done or truncated, info)

            # Render
            if render:
                env.render()

            obs = next_obs

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        episode_metrics.append(info)

        print(f"\n=== Episode {episode + 1}/{num_episodes} Complete ===")
        print(f"Total reward: {episode_reward:.2f}")
        print(f"Episode length: {episode_length}")
        print(f"Final metrics: {info}")

    # Calculate statistics
    print("\n" + "="*60)
    print("EVALUATION SUMMARY")
    print("="*60)
    print(f"Episodes: {num_episodes}")
    print(f"\nReward Statistics:")
    print(f"  Mean: {np.mean(episode_rewards):.2f}")
    print(f"  Std: {np.std(episode_rewards):.2f}")
    print(f"  Min: {np.min(episode_rewards):.2f}")
    print(f"  Max: {np.max(episode_rewards):.2f}")
    print(f"\nEpisode Length Statistics:")
    print(f"  Mean: {np.mean(episode_lengths):.2f}")
    print(f"  Std: {np.std(episode_lengths):.2f}")

    # Aggregate metrics
    avg_metrics = {}
    for key in episode_metrics[0].keys():
        if isinstance(episode_metrics[0][key], (int, float)):
            values = [m[key] for m in episode_metrics]
            avg_metrics[key] = np.mean(values)

    print(f"\nAverage Metrics Across Episodes:")
    for key, value in avg_metrics.items():
        print(f"  {key}: {value:.4f}")

    # Save traces if requested
    if save_traces and trace_collector:
        trace_file = trace_collector.save_traces()
        print(f"\nTraces saved to: {trace_file}")

    algo.stop()
    ray.shutdown()

    return {
        'rewards': episode_rewards,
        'lengths': episode_lengths,
        'metrics': episode_metrics,
        'avg_metrics': avg_metrics
    }


def compare_with_baseline(checkpoint_path: str, num_episodes: int = 10,
                         config_path: str = "config.yaml"):
    """Compare trained agent with baseline (random policy)"""

    print("="*60)
    print("Evaluating TRAINED AGENT")
    print("="*60)
    trained_results = evaluate_agent(checkpoint_path, num_episodes, config_path,
                                    render=False, save_traces=False)

    print("\n" + "="*60)
    print("Evaluating RANDOM BASELINE")
    print("="*60)

    # Random baseline evaluation
    env = K8sSimulationEnv(config_path)
    random_rewards = []

    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        episode_reward = 0

        while not (done or truncated):
            # Random action
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            episode_reward += reward

        random_rewards.append(episode_reward)

    print(f"\nRandom Policy Reward: {np.mean(random_rewards):.2f} ± {np.std(random_rewards):.2f}")

    # Comparison
    print("\n" + "="*60)
    print("COMPARISON")
    print("="*60)
    trained_mean = np.mean(trained_results['rewards'])
    random_mean = np.mean(random_rewards)
    improvement = ((trained_mean - random_mean) / abs(random_mean)) * 100

    print(f"Trained Agent: {trained_mean:.2f}")
    print(f"Random Policy: {random_mean:.2f}")
    print(f"Improvement: {improvement:.2f}%")

    return trained_results, random_rewards


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained RL agent")
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to checkpoint directory')
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--episodes', type=int, default=10,
                       help='Number of evaluation episodes')
    parser.add_argument('--no-render', action='store_true',
                       help='Disable rendering')
    parser.add_argument('--save-traces', action='store_true',
                       help='Save evaluation traces')
    parser.add_argument('--compare-baseline', action='store_true',
                       help='Compare with random baseline')

    args = parser.parse_args()

    if args.compare_baseline:
        compare_with_baseline(args.checkpoint, args.episodes, args.config)
    else:
        evaluate_agent(args.checkpoint, args.episodes, args.config,
                      render=not args.no_render, save_traces=args.save_traces)
