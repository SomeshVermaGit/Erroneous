#!/usr/bin/env python3
"""Train RL agent in simulation environment using Ray RLlib"""

import ray
from ray import tune
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env
import yaml
from pathlib import Path
import argparse

from env.k8s_sim_env import K8sSimulationEnv


def env_creator(env_config):
    """Create environment instance"""
    return K8sSimulationEnv(config_path=env_config.get('config_path', 'config.yaml'))


def train_ppo(config_path: str = "config.yaml", num_iterations: int = 100,
              checkpoint_freq: int = 10):
    """Train PPO agent on K8s simulation"""

    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    train_config = config['training']
    checkpoint_dir = Path(config['deployment']['checkpoint_dir'])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Initialize Ray
    ray.init(ignore_reinit_error=True)

    # Register environment
    register_env("k8s_sim", env_creator)

    # Create PPO configuration
    ppo_config = (
        PPOConfig()
        .environment(
            env="k8s_sim",
            env_config={'config_path': config_path}
        )
        .framework(train_config['framework'])
        .rollouts(
            num_rollout_workers=train_config['num_workers'],
            rollout_fragment_length=train_config['rollout_fragment_length']
        )
        .training(
            train_batch_size=train_config['train_batch_size'],
            sgd_minibatch_size=train_config['sgd_minibatch_size'],
            num_sgd_iter=train_config['num_sgd_iter'],
            lr=train_config['lr'],
            gamma=train_config['gamma'],
            lambda_=train_config['lambda'],
            clip_param=train_config['clip_param'],
            vf_clip_param=train_config['vf_clip_param'],
            entropy_coeff=train_config['entropy_coeff']
        )
        .resources(
            num_gpus=0  # Set to 1 if GPU available
        )
        .debugging(
            log_level="INFO"
        )
    )

    # Build algorithm
    algo = ppo_config.build()

    print(f"Starting training for {num_iterations} iterations...")
    print(f"Checkpoints will be saved to: {checkpoint_dir}")

    best_reward = float('-inf')

    for iteration in range(num_iterations):
        result = algo.train()

        # Print progress
        print(f"\n=== Iteration {iteration + 1}/{num_iterations} ===")
        print(f"Episode reward mean: {result['episode_reward_mean']:.2f}")
        print(f"Episode reward min: {result['episode_reward_min']:.2f}")
        print(f"Episode reward max: {result['episode_reward_max']:.2f}")
        print(f"Episode length mean: {result['episode_len_mean']:.2f}")
        print(f"Training iterations: {result['training_iteration']}")

        # Save checkpoint periodically
        if (iteration + 1) % checkpoint_freq == 0:
            checkpoint = algo.save(checkpoint_dir)
            print(f"Checkpoint saved: {checkpoint}")

        # Save best checkpoint
        if result['episode_reward_mean'] > best_reward:
            best_reward = result['episode_reward_mean']
            best_checkpoint = algo.save(checkpoint_dir / "best")
            print(f"New best checkpoint saved: {best_checkpoint} (reward: {best_reward:.2f})")

    # Final checkpoint
    final_checkpoint = algo.save(checkpoint_dir / "final")
    print(f"\nTraining complete! Final checkpoint: {final_checkpoint}")
    print(f"Best episode reward: {best_reward:.2f}")

    algo.stop()
    ray.shutdown()

    return final_checkpoint


def train_with_tune(config_path: str = "config.yaml", num_samples: int = 4):
    """Train with hyperparameter tuning using Ray Tune"""

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    ray.init(ignore_reinit_error=True)
    register_env("k8s_sim", env_creator)

    # Define search space
    tune_config = {
        "env": "k8s_sim",
        "env_config": {'config_path': config_path},
        "framework": "torch",
        "num_workers": 4,
        "lr": tune.loguniform(1e-5, 1e-3),
        "gamma": tune.uniform(0.95, 0.999),
        "lambda": tune.uniform(0.9, 1.0),
        "clip_param": tune.uniform(0.1, 0.3),
        "entropy_coeff": tune.loguniform(1e-4, 1e-2),
        "train_batch_size": tune.choice([2000, 4000, 8000]),
    }

    # Run tuning
    analysis = tune.run(
        "PPO",
        config=tune_config,
        stop={"training_iteration": 50},
        num_samples=num_samples,
        checkpoint_freq=10,
        checkpoint_at_end=True,
        verbose=1
    )

    print("\n=== Tuning Results ===")
    print(f"Best config: {analysis.best_config}")
    print(f"Best checkpoint: {analysis.best_checkpoint}")

    ray.shutdown()

    return analysis


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RL agent on K8s simulation")
    parser.add_argument('--config', type=str, default='config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--iterations', type=int, default=100,
                       help='Number of training iterations')
    parser.add_argument('--checkpoint-freq', type=int, default=10,
                       help='Checkpoint frequency')
    parser.add_argument('--tune', action='store_true',
                       help='Use Ray Tune for hyperparameter optimization')
    parser.add_argument('--tune-samples', type=int, default=4,
                       help='Number of tune samples')

    args = parser.parse_args()

    if args.tune:
        train_with_tune(args.config, args.tune_samples)
    else:
        train_ppo(args.config, args.iterations, args.checkpoint_freq)
