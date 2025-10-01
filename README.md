# RL-based Kubernetes Orchestrator

Reinforcement Learning system for intelligent Kubernetes workload scheduling, scaling, and resource allocation.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    RL Agent (PPO/DQN)                       │
│  State: cluster metrics → Action: schedule/scale/allocate   │
└─────────────────┬───────────────────────────────────────────┘
                  │
      ┌───────────┴───────────┐
      │                       │
┌─────▼──────┐        ┌──────▼────────┐
│ Simulation │        │ Real Cluster  │
│  (Gym Env) │        │  (K8s API)    │
└────────────┘        └───────────────┘
```

## Phases

1. **Simulation Training** - Safe environment to learn policies
2. **Offline RL** - Learn from historical cluster traces
3. **Shadow Deployment** - Run alongside default scheduler
4. **Production Rollout** - Controlled deployment with monitoring

## Quick Start

```bash
pip install -r requirements.txt

# Phase 1: Train in simulation
python train_simulation.py

# Phase 2: Evaluate policy
python evaluate.py --checkpoint ./checkpoints/latest

# Phase 3: Shadow mode (requires K8s cluster)
python deploy_shadow.py --checkpoint ./checkpoints/best
```

## Components

- `env/` - Gymnasium environment for K8s simulation
- `agents/` - RL agent implementations
- `k8s/` - Kubernetes client wrappers
- `safety/` - Constraint enforcement and fallbacks
- `metrics/` - Prometheus integration and monitoring
- `config.yaml` - System configuration

## Safety Features

- Constrained RL with hard resource limits
- Fallback to default K8s scheduler on violations
- Shadow mode deployment for validation
- Comprehensive monitoring and rollback mechanisms
