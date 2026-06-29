# 🚀 Lunar Lander AI using Genetic Algorithm

An AI agent trained to solve the Gymnasium LunarLander-v3 environment using a Genetic Algorithm and a custom neural network policy.

## Overview

This project trains an autonomous Lunar Lander agent without gradient-based learning. Instead of using DQN or PPO, the agent evolves its neural network weights through a Genetic Algorithm with:

* Elite selection
* Blend crossover
* Adaptive mutation schedule
* Directional mutation toward strong candidates
* Diversity injection
* Stagnation escape mechanism
* Warm-start training from previous checkpoints

## Neural Network Architecture

Input Layer: 8 state features

Hidden Layer: 12 neurons (tanh activation)

Output Layer: 4 actions

Actions:

* 0 → Do nothing
* 1 → Fire left engine
* 2 → Fire main engine
* 3 → Fire right engine

## Project Structure

```text
lunar-lander-ai/
│
├── train_agent.py        # Genetic Algorithm training
├── evaluate_agent.py     # Policy evaluation
├── play_lunar_lander.py  # Human gameplay mode
├── my_policy.py          # Neural network policy
├── best_policy.npy       # Trained weights
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/suryanshu2401-web/lunar-lander-ai.git
cd lunar-lander-ai
```

Install dependencies:

```bash
pip install gymnasium[box2d]
pip install numpy pygame
```

## Training

Start training:

```bash
python train_agent.py --train
```

Train using an existing policy as a warm start:

```bash
python train_agent.py --train --seed best_policy.npy
```

## Evaluation

Evaluate a trained policy:

```bash
python evaluate_agent.py --filename best_policy.npy --policy_module my_policy
```

The script runs 100 episodes and reports the average reward.

## Human Play Mode

Control the lander manually:

```bash
python play_lunar_lander.py
```

Controls:

| Key | Action       |
| --- | ------------ |
| W   | Main Engine  |
| A   | Left Engine  |
| D   | Right Engine |
| S   | Do Nothing   |

Press Q to quit.

## Genetic Algorithm Features

* Population size: 150
* Generations: 150
* Elite preservation
* Adaptive mutation decay
* Directional perturbation
* Diversity injection every 8 generations
* Automatic stagnation recovery
* Checkpoint saving for best policies

## Future Improvements

* Compare against PPO and DQN
* Add training reward graphs
* Hyperparameter tuning
* Larger neural network architectures
* Parallelized fitness evaluation

## Author

Suryanshu Singh
IIIT Guwahati
