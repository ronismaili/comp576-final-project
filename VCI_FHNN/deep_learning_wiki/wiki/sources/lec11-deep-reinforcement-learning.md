---
title: "Lecture 11: Deep Reinforcement Learning"
type: source
raw: raw/Lec-11.pdf
lecturer: Ankit B. Patel
tags: [rl, dqn, policy-gradient, actor-critic, alphago, nas]
updated: 2026-10-19
---

# Lecture 11: Deep Reinforcement Learning

**Lecturer:** Ankit B. Patel · **Raw:** `raw/Lec-11.pdf` → `raw/md/Lec-11.md` · Mostly follows David Silver's ICML 2016 tutorial.

## Summary

The lecture introduces the RL framework (agent, environment, state, reward; policy, value function, model) and the slogan **"RL + DL = AI"**: RL defines the objective and DL supplies the learnable function approximator. It then covers the three families of deep RL: **value-based** (DQN and its improvements), **policy-based** (policy gradients, actor-critic, A3C) and **model-based** (learned Atari simulators and their compounding errors). It finishes with landmark systems (AlphaGo, neural architecture search, UNREAL) and an outlook on the field.

## Key points

- **[[reinforcement-learning-basics]]:** an agent acts, observes and receives reward; state is a summary of experience; the policy is deterministic or stochastic; $Q^\pi(s,a)$ predicts discounted future reward; the optimal value function gives the optimal policy. The three approaches are value-based, policy-based and model-based.
- **[[deep-q-networks]]:**
  - The Q-network is trained toward Bellman targets with MSE and SGD.
  - Naive training diverges because samples are correlated and targets are non-stationary. Experience replay fixes the first problem and a target network the second *(background)*.
  - Atari DQN: input is the last 4 frames, output is Q for each of 3–18 actions, reward is the change in score. The same network and hyperparameters are used for every game.
  - Improvements: Double DQN, prioritized replay (Schaul 2016), dueling networks $Q=V+A$.
- **[[policy-gradients-and-actor-critic]]:** the policy network maximizes total discounted reward. There are stochastic and deterministic policy gradients. Actor-critic adds a learned $Q(s,a,w)$. **A3C** on Labyrinth uses an LSTM state, a softmax policy and a value head; apples are +1 and escape is +10.
- **Model-based deep RL:** generative models of Atari. Transition errors compound along trajectories, so plans diverge from what actually happens.
- **[[deep-rl-applications]]:**
  - AlphaGo: policy and value networks plus MCTS; 5–0 against Fan Hui.
  - **Neural architecture search** (Zoph & Le 2016): an RNN controller trained with REINFORCE on validation accuracy.
  - **UNREAL** (Jaderberg 2016): auxiliary pseudo-reward tasks, 880% of expert human on Atari.
  - Deep sensorimotor learning for robots.
- **Future focus areas (as of 2020):** semi-supervised learning, RL and sensorimotor learning, memory, real language understanding, low-power hardware, DL theory.

## Concepts touched

[[reinforcement-learning-basics]] · [[deep-q-networks]] · [[policy-gradients-and-actor-critic]] · [[deep-rl-applications]] · [[lstm-and-gru]]
