---
title: Deep Q-Networks (DQN) & Improvements
type: concept
sources: [lec11-deep-reinforcement-learning, lec01-intro-deep-learning]
tags: [rl, value-based, dqn, atari]
updated: 2026-10-19
---

# Deep Q-Networks (DQN)

**Value-based deep RL:** represent $Q(s,a)$ with a neural network ("Q-network") with weights $w$, and train it toward the Bellman target ([[reinforcement-learning-basics]]).

## Q-learning with a network
- Optimal Q-values satisfy the **Bellman equation**. Minimize the MSE
$$L(w)=\mathbb E\Big[\big(r+\gamma\max_{a'}Q(s',a';w^-)-Q(s,a;w)\big)^2\Big]$$
  with SGD.
- **Naive training diverges** because of:
  1. **correlations between consecutive samples**, and
  2. **non-stationary targets**, since the target moves as $w$ changes.

## Experience replay
- Build a dataset (replay buffer) from the agent's own experience, and sample random minibatches from it for updates.
- **Benefits:** better data efficiency (each transition is reused), **breaks correlations**, and **smooths learning**, avoiding oscillation or divergence.
- A **target network** $w^-$, copied periodically, fixes the non-stationary-target problem *(background; the slide's loss uses $w^-$)*.

## DQN on Atari 2600 (DeepMind 2013/15)
- **End-to-end** learning of $Q(s,a)$ from pixels.
- **Input:** a stack of the last **4 frames**. **Output:** $Q(s,a)$ for each joystick/button action (**3–18**, depending on the game). **Reward:** change in score.
- **The same architecture and hyperparameters for all games.** Many games reach human level (Lec 1 video).

## Improvements after DQN

| Method | Idea |
|---|---|
| **Double DQN** (van Hasselt) | The current network $w$ **selects** the action and the older network $w^-$ **evaluates** it. This reduces max-operator overestimation |
| **Prioritized replay** (Schaul et al. 2016) | Store experience in a priority queue keyed by **DQN (TD) error**, so surprising transitions are replayed more often |
| **Dueling network** (Wang et al.) | Split into an action-independent value $V(s;v)$ and an action-dependent advantage $A(s,a;w)$: $Q(s,a)=V(s,v)+A(s,a,w)$ |

Bellemare's distributional RL video is also shown. Later these combine into Rainbow *(background)*.

## Related
[[reinforcement-learning-basics]] · [[policy-gradients-and-actor-critic]] · [[deep-rl-applications]] · [[convolutional-layer]] (the pixel encoder)

## Sources
[[lec11-deep-reinforcement-learning]] · [[lec01-intro-deep-learning]]
