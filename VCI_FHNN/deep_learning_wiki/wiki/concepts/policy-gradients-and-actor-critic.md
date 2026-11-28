---
title: Policy Gradients, Actor-Critic & A3C
type: concept
sources: [lec11-deep-reinforcement-learning, llm-lecture]
tags: [rl, policy-based, actor-critic, a3c, reinforce]
updated: 2026-10-19
---

# Policy Gradients, Actor-Critic & A3C

**Policy-based deep RL:** represent the policy directly as a network $\pi(a\mid s;u)$ with weights $u$. Define the objective as the **total discounted reward**, $J(u)=\mathbb E\big[r_1+\gamma r_2+\gamma^2r_3+\cdots\mid\pi_u\big]$, and optimize it with SGD, adjusting $u$ toward higher reward.

## Policy gradients (Silver ICML 2016)
- **Stochastic policy** (likelihood ratio / REINFORCE):
$$\nabla_u J=\mathbb E\Big[\nabla_u\log\pi(a\mid s,u)\,Q^\pi(s,a)\Big]$$
- **Deterministic policy** $a=\pi(s)$ (DPG):
$$\nabla_u J=\mathbb E\Big[\frac{\partial Q^\pi(s,a)}{\partial a}\frac{\partial a}{\partial u}\Big]$$
*(Equations background; the slides show them as images.)*

## Actor-critic
- **Critic:** estimates the value function $Q(s,a;w)$, e.g. by TD learning.
- **Actor:** updates the policy parameters $u$ by SGD along the gradient that the critic provides.
- Using an **advantage** $A=Q-V$ instead of $Q$ lowers variance *(background)*.

## A3C: Asynchronous Advantage Actor-Critic (Mnih et al. 2016)
- Many parallel actor-learners update shared parameters asynchronously; no replay buffer is needed *(background)*.
- **Labyrinth demo:** end-to-end learning of a **softmax policy from raw pixels**. Observations are the pixels of the current frame, the **state is an LSTM** ([[lstm-and-gru]]), and the network outputs both a value $V(s)$ and a softmax over actions. Task: collect apples (+1) and escape (+10).

## REINFORCE elsewhere in the course
- **Neural architecture search:** an RNN controller trained with REINFORCE, where the reward is validation accuracy ([[deep-rl-applications]]).
- **LLM post-training:** PPO for RLHF and **GRPO** for RLVR (DeepSeek-R1) are policy-gradient methods applied to LLMs ([[llm-training-pipeline]]).

## Related
[[reinforcement-learning-basics]] · [[deep-q-networks]] · [[deep-rl-applications]] · [[llm-training-pipeline]]

## Sources
[[lec11-deep-reinforcement-learning]] · [[llm-lecture]]
