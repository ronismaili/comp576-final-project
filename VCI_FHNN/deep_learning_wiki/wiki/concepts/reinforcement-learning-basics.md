---
title: Reinforcement Learning Basics
type: concept
sources: [lec11-deep-reinforcement-learning, llm-lecture]
tags: [rl, mdp, value-function, policy]
updated: 2026-10-19
---

# Reinforcement Learning Basics

**RL is a framework for decision-making.** An **agent** acts in an **environment**. Each action affects its future state, success is measured by **reward**, and the aim is to choose actions that **maximize future reward**. (Follows David Silver, ICML 2016 tutorial.)

## Agent–environment loop
- **Agent:** executes action $a_t$, receives observation $o_t$ and reward $r_t$.
- **Environment:** receives the action, emits the next observation and reward.
- **Experience** is the sequence of observations, actions and rewards. The **state** is a summary of experience, $s_t=f(o_1,r_1,a_1,\dots,a_{t-1},o_t,r_t)$.

## Components of an agent

| Component | Meaning |
|---|---|
| **Policy** $\pi$ | The agent's behaviour, a map from state to action. Deterministic $a=\pi(s)$ or stochastic $\pi(a\mid s)$ |
| **Value function** | Predicts future reward: how good is each state or action? |
| **Model** | The agent's representation of the environment, learned from experience; can stand in for the environment |

**Q-value function:** $Q^\pi(s,a)=\mathbb E\big[r_{t+1}+\gamma r_{t+2}+\gamma^2r_{t+3}+\cdots\mid s,a\big]$ with discount $\gamma$.
**Optimal value:** $Q^*(s,a)=\max_\pi Q^\pi(s,a)$. Once you have $Q^*$, act optimally with $\pi^*(s)=\arg\max_a Q^*(s,a)$.
**Bellman optimality** *(background form)*: $Q^*(s,a)=\mathbb E\big[r+\gamma\max_{a'}Q^*(s',a')\mid s,a\big]$.

## Three approaches
1. **Value-based:** estimate the optimal value function $Q^*$, the maximum value achievable under any policy. → [[deep-q-networks]]
2. **Policy-based:** search directly for the optimal policy, the one that achieves maximum future reward. → [[policy-gradients-and-actor-critic]]
3. **Model-based:** build a model of the environment and plan with it. → [[deep-rl-applications]]

## Deep RL = RL + DL
- "RL + DL = AI": **RL defines the objective, DL provides the mechanism to learn.**
- Use deep nets to represent the value function, the policy or the model, and optimize the loss with SGD.

## RL for LLMs
RLHF and RLVR treat the LLM as a policy and a reward model or verifier as the reward ([[llm-training-pipeline]]).

## Related
[[deep-q-networks]] · [[policy-gradients-and-actor-critic]] · [[deep-rl-applications]] · [[llm-training-pipeline]]

## Sources
[[lec11-deep-reinforcement-learning]] · [[llm-lecture]]
