---
title: Deep RL Systems (Model-based RL, AlphaGo, NAS, UNREAL)
type: concept
sources: [lec11-deep-reinforcement-learning, lec01-intro-deep-learning, llm-lecture]
tags: [rl, alphago, mcts, nas, model-based, auxiliary-tasks]
updated: 2026-10-19
---

# Deep RL Systems

Model-based deep RL and the landmark systems in Lec 11.

## Model-based deep RL
- Learn a **generative model of the environment** (e.g. next Atari frames given an action; Oh et al.) and plan with it.
- **Issues:**
  - Errors in the transition model **compound over the trajectory**.
  - Planned trajectories differ from the ones actually executed.
  - Rewards for long, unusual trajectories are completely wrong.
- Revived by diffusion **world models** (Diffusion World Models, Ding 2024; [[diffusion-and-flow-models]]).

## AlphaGo (Silver et al., *Nature* 2016)
- **Policy network:** suggests promising moves. Trained first by supervised learning on expert games, then by self-play RL *(training details background)*.
- **Value network:** evaluates positions.
- **Monte Carlo Tree Search** combines the two to choose moves.
- Beat European champion **Fan Hui 5–0**. Lec 1 also shows the Lee Sedol match.

## Neural Architecture Search with RL (Zoph & Le 2016)
- An **RNN controller** generates model descriptions (filter sizes, strides, skip connections…).
- The controller is trained with **REINFORCE** to maximize the expected **validation accuracy** of the generated architectures ([[policy-gradients-and-actor-critic]]).
- Training runs in parallel over many child models. Architecture complexity grows (skip connections, branching), and the networks are then constructed and evaluated.

## UNREAL: RL with unsupervised auxiliary tasks (Jaderberg et al. 2016)
- The agent maximizes **pseudo-reward functions** simultaneously with RL. These auxiliary tasks develop even without extrinsic reward.
- Losses:
  - the A3C loss, on-policy;
  - value-function replay;
  - an auxiliary control loss (e.g. pixel control), off-policy from replay;
  - reward prediction from rebalanced replay.
- Beat the previous Atari state of the art, averaging **880% of expert human** performance.

## Deep sensorimotor learning
Robots that learn grasping end-to-end from camera input (Google, 2016). Also in Lec 1.

## Outlook (2020 slide, "Deep Learning: The Future")
Semi-supervised learning; RL and sensorimotor learning; networks with memory; "true language understanding (not just statistical)"; DL for low-power hardware; DL theory. Five years later, the [[llm-lecture]] shows LLMs + RL (RLHF/RLVR) taking over the language-understanding item.

## Related
[[reinforcement-learning-basics]] · [[deep-q-networks]] · [[policy-gradients-and-actor-critic]] · [[llm-training-pipeline]]

## Sources
[[lec11-deep-reinforcement-learning]] · [[lec01-intro-deep-learning]] · [[llm-lecture]]
