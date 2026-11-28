---
title: Early Neuron Models (McCulloch–Pitts, Hebb, Perceptron, XOR)
type: concept
sources: [lec02-history-of-neural-networks, lec03-neural-networks-and-backprop]
tags: [history, perceptron, xor]
updated: 2026-10-19
---

# Early Neuron Models

The first attempts to formalize neurons. Each answered one question and exposed the next: what a neuron can compute, how it could learn, and why one layer is not enough.

## McCulloch–Pitts neuron (1943)
- A binary threshold unit: it fires if the weighted sum of inputs exceeds a threshold. Its assumptions came from empirical neuroscience (*Bulletin of Mathematical Biophysics* 5:115–133).
- Networks of these units can express **any Boolean function**, i.e. they have universal expressive power.
- **Drawback:** universal expressivity "does not provide any constraint on the microscopic mechanisms by which a NN computes", and it says nothing about learning. **Expressibility ≠ learnability.** See [[universal-approximation]] and [[neural-nets-as-splines]].
- Aside: the life of Walter Pitts (Nautilus, "The man who tried to redeem the world with logic").

## Hebb's postulate (1949 *(background)*)
"Neurons that fire together wire together." An early, local learning rule.

## Perceptron (Rosenblatt, 1957)
- The **first architecture with a learning algorithm**: error-correction updates $w \leftarrow w + \eta\,(y-\hat y)\,x$ *(background form)*.
- Rosenblatt claimed the procedure would always find a solution in finite time whenever one exists. That is true only for linearly separable data.

## The XOR problem (Minsky & Papert, 1969)
- A single-layer perceptron can only solve **linearly separable** problems, so it cannot solve XOR or NXOR.
- **Proof by contradiction:** suppose $w_1x_1+w_2x_2>\theta$ separates XOR. From (0,0)→0 we get $0\le\theta$, so $\theta\ge0$. From (1,0)→1 and (0,1)→1 we get $w_1>\theta$ and $w_2>\theta$. Then $w_1+w_2>2\theta\ge\theta$, so (1,1) would be classified 1. Contradiction *(worked form is background)*.
- This was seen as a "deathblow" and helped cause the first AI winter *(background)*. **Multi-layer** networks solve XOR, but they needed [[backpropagation]] to be trainable.

## Related
[[neural-network-basics]] · [[universal-approximation]] · [[backpropagation]] · [[hopfield-networks]]

## Sources
[[lec02-history-of-neural-networks]] · [[lec03-neural-networks-and-backprop]]
