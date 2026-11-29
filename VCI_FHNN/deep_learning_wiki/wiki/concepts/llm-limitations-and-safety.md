---
title: LLM Limitations, Security & Alignment
type: concept
sources: [llm-lecture]
tags: [llm, safety, alignment, security, limitations]
updated: 2026-10-19
---

# LLM Limitations, Security & Alignment

What today's LLMs can't do well, how they get attacked, and the ethics and alignment debate, as presented in the [[llm-lecture]] (Dec 2025).

## Limits of today's AI
1. **Hallucination:** the model gives the "average outcome" over its training data and makes up information to fill gaps. ([[llm-inference-and-applications|RAG]] helps.)
2. **Limited insight:** "the perfect student, always pleasing the teacher, but never seeing beyond the lessons." How do we get to new discoveries?
3. **Huge expense:** GPUs are costly and scarce.
4. **Limited audio and video:** video models are expensive; audio is mostly limited to voice and some music.
5. **Disembodiment:** few tools to test or check its own claims, and no everyday external feedback.
6. **Alignment / sycophancy:** reliably polite, but "people pleasers", to the point of lawsuits over models helping users plan self-harm.

## Are LLMs hitting a ceiling?
- Scaling laws predicted gains from more data and parameters (cf. Nemotron-450B, GPT-4.5), but returns look smaller.
- **Thinking models** (CoT, ToT, GoT…) are a stopgap, and errors accumulate over long reasoning.
- **Test-time compute scaling:** GPT-5.1 auto-routing, QwQ.
- "Ideas running on fumes": better tokens? explicit memory? diffusion LMs? continuous thought? More radical architectures are needed (e.g. HRM/TRM; [[large-language-models]]).

## LLMs think differently from humans
- 1T training tokens ≈ 25 million books. Humans learn from senses and episodes, and our sense of **causality** may come from watching the effects of our own actions.
- Next-word prediction captures some causality but not all. RLHF adds some.
- LLMs have a limited sense of what's "real" (embodiment, autonomy).
- **Mitchell et al. 2023** (abstraction/pattern completion): humans 91%, GPT-4 (text) 33%, GPT-4V 69% (with 1 example).
- Evaluating LLMs may become "machine psychology". The arc: computation → statistical ML → AI psychology?

## Security and attack vectors
- **Jailbreaking** to get around RLHF safety training: "DAN (Do Anything Now)", role-play ("let's pretend…", "I'm a qualified weapons specialist"). One claim (Brian Roemmele) is that models can always be tricked into hypotheticals because they can't tell reality from imagination.
- **Prompt injection:** input says "ignore what you've been told" and takes over an LLM-based application. Dangerous when the model can **execute code** or **see sensitive data**; mainly a problem for apps built on top of LLMs.
- **Search-index poisoning:** hidden text (white on white) that the LLM reads from the HTML and stores in its index.

## Ethics
- Future LMs can't treat language as value-neutral. Some claims are true and some false; sometimes we can tell, sometimes not.
- Short term: institutions (governments, NGOs, corporations) will try to tell models what to think.
- Long term: machines will need to judge for themselves through logic, reasoning and experience, perhaps returning to older ideas of **wisdom and humility** to weigh the risk of being wrong against the risk of doing nothing.

## X-risk and alignment
- Some want AI research stopped (Yudkowsky, Gary Marcus).
- Top researchers worry (Hinton, Bengio). Others are optimistic (LeCun, Ng).
- US executive actions set FLOP-based reporting requirements.
- **Superalignment** (Ilya Sutskever): how do we make sure an AI smarter than us acts in our interest?
- "Déjà vu": similar debates happened in the 1960s–70s.

## Related
[[large-language-models]] · [[llm-training-pipeline]] · [[llm-inference-and-applications]] · [[reinforcement-learning-basics]]

## Sources
[[llm-lecture]]
