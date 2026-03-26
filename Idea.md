The Idea: Solving the Autoformalization Data Bottleneck using CycleGAN for Unpaired Synthetic Data Generation
You are trying to test whether CycleGAN can be used as a powerful engine to generate high-quality synthetic paired data for autoformalization (translating natural language math into Lean 4 code), bypassing the need for expensive human annotations.
Here is the breakdown of the hypothesis and the mechanics behind your idea:
1. The Core Problem: Data Scarcity in Autoformalization
Training Large Language Models (like DeepSeek-Math) to perform autoformalization requires massive amounts of paired data (Informal ↔ Formal). However, high-quality paired data is extremely scarce and expensive to produce (requiring math and Lean experts).
2. The CycleGAN Solution (Unpaired Translation)
Instead of relying on scarce paired datasets, your idea leverages CycleGAN, which is famous for unsupervised domain translation. Your recent searches for "strictly informal" (e.g., OpenWebMath) and "strictly formal" (e.g., Lean4-Mathlib) datasets perfectly align with this:
Domain X (Informal): Abundant natural language math text from the web/textbooks.
Domain Y (Formal): Abundant pure Lean 4 code/theorems from Mathlib. By feeding these unpaired datasets into the CycleGAN, the cycle-consistency loss (Informal → Fake Formal → Reconstructed Informal) forces the LLM generators to map the semantic meaning between human language and Lean 4 logic without requiring direct human-labeled pairs.
3. CycleGAN as a Data Generation Engine
Your primary goal seems to be Data Generation. Once trained, you can feed it millions of informal math problems from GSM8K or OpenWebMath, and it will output pseudo-formal Lean 4 statements. These generated pairs (Informal ↔ Pseudo-Formal) can then be filtered and used to conventionally Supervised Fine-Tune (SFT) a much stronger autoformalization model (like DeepSeek-Prover-V2).
In summary: You want to test if a CycleGAN architecture (backed by DeepSeek-Math-7B) can learn the mapping between completely unpaired natural language text and Lean code, turning it into a scalable synthetic data generator to push the boundaries of LLM autoformalization.