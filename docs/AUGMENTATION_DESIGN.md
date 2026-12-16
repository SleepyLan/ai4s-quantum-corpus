# Paper-Backed Data Augmentation & Synthetic Data Architecture (V2 Corpus Plan)

> **Scope**: Literature survey (2024–2026) and executable multi-track synthetic data engineering specification for the **Scaling AI for Science (Quantum Computing / Circuit Optimization / Neutral-Atom Compilation)** V2 corpus.  
> **Dual Mission**: Support both **(A) Self-trained closed-loop models** (`Qwen3-1.7B / 4B / 8B`: CPT → Mid-training → CoT-SFT → RLVR) and **(B) Domestic trillion-scale joint pre-training** (strictly Tier-1 permissive, auditable provenance, zero benchmark leakage).  
> **Target Execution Host**: `para-4090-N16R4-sczc457` (`~/run/yhj/ai4s_corpus/synthetic_v2/`, **0 bytes to `~`**).  
> **Status**: Design blueprint (code-independent; aligned 1:1 with [`schemas/record_schema.json`](../schemas/record_schema.json), [`pipeline/dedup_decontam.py`](../pipeline/dedup_decontam.py), and the V1 cluster audit `analysis_sczc457/distribution_report.json`; see [`manifests/v2_exact_qwen3_stats.json`](../manifests/v2_exact_qwen3_stats.json) for V2.2 stats).

---

## 0. Executive Summary & Pathology-to-Solution Overview

### 0.1 Empirical Diagnosis of V1 Corpus & Companion Experiment Pathologies

Our exact full-corpus audit (`320.91M` exact Qwen3 train tokens across 35 train sources + `46.89M` across 5 isolated eval sources; `analysis_sczc457/distribution_report.json`) combined with our companion `qco_scaling` experiment (`Scaling AI for Science Experiment Plan`) reveals **six tightly coupled structural failures** that raw scraping alone cannot fix:

| # | Observed V1 / Experimental Pathology | Exact Quantitative Evidence | Root Cause | Curing Track(s) |
|---|---|---|---|---|
| **P1** | **QASM Dialect & Native Gate-Set OOD Cliff** | Train is **98.03% OpenQASM 2.0** (`1.97%` QASM 3.0) with **`cx = 91.55%` vs `cz = 0.25%`** of 2Q gates; `QCircuitBench` eval is **100.0% OpenQASM 3.0** with **`cz = 8.90%`** (**35.93× gap**, `JSD = 0.930`). | Static benchmark dumps mirror legacy IBM superconducting QASM 2.0 rather than OpenQASM 3.0 or neutral-atom `{CZ, Rx, Ry, Rz}` / Clifford+T representations. | **Track 1** (Multi-Dialect & Hardware-Native Parallelism) |
| **P2** | **Clifford+T Algebraic Hallucinations** | Untrained `Qwen3-8B` (8,192 `<think>` budget) scores **0/140 valid optimizations**, repeatedly asserting false identities: $Y^2 = Z$, $(T^\dagger)^2 = S$, $Z\cdot S = Z^3 = Z$, $H\cdot S\cdot H = Z$, and confusing `CX;T;CX` with controlled-$T$. | Pre-trained LLMs store symbolic gate facts in single-view prose without multi-view algebraic drills or explicit negative/refutation supervision (Allen-Zhu & Li, `arXiv:2309.14316`; Ye et al., `arXiv:2408.16293`). | **Track 2** (Algebraic Axiom Micro-Curriculum + Contrastive Refutation) |
| **P3** | **Infinite `<think>` Self-Doubt Loops & Shallow CoT** | `Qwen3-8B` emits **24.7 `wait`/`hold on` loops per trace** with **0/20 closed `</think>`**; existing `sft_cot.jsonl` is only a 2-sentence summary template, not verified derivations. | Training-execution mismatch triggers sticky cyclic fallback loops (Pipis et al., `arXiv:2512.12895`); unverified long CoT destabilizes RLVR (OctoThinker, `arXiv:2506.20512`). | **Track 3** (Multi-Compiler Verifiable Causal Rewrites & Compact 200–1200 tok CoT) + **Track 2** |
| **P4** | **Compositional Length & OOD Wall + Giant-QASM Skew** | `1.7B Direct SFT` lifts Easy NonCopy@1 `0% → 33.3%` (`+10.4%` $\Delta J$, `30%` win vs Qiskit O3), but drops to **`0.0%`** on Hard (`120–240g`) and Feynman OOD; meanwhile **44.35% (`142.3M`) exact Qwen3 tokens** are `>128K` single QASM files (`4K` retention only `15.64%`), and `dasatom` + `mnisq` + `queko` monopolize **53.56%** exact tokens (`Gini = 0.712`, `71.5M` random DasAtom QV noise). | Flat whole-circuit SFT fails length generalization without subproblem decomposition (DeepSeek-Prover-V2, `arXiv:2504.21801`; Least-to-Most, `arXiv:2205.10625`); giant monotonous QASM dumps violate ProLong mixing (`arXiv:2410.02660`). | **Track 4** (Windowed 20–60g Subcircuit Slicing & Equivalence-Preserving Structural Perturbation) |
| **P5** | **Modality/Neutral-Atom Dilution, API Drift & ZH Sparsity** | High-density non-QASM knowledge is only **21.14% (`67.83M` exact tok)**; F3 Neutral-Atom is **93.21% exact diluted** by bundled generic QASM (`107.32M` vs `7.82M` true NA SDK/pulse); Chinese (`>5%` CJK docs) is **`0.030%`**; eval includes `quantum_api_drift` (Qiskit `0.x→2.x`). | Unlinked silos: circuits lack spec/hardware-constraint pairing, Qiskit 2.x migration lacks executable bug→fix trajectories (`arXiv:2607.04072`), and domestic vendor pre-training needs clean EN↔ZH scientific bridges. | **Track 5** (Deterministic Cross-Modal Linking, API Migration Pairs, NA Hardware Q&A & EN↔ZH Bridges) |
| **P6** | **Low Closed-Book Recall on Niche Prose/Papers** | `arxiv_quant_ph` (`4.93M` exact tok, `715` Tier-1 `CC-BY-4.0` recs), `openqasm3_and_qir_spec` (`0.25M`), and `pennylane_official_demos` (`1.06M`) appear once per concept, below the multi-view threshold for closed-book parametric extraction. | Single-pass reading fails closed-book QA without paraphrastic/relational entity multiplication (EntiGraph, `arXiv:2409.07431`; WRAP, `arXiv:2401.16380`). | **Track 6** (Strictly Grounded, Verifier-Gated Local LLM Prose WRAP/EntiGraph — **isolated experimental shard only**) |

### 0.2 Core Design Principle: Formal-First Neuro-Symbolic Separation

> **Golden Rule**: **ZERO LLM-generated circuits, algebraic identities, or optimization steps in Tracks 1–5.**  
> Because `Qwen3-8B` empirically exhibits `0/140` valid circuit optimizations and pervasive Clifford+T hallucinations, using any unverified LLM to synthesize circuit/algebra training data would inject systematic falsehoods and trigger recursive *Model Collapse* (Shumailov et al., *Nature* 2024). Instead:
> - **Tracks 1–5 (Core Overnight Production Build — `~73.5M` exact Qwen3 tokens, `112,000` records, 100% Tier-1 Permissive)** are **100% symbolically generated and formally/deterministically verified** using our quantum compiler & equivalence stack (`qiskit 2.6.3`, `qiskit.qasm3`, `pyzx`, `mqt.qcec`, `stim`, `luwu` / peephole rewrite engine) on CPU cores of `para-4090-N16R4-sczc457`.
> - **Track 6 (Bonus Experimental Add-on — `~13.5M` exact Qwen3 tokens, `12,000` records)** evaluates GPU-assisted WRAP/EntiGraph prose rephrasing strictly on **high-density prose/docs/papers** using locally cached `Qwen3-8B` (`/no_think` mode) or `/data/public/models/Qwen/Qwen3-32B` under strict extractive-grounding & code-execution filters, stored in an **isolated toggleable shard** for clean A/B ablation.

---

## 1. Comprehensive Literature Survey (2024–2026)

We organize the 2024–2026 state of the art into **three research pillars** directly informing our V2 augmentation recipe.

### 1.1 Pillar A: Synthetic Continued Pre-training (CPT) & Mid-Training

| Work & Venue | Citation / Link | Core Synthetic / Curation Mechanism | Key Empirical Takeaway for AI4S V2 |
|---|---|---|---|
| **Physics of LMs: Part 3.1** (Allen-Zhu & Li, ICML 2024) | [`arXiv:2309.14316`](https://arxiv.org/abs/2309.14316) | Controlled study of factual knowledge storage vs. extraction in Transformers. | Memorizing a single-format fact gives **0% closed-book extraction** even after SFT; **multi-view knowledge augmentation** (paraphrasing, dialect translation, order shuffling) during CPT is mathematically necessary for extractability. Directly motivates **Track 1** (multi-dialect circuits) & **Track 6**. |
| **WRAP** (Maini et al., ACL 2024) | [`arXiv:2401.16380`](https://arxiv.org/abs/2401.16380) | Rephrases raw web docs with an instruction LM into structured styles (Wikipedia, Q&A, concise explanation) and co-trains real + synthetic. | **~3× faster pre-training convergence**, >10% perplexity drop, and stronger OOD accuracy. Informs **Track 6** prose rephrasing (never ungrounded generation). |
| **EntiGraph** (Yang et al., 2024) | [`arXiv:2409.07431`](https://arxiv.org/abs/2409.07431) | Extracts salient entities from a small domain corpus, builds an entity graph, and synthesizes multi-entity connective documents for CPT. | Unlocks closed-book reasoning over tiny niche corpora where facts occur once, and **compounds additively with RAG**. Inspires deterministic entity-linking in **Track 5** and grounded paper-entity synthesis in **Track 6**. |
| **Nemotron-CC** (Su et al., NVIDIA, 2024) | [`arXiv:2412.02595`](https://arxiv.org/abs/2412.02595) | Classifier-ensemble scoring + WRAP-style synthetic rephrasing of medium/noisy slices to build a 6.3T long-horizon pre-training corpus. | Avoids discarding 90% of scarce domain tokens via rigid heuristics while improving token density. Motivates rewriting/enriching raw code/specs instead of blindly dropping mid-tier sources. |
| **Cosmopedia & SmolLM2 / FineMath** (Ben Allal et al., HF, 2024–2025) | [Cosmopedia Blog](https://huggingface.co/blog/cosmopedia); [`arXiv:2502.02737`](https://arxiv.org/abs/2502.02737) | Seed-grounded synthetic textbooks/exercises (`30M+` docs) and classifier-curated step-by-step LaTeX/Markdown math (`FineMath-3+/4+`). | Structured pedagogical explanations paired with formal symbols outperform raw scrapes per token on small models (1B–8B). |
| **Phi-4 Technical Report** (Abdin et al., Microsoft, Dec 2024) | [`arXiv:2412.08905`](https://arxiv.org/abs/2412.08905) | Organic-seed-grounded synthetic data via **instruction reversal** (artifact → prompt → regenerate & verify), **multi-agent prompting**, and **self-revision rubrics**. | A 14B SLM trained with seed-grounded synthetic exercises beats GPT-4 on STEM reasoning without pure teacher distillation. Directly inspires **Track 2** (algebra drills) & **Track 5** (circuit-to-spec instruction reversal). |
| **DeepSeekMath & V2** (Shao et al., 2024–2025) | [`arXiv:2402.03300`](https://arxiv.org/abs/2402.03300); [`arXiv:2511.22570`](https://arxiv.org/abs/2511.22570) | Iterative web-mined math corpus + GRPO; V2 scales self-verifiable mathematical proof generation. | Domain-specialized CPT + verifiable reward RL (GRPO) dramatically shifts the capability frontier at 7B scale. |
| **Qwen2.5-Math & Qwen2.5-Coder** (Yang / Hui et al., 2024) | [`arXiv:2409.12122`](https://arxiv.org/abs/2409.12122); [`arXiv:2409.12186`](https://arxiv.org/abs/2409.12186) | Self-improvement pipelines combining synthetic pre-training data, repository-level code packing, execution-verified SFT, and RM/verifier filtering. | Multi-file/cross-artifact context packing and execution-verified synthetic code scale coding and symbolic reasoning together. |
| **MegaMath** (Zhou et al., COLM 2025) | [`arXiv:2504.02807`](https://arxiv.org/abs/2504.02807) | 371B-token open math pre-training corpus combining math-preserving HTML extraction, Stack-V2 math code, and targeted synthetic QA/reasoning. | Interleaving **symbolic code + formal math + QA** in mid-training yields much better downstream RL transfer than pure prose or pure code. |
| **Qwen3 Technical Report** (Yang et al., May 2025) | [`arXiv:2505.09388`](https://arxiv.org/abs/2505.09388) | 3-stage 36T curriculum: Stage 1 General (30T) → **Stage 2 STEM/Code/Reasoning Mid-training (5T)** → **Stage 3 Long-Context (1T)**; unified `/think` & `/no_think` post-training via verified Long-CoT cold start + RLVR. | Defines the exact 3-stage CPT→Mid-training→Decay geometry our V2 corpus must feed cleanly into `Qwen3-1.7B/4B/8B`. |
| **OctoThinker** (Wang et al., Jun 2025) | [`arXiv:2506.20512`](https://arxiv.org/abs/2506.20512) | **Stable-then-Decay** two-stage mid-training (`200B` constant LR → `20B` cosine decay into Short-CoT / Long-CoT / Hybrid branches) + progressive max-length RL (`2K→4K→8K`). | **Crucial warning**: uncurated Long-CoT in mid-training causes **RL instability and length explosion/loops**; clean **Short/Hybrid CoT** + structured `<think>` templates in Stage 3 decay are what make RLVR scale stably! |
| **ProLong** (Gao et al., Oct 2024) | [`arXiv:2410.02660`](https://arxiv.org/abs/2410.02660) | Systematic study of long-context CPT recipes across length mixes and domains. | Optimal long-context CPT mixes **~60% high-quality long code/books + ~40% short-context high-density data**; feeding raw monotonous long sequences degrades reasoning. Directly mandates capping `>32K` V1 QASM bloat! |
| **DCLM** (Li et al., 2024) & **Model Collapse** (Shumailov et al., *Nature* 2024) | [`arXiv:2406.11794`](https://arxiv.org/abs/2406.11794); [*Nature* 631, 755–759](https://www.nature.com/articles/s41586-024-07566-y) | DCLM benchmarks filtering/dedup/mixing; Shumailov et al. prove unverified recursive LLM self-training collapses tail distributions. | Mandates **strictly grounded/formally verified synthesis** and keeping real organic data anchored alongside synthetic tracks. |

---

### 1.2 Pillar B: Verifier-Guided, Formal, Process-Supervised, Contrastive & Concise-Reasoning Synthesis

| Work & Venue | Citation / Link | Core Mechanism | Direct Translation to Our V2 Tracks |
|---|---|---|---|
| **DeepSeek-Prover V1 / V1.5 / V2** (Xin / Ren et al., 2024–2025) | [`arXiv:2405.14333`](https://arxiv.org/abs/2405.14333); [`arXiv:2408.08152`](https://arxiv.org/abs/2408.08152); [`arXiv:2504.21801`](https://arxiv.org/abs/2504.21801) | V1: Lean 4 kernel-verified synthetic proofs; V1.5: RLPAF + RMaxTS; **V2: recursive subgoal decomposition** unifying informal reasoning with formal kernel verification. | Mirrors our quantum compiler oracle (`mqt.qcec` / `pyzx` / `qiskit`) as the "Lean 4 kernel" (**Track 3**) and recursive subcircuit decomposition (**Track 4**) to break the 120–240g wall. |
| **AlphaProof** (*Nature* 2025) & **Lean-STaR** (Lin et al., 2024) | [DeepMind AlphaProof](https://deepmind.google/discover/blog/ai-solves-imo-problems-at-silver-medal-level/); [`arXiv:2407.10040`](https://arxiv.org/abs/2407.10040) | Formal-verifier RL + interleaving informal reasoning thoughts before every verified formal tactic step. | In **Track 3**, every local gate rewrite is preceded by a 1-line mathematical justification (e.g., *commute $Z$ past $CX$ target → cancel $T\cdot T^\dagger$*) and checked by our exact equivalence oracle. |
| **STaR** (2022), **ReST$^{\text{EM}}$** (2024), **Math-Shepherd** (2024), **rStar-Math** (ICML 2025) | [`arXiv:2203.14465`](https://arxiv.org/abs/2203.14465); [`arXiv:2312.06585`](https://arxiv.org/abs/2312.06585); [`arXiv:2312.08935`](https://arxiv.org/abs/2312.08935); [`arXiv:2501.04519`](https://arxiv.org/abs/2501.04519) | Iterative verifier-filtered bootstrapping; **rStar-Math** synthesizes millions of code-verified step-by-step CoT trajectories via MCTS + PPM so 7B SLMs beat o1-preview *without distillation*. | Proves `Qwen3-1.7B/4B/8B` can master circuit optimization via **step-verified compiler rollouts (Track 3)** + iterative RLVR/ReST$^{\text{EM}}$ without needing a closed frontier teacher! |
| **Physics of LMs: Part 2.2** (Ye, Xu, Li, Allen-Zhu, 2024) | [`arXiv:2408.16293`](https://arxiv.org/abs/2408.16293) | Pre-training with **"retry data"** (intentional wrong intermediate step → explicit detection → immediate algebraic correction) inside the autoregressive stream. | **Higher reasoning accuracy than training on clean trajectories alone!** Directly justifies embedding explicit wrong-identity→refutation→repair traces in **Track 2** during **Mid-training (Stage 2/3)**, not just SFT. |
| **Critique Fine-Tuning (CFT)** (Wang, Yue, Chen, 2025) | [`arXiv:2501.17703`](https://arxiv.org/abs/2501.17703) | Trains models to **critique flawed/noisy reasoning** rather than purely imitating gold answers. | Outperforms standard imitation SFT with fewer samples; powers **Track 2** ("Spot the Clifford+T algebra bug & fix it") and **Track 5** (Qiskit 0.x bug critique → 2.x fix). |
| **SCoRe** (Kumar et al., DeepMind, ICLR 2025) | [`arXiv:2409.12917`](https://arxiv.org/abs/2409.12917) | Shows naive offline SFT on generic self-correction suffers distribution shift & behavior collapse; fixes via two-stage online multi-turn RL. | **Crucial architectural split**: SFT (**Tracks 2–3**) teaches *deterministic error recognition & clean single-pass rewrite*; online multi-turn self-correction against verifier error messages belongs in **Stage 5 RLVR**. |
| **SWE-smith** (Yang et al., 2025), **Magicoder** (2024), **OpenCodeReasoning I/II** & **OpenMathReasoning** (NVIDIA, 2025) | [`arXiv:2504.21798`](https://arxiv.org/abs/2504.21798); [`arXiv:2312.02120`](https://arxiv.org/abs/2312.02120); [`arXiv:2504.01943`](https://arxiv.org/abs/2504.01943); [`arXiv:2507.09075`](https://arxiv.org/abs/2507.09075); [`arXiv:2504.16891`](https://arxiv.org/abs/2504.16891) | Programmatic bug injection + execution test verification (`SWE-smith`); joint generation + self-critique two-stage SFT (`OpenCodeReasoning-II`). | Directly inspires programmatic bug injection in Qiskit 2.x SDK files (**Track 5**) and synthetic non-equivalent circuit corruption → verified repair (**Track 2**). |
| **Why Do Reasoning Models Loop?** (Pipis et al., Dec 2025) | [`arXiv:2512.12895`](https://arxiv.org/abs/2512.12895) | Mechanistic diagnosis of `"Wait, wait, wait..."` infinite loops in reasoning models. | Proves loops stem from **training-execution distribution mismatch** when progress steps are unknown, creating sticky fallback attractors — the *exact* mechanism behind Qwen3-8B's `24.7` wait/trace pathology! |
| **Overthinking & Concise CoT**: *Do NOT Think That Much* (ICML 2025), **O1-Pruner**, **L1**, **ThinkPrune**, **s1** | [`arXiv:2412.21187`](https://arxiv.org/abs/2412.21187); [`arXiv:2501.12570`](https://arxiv.org/abs/2501.12570); [`arXiv:2503.04697`](https://arxiv.org/abs/2503.04697); [`arXiv:2504.01296`](https://arxiv.org/abs/2504.01296); [`arXiv:2501.19393`](https://arxiv.org/abs/2501.19393) | Length-controlled CoT pruning (`O1-Pruner`, `ThinkPrune`), budget-conditioned RL (`L1`), and curated compact high-signal CoT (`s1`). | Mandates capping **Track 3** CoT traces to **200–1,200 tokens** with explicit metric stop-conditions (`ΔN_T, ΔN_2Q, ΔJ` converged → emit `</think>`), eliminating self-doubt bloat from day one. |
| **Least-to-Most** (Zhou et al., ICLR 2023) | [`arXiv:2205.10625`](https://arxiv.org/abs/2205.10625) | Decomposing hard problems into sequential easier subproblems unlocks easy-to-hard length generalization. | Directly underpins **Track 4** sliding-window (`20–60g`) local re-optimization + stitch-back verification on `120–240g+` circuits. |

---

### 1.3 Pillar C: Quantum Computing, Circuit Compilation & Equivalence-Preserving Augmentation

| Work & Venue | Citation / Link | Core Mechanism / Artifact | Relevance to Our V2 Pipeline |
|---|---|---|---|
| **Qiskit Code Assistant** & **Quantum Verifiable Rewards** (Dupuis et al., IBM, 2024–2025) | [`arXiv:2405.19495`](https://arxiv.org/abs/2405.19495); [`arXiv:2508.20907`](https://arxiv.org/abs/2508.20907) | Domain CPT on Qiskit + DPO/GRPO using **simulator/execution-verifiable rewards** to eliminate deprecated APIs and maximize pass@1 on Qiskit HumanEval (`arXiv:2406.14712`). | Validates our CPT → SFT → Execution-RLVR loop and strict `qiskit==2.6.3` AST/runtime filtering in **Track 5**. |
| **QCircuitNet / QCircuitBench** (Yang et al., 2024) & **QuanBench / QuanBench+** (2025–2026) | [`arXiv:2410.07961`](https://arxiv.org/abs/2410.07961); [`arXiv:2510.16779`](https://arxiv.org/abs/2510.16779); [`arXiv:2604.08570`](https://arxiv.org/abs/2604.08570) | Large-scale OpenQASM 3.0 & multi-SDK (Qiskit/PennyLane/Cirq) benchmarks with automated verification. | Strictly isolated in `eval_isolated`; defines our OOD target distribution (OpenQASM 3.0, `cz`, custom oracles, cross-SDK alignment) that **Tracks 1 & 5** bridge *without touching eval records*. |
| **quantum-api-drift** & **Qiskit Code Migration with LLMs** (2026) | [`arXiv:2607.04072`](https://arxiv.org/abs/2607.04072); [`arXiv:2606.20173`](https://arxiv.org/abs/2606.20173) | Quantifies catastrophic LLM failure across Qiskit `0.43 → 1.3 → 2.0` breaking changes (`execute`, `Aer`, `BasicAer`, `BackendV1`, `SamplerV1→V2`); benchmarks doc-guided migration. | Directly motivates **Track 5B**: deterministic Qiskit `0.x/1.x → 2.x` migration bug-fix pairs verified by live execution in `qiskit 2.6.3`! |
| **KetGPT** (Apak et al., 2024) | [`arXiv:2402.13352`](https://arxiv.org/abs/2402.13352) | Transformer-based augmentation of realistic OpenQASM circuits to avoid random-Haar/QV artificiality. | Confirms random Quantum Volume circuits (e.g., `71.5M` DasAtom QV noise) fail to teach real algorithmic gate structures. *(Note: KetGPT upstream repo is AGPL-3.0; never include in Tier-1.)* |
| **Agent-Q** (Jern et al., 2025) & **QUASAR** (2025) | [`arXiv:2504.11109`](https://arxiv.org/abs/2504.11109); [`arXiv:2510.00967`](https://arxiv.org/abs/2510.00967) | **Agent-Q**: synthesizes 14,000+ valid **OpenQASM 3.0** circuits for LLM fine-tuning. **QUASAR**: agentic RL for OpenQASM 3.0 with hierarchical simulator equivalence rewards. | Validates OpenQASM 3.0 synthetic scaling (**Track 1**) and hierarchical equivalence + cost-reduction rewards for **Stage 5 RLVR**. |
| **AlphaTensor-Quantum** (Ruiz et al., DeepMind, 2024/2025) & **RL + Commutation-and-Reduction** (Tao et al., 2026) | [`arXiv:2402.14396`](https://arxiv.org/abs/2402.14396); [`arXiv:2608.19103`](https://arxiv.org/abs/2608.19103) | Tensor-factorization RL for T-count minimization; combining RL with deterministic commutation-and-reduction scales Clifford+T/CNOT optimization beyond training sizes. | Directly validates pairing **Track 4** commuting-layer permutations + **Track 3** algebraic phase-polynomial / commutation reductions. |
| **Formal Compilers & Verifiers**: **PyZX**, **MQT QCEC/Bench/QMAP**, **Quartz**, **QUESO**, **VOQC**, **TKET**, **Nam**, **Feynman**, **Stim**, **OpenQASM 3** | [`arXiv:1904.04735`](https://arxiv.org/abs/1904.04735); [`arXiv:1903.10477`](https://arxiv.org/abs/1903.10477); [`arXiv:2509.20663`](https://arxiv.org/abs/2509.20663); [`arXiv:2004.08420`](https://arxiv.org/abs/2004.08420); [`arXiv:2208.12820`](https://arxiv.org/abs/2208.12820); [`arXiv:2204.13719`](https://arxiv.org/abs/2204.13719); [`arXiv:2301.11935`](https://arxiv.org/abs/2301.11935); [`arXiv:2204.09033`](https://arxiv.org/abs/2204.09033); [`arXiv:2211.09691`](https://arxiv.org/abs/2211.09691); [`arXiv:1912.02250`](https://arxiv.org/abs/1912.02250); [`arXiv:2003.10611`](https://arxiv.org/abs/2003.10611); [`arXiv:1710.07345`](https://arxiv.org/abs/1710.07345); [`arXiv:1303.2042`](https://arxiv.org/abs/1303.2042); [`arXiv:2103.02202`](https://arxiv.org/abs/2103.02202); [`arXiv:2104.14722`](https://arxiv.org/abs/2104.14722) | Formal equivalence checking (`QCEC`, ZX, Stim tableau), verified rewrite rule discovery (`Quartz`/`QUESO`/`VOQC`), ZX T-count optimization (`PyZX`), neutral-atom routing (`QMAP`, `Enola` [`arXiv:2405.06183`](https://arxiv.org/abs/2405.06183), `DasAtom` [`arXiv:2408.08288`](https://arxiv.org/abs/2408.08288), `ZAC` [`arXiv:2411.11784`](https://arxiv.org/abs/2411.11784)). | Provides the **100% mathematically sound synthesis & verification engines** for Tracks 1–5. |
| **Internal Team Assets**: **LuWu**, **GraftQ**, **End-to-End ML ZX** | `arXiv:2612.04231v2` (LuWu); `arXiv:2611.35822` (GraftQ); `arXiv:2612.07437` (E2E ML ZX) | **LuWu**: ZX-calculus bounded-excursion compiler with construction-preserving equivalence; **GraftQ**: SFT+MaxRL circuit optimization; **E2E ML ZX**: learned ZX graph simplification. | **LuWu** serves as a crown-jewel deterministic trace generator in **Track 3** alongside PyZX/Qiskit O3/peephole, giving genuine super-Qiskit optimization trajectories! |

---

## 2. Universal Verification & Anti-Leakage Infrastructure (Shared Across All Tracks)

Before detailing Tracks 1–6, every synthetic record emitted to `~/run/yhj/ai4s_corpus/synthetic_v2/<track_id>/records.jsonl.zst` MUST satisfy **four non-negotiable engineering invariants**.

### 2.1 Tiered Deterministic Equivalence Oracle (`verify_circuit_equiv`)

No circuit transformation in Tracks 1–4 is ever accepted on compiler trust alone. Every `(C_in, C_out)` pair passes a **size- and gate-set-adaptive verification ladder** (all thresholds run in milliseconds on CPU):

| Tier | Circuit Regime | Exact Deterministic Oracle | Global Phase & Tolerance | Failure Action |
|---|---|---|---|---|
| **V-L1** | Pure Clifford (`{H, S, Sdg, X, Y, Z, CX, CZ, SWAP}`), $n \le 100$ | **Stabilizer Tableau Equivalence** via `stim.Tableau.from_circuit` (or `qiskit.quantum_info.Clifford`): verify $T(C_{\text{in}}) = T(C_{\text{out}})$ identically (exact symplectic + sign equality). | Exact (algebraic, 0 numerical error) | Reject record |
| **V-L2** | Universal / Clifford+T / Parameterized, $n \le 10$ | **Exact Unitary Matrix Equivalence** via `qiskit.quantum_info.Operator(C_in).equiv(Operator(C_out))` (checks $\|e^{i\phi} U_{\text{in}} - U_{\text{out}}\|_F < 10^{-8}$ up to global phase $\phi$). | Global-phase invariant, $\epsilon = 10^{-8}$ | Reject record |
| **V-L3** | Universal / Clifford+T, $10 < n \le 24$ | **Hybrid Formal + Randomized Probe**: (1) `mqt.qcec.verify(C_in, C_out)` (DD + ZX equivalence, `timeout=5s`) if `mqt.qcec` installed, OR `pyzx` `g = C_in.adjoint() + C_out; full_reduce(g)` checking identity graph; **AND** (2) `K=8` deterministic Haar/computational-basis statevector probes ($n \le 20$) verifying $|\langle \psi_k | U_{\text{out}}^\dagger U_{\text{in}} | \psi_k \rangle| > 1 - 10^{-9}$. | Global-phase invariant, $\epsilon = 10^{-9}$ | Reject if unconfirmed |
| **V-L4** | Large circuits ($n > 24$) or Windowed Slicing | **Construction-Preserving Local Proof**: Only accept rewrites composed of (a) individually V-L1/V-L2-verified local subcircuit windows (`20–60g`, active qubit support $k \le 10$ verified exactly on the active subspace!), (b) **LuWu** construction-preserving ZX rewrites, or (c) exact gate-by-gate basis macro substitution (`CX = (I⊗H) CZ (I⊗H)`). | Exact by mathematical induction over window support | Reject any uncertified global pass |
| **V-Code** | Python / Qiskit 2.x / Bloqade / PennyLane snippets | **AST + Live Sandbox Execution** inside `~/run/yhj/envs/ai4s-data` (`qiskit 2.6.3`, `pennylane 0.45.1`): `ast.parse` + legacy 0.x symbol denylist (`qasm_simulator`, `Aer.get_backend`, `BasicAer`, `IBMQ`, `execute(`, `assemble(`, `qiskit.aqua`, `qiskit.extensions`) + isolated subprocess run (`timeout=10s`, `RLIMIT_AS=2GiB`, exit code `0`). | Zero deprecation warnings / zero errors | Reject record |

### 2.2 Dual-Layer Anti-Leakage Firewall (V1 `eval_isolated` + `qco_scaling` V1 `eval_hashes.json`)

Synthetic augmentation introduces a subtle **indirect leakage hazard**: transforming an eval circuit (via QASM 2↔3 conversion, qubit permutation, or slicing a subwindow) can evade raw string hashing! Therefore, **anti-leakage runs at TWO points — Pre-Seed Filtering AND Post-Synthesis Decontamination**:

1. **Pre-Seed Source & Holdout Exclusion (BEFORE any augmentation runs)**:
   - **Never read from `eval_isolated/`** (`qcircuitbench`, `qiskit_humaneval`, `quanbench_plus`, `quantum_api_drift`, `general_antiforgetting_eval_suite`).
   - **Load `qco_scaling` locked `eval_hashes.json`** (from `sczc457:~/run/yhj/qco_scaling/`, read-only) AND extract:
     - Exact normalized circuit hashes & raw SHA256s;
     - Register-alpha-canonical QASM fingerprints (`pipeline.dedup_decontam.normalize_qasm_for_fingerprint`);
     - **Benchmark basename & family blocklist**: exclude `qwalk` (holdout H01) AND **any `feynman_circuits` circuit whose canonical hash or benchmark stem appears in `qco_scaling` Feynman OOD eval!** (Critical safeguard: `feynman_circuits` has only `59` V1 records and our companion experiment explicitly evaluates Feynman OOD; any Feynman eval file MUST be held out *before* Tracks 1/3/4 slice or rewrite `feynman_circuits`!)
2. **Post-Synthesis 5-Layer Decontamination (AFTER generation, BEFORE landing in `synthetic_v2/`)**:
   - Run full existing `pipeline/dedup_decontam.py` 4-layer check against all `56,549` records in `eval_isolated/` (exact SHA256, 13-gram shingles, normalized code/function hashes, register-alpha-canonical QASM fingerprint).
   - **NEW Layer 5 — Structural/Permutation-Invariant Circuit Fingerprint**: For every synthesized input/output/window QASM circuit in Tracks 1–4, compute a **canonical WL/topological gate-histogram + normalized 2Q-interaction-graph hash** `(num_active_qubits, sorted_gate_type_multiset, sorted_qubit_degree_sequence, canonical_depth_layers_hash)` and check against both `eval_isolated/qcircuitbench` and `qco_scaling/eval_hashes.json`. Any match triggers exact `V-L1/V-L2` equivalence check against colliding eval circuits and immediate quarantine if equivalent up to qubit permutation!
3. **Strict License Tier Hygiene (Commercial Tier-1 vs. Research Tier-2)**:
   - Every synthetic record inherits the **strictest license** of its seed(s) in `record.license` and records `lineage.parent_id` + `lineage.seed_source_ids`.
   - **Core Tracks 1–5 draw seeds EXCLUSIVELY from Tier-1 Permissive sources** (`MIT`, `Apache-2.0`, `BSD-2/3-Clause`, `CC-BY-4.0` including the `715` reclaimed `CC-BY-4.0` records of `arxiv_quant_ph_compilation_papers`), **NEVER** from Tier-2 copyleft/research shards (`mnisq_circuits` `CC-BY-SA-4.0`, `quantum_computing_stackexchange` `CC-BY-SA-4.0`, `pennylane_datasets` mixed/KetGPT `AGPL-3.0`, or `arXiv-nonexclusive`). Thus **100% of Core Tracks 1–5 are cleared for domestic trillion-scale commercial joint pre-training!**

### 2.3 Unified V2 Schema Alignment & Paracloud `sczc457` Safety Guardrails

- Every synthetic shard conforms strictly to [`schemas/record_schema.json`](../schemas/record_schema.json) (`additionalProperties: false`, 18 universal keys), adding structured metadata under `quality_signals.verification` (`oracle_tier`, `verified: true`, `metrics_before`, `metrics_after`, `delta_j`) and `lineage` (`synthesis_track`, `generator_version`, `seed_source_ids`, `seed_parent_ids`).
- **Paracloud `sczc457` Hard Safety Rules**:
  - `~` has only `31 MiB` free → **0 bytes written to `~`**. Every script sources `~/run/yhj/ai4s_corpus/env.sh` (`TMPDIR`, `HF_HOME`, `PIP_CACHE_DIR`, `XDG_CACHE_HOME` under `~/run/yhj/`).
  - Never modify V1 `~/run/yhj/ai4s_corpus/final/` or `~/run/yhj/qco_scaling/` or `~/run/yhj/envs/qco/`.
  - Write all synthetic outputs into `~/run/yhj/ai4s_corpus/synthetic_v2/<track_id>/` using `AtomicJsonlWriter` (`.jsonl.zst`) with `provenance.json` + SHA256 checksums.

---

## 3. Six-Track Paper-Backed Augmentation Architecture

```mermaid
flowchart LR
    V1["V1 Clean Tier-1 Seeds (Filtered vs eval_hashes & eval_isolated)"]
    T1["Track 1: Multi-Dialect & Neutral-Atom Parallelism (QASM2 ↔ QASM3 ↔ NA-CZ ↔ Clifford+T)"]
    T2["Track 2: Algebraic Axiom Micro-Curriculum + Contrastive Refutation & Bug-Fix"]
    T3["Track 3: Multi-Compiler Verifiable Causal Rewrites & Compact Step-CoT (200-1200 tok)"]
    T4["Track 4: Windowed 20-60g Subcircuit Slicing & Structural Perturbation"]
    T5["Track 5: Deterministic Cross-Modal Linking, Qiskit 2.x Migration & EN-ZH Bridges"]
    T6["Track 6 (Opt): Grounded Local LLM WRAP/EntiGraph Prose (Isolated Ablation Shard)"]
    OR["Deterministic Verifiers (Stim / Operator / QCEC / PyZX / Qiskit 2.6 Sandbox)"]
    DL["Dual Anti-Leakage Firewall (eval_isolated + qco_scaling eval_hashes + Perm-Hash)"]
    S1["Stage 1-3 CPT / Mid-Train / Vendor Drop"]
    S4["Stage 4 CoT-SFT"]
    S5["Stage 5 RLVR Prompts & Verifier"]

    V1 --> T1 & T3 & T4 & T5 & T6
    T2 --> OR
    T1 & T3 & T4 & T5 & T6 --> OR --> DL
    DL --> S1 & S4 & S5
```

---

### Track 1: Multi-Dialect & Hardware-Native Equivalence Parallelism

- **Paper Inspiration**:
  - *Physics of Language Models: Part 3.1* (Allen-Zhu & Li, [`arXiv:2309.14316`](https://arxiv.org/abs/2309.14316)) — multi-view representation alignment is required for cross-format parametric extraction.
  - *Agent-Q* (Jern et al., [`arXiv:2504.11109`](https://arxiv.org/abs/2504.11109)) & *QUASAR* ([`arXiv:2510.00967`](https://arxiv.org/abs/2510.00967)) — OpenQASM 3.0 synthetic scaling closes the severe QASM 2→3 pre-training gap.
  - *OpenQASM 3* (Cross et al., [`arXiv:2104.14722`](https://arxiv.org/abs/2104.14722)), *MQT Bench* ([`arXiv:2204.13719`](https://arxiv.org/abs/2204.13719)), *Enola* ([`arXiv:2405.06183`](https://arxiv.org/abs/2405.06183)) / *ZAC* ([`arXiv:2411.11784`](https://arxiv.org/abs/2411.11784)).
- **Target Pathology Cured**: **P1** (Train `98.03%` QASM 2.0 / `0.25%` `cz` vs. `QCircuitBench` `100%` QASM 3.0 / `8.90%` `cz`) + **P5** (lack of neutral-atom native gate-set representation).
- **Exact Input Sources (Tier-1 Permissive Only, Stratified & Capped)**:
  - `mqt_bench` (`901` alg/indep circuits — excluding `qwalk`)
  - `hamlib` (stratified sample `2,500` of `5,363` circuits across Hamiltonian families, $n \le 24$, $\le 400$ gates)
  - `queko_benchmark` (stratified `600` of `890` circuits, capped $\le 500$ gates)
  - `nwqbench` (`98` circuits, non-overlong or sliced via Track 4)
  - `feynman_circuits` (ONLY non-eval-held-out circuits after `eval_hashes.json` exclusion)
  - `quspect_arxiv_circuits` (`54` QASM + structured circuits), `baqis_zap` (`168` non-overlong), `dasatom` (strictly **non-QV** algorithmic circuits only — `0` random Quantum Volume!), `ucla_vast_zac` (`16`), `qaoakit` (`868` synthesized QAOA circuits), `mqt_qmap` (non-overlong $\le 500$ gates).
  - **Plus programmatic algorithmic oracle/Grover/QFT/QPE/BV/Simon/W-state/GHZ generator** (`3,000` parameterized clean circuits for $n \in [3, 18]$ with custom `gate oracle ...` and `gate diffuser ...` blocks in OpenQASM 3.0!) — directly closing the **123.4× Grover** and **5.2× `CUSTOM_ORACLE`** train-vs-eval algorithm-family gaps observed in `algorithm_families.csv`, using fresh random target bitstrings/marked states disjoint from `QCircuitBench`!
- **Exact Synthesis Spec (4 Parallel Equivalent Views)**:
  For each clean seed circuit $C$ (filtered to $2 \le n \le 24$ active qubits, $8 \le |C| \le 400$ gates):
  1. **View A — Canonical OpenQASM 2.0** (`qreg q[n];`, standard `qelib1.inc`).
  2. **View B — Idiomatic OpenQASM 3.0** (`OPENQASM 3.0; include "stdgates.inc"; qubit[n] q;`, using modern `ctrl @ ...`, `inv @ ...`, `gate` definitions, and clean `qiskit.qasm3.dumps` canonicalization + round-trip parse check).
  3. **View C — Neutral-Atom Native `{CZ, Rx, Ry, Rz}` (and Phased-X/Rydberg `CZ + U(θ,φ)` variant)** via `qiskit.transpile(qc, basis_gates=['cz', 'rx', 'ry', 'rz'], optimization_level=1)` emitted in **OpenQASM 3.0** (pushes train `cz` 2Q share from `0.25%` toward `~28–35%`!).
  4. **View D — Compact Clifford+T DSL** (for Clifford+T-exact or Solovay-Kitaev/exact-decomposed circuits): ultra-compact canonical token format (`H q0; CX q0 q1; T q1; TDG q0; S q1; CZ q0 q2;` — aligns directly with `qco_scaling` DSL and cuts BPE token bloat by ~40% vs verbose QASM!).
  - Emit **two record formats**:
    - **CPT Parallel Rosetta Documents** (`split_role="train_pretrain"`, `modality="circuit_qasm"`, `stage_tag="stage_2_neutral_atom"`): paired `OpenQASM 2.0 ↔ OpenQASM 3.0 ↔ Neutral-Atom {CZ, Rx, Ry, Rz} ↔ Clifford+T DSL` blocks with deterministic gate-count/depth/2Q-ratio summary header.
    - **SFT Translation/Rebasing Tasks** (`split_role="train_sft"`, `modality="qa_benchmark"`, `stage_tag="stage_4_sft"`): e.g., *"Convert this OpenQASM 2.0 circuit to OpenQASM 3.0 targeting a neutral-atom Rydberg `{cz, rx, ry, rz}` native gate set, preserving unitary equivalence up to global phase."*
- **Deterministic Verification Oracle**: `V-L1` (Clifford `stim.Tableau`) / `V-L2` (`Operator.equiv`, $n \le 10$) / `V-L3` (`mqt.qcec` + `pyzx` + 8 statevector probes, $10 < n \le 24$) + strict `qiskit.qasm3.loads` round-trip syntax validation on every OpenQASM 3.0 output. **100% pass required.**
- **Anti-Leakage Check**: Pre-seed exclusion against `eval_isolated` & `qco_scaling/eval_hashes.json` + post-synthesis 5-layer decontamination (including permutation-invariant circuit hash).
- **Target Volume**: `~18,000` parallel CPT docs + `~6,000` SFT rebasing pairs = **`~24,000` records / `~18.0M` exact Qwen3 tokens** (est. `~10.5M` heuristic tokens).
- **Overnight Execution on `sczc457`**: Pure CPU (`32–48` workers via `multiprocessing`, `nice -n 19`), est. **25–45 min**, Peak RAM `< 16 GiB`, disk `< 80 MiB` `.jsonl.zst`.
- **Training Stage Consumers**: `Stage 1/2 CPT` (Rosetta docs), `Stage 3 Decay` (high-density QASM3 + NA-CZ subset), `Stage 4 SFT` (dialect/basis translation pairs), `Vendor Tier-1 Drop` (full Rosetta docs).

---

### Track 2: Algebraic Axiom Micro-Curriculum + Contrastive False-Identity Refutation

- **Paper Inspiration**:
  - *Physics of Language Models: Part 2.2: How to Learn From Mistakes* (Ye, Xu, Li, Allen-Zhu, [`arXiv:2408.16293`](https://arxiv.org/abs/2408.16293)) — embedding synthetic error→detection→correction ("retry") trajectories during pre-training/mid-training strictly beats clean-only data.
  - *Critique Fine-Tuning (CFT)* (Wang, Yue, Chen, [`arXiv:2501.17703`](https://arxiv.org/abs/2501.17703)) — learning to critique flawed derivations beats pure imitation.
  - *Phi-4* (Abdin et al., [`arXiv:2412.08905`](https://arxiv.org/abs/2412.08905)) — structured STEM micro-exercises; *Quartz* ([`arXiv:2204.09033`](https://arxiv.org/abs/2204.09033)) & *QUESO* ([`arXiv:2211.09691`](https://arxiv.org/abs/2211.09691)) — formally verified algebraic rewrite rulesets.
  - *SCoRe* (Kumar et al., [`arXiv:2409.12917`](https://arxiv.org/abs/2409.12917)) — keep SFT focused on crisp atomic error spotting & deterministic repair (reserve multi-turn self-correction RL for Stage 5).
- **Target Pathology Cured**: **P2** (eliminates `Qwen3-8B`'s exact empirical hallucinations: $Y^2=Z$, $(T^\dagger)^2=S$, $Z\cdot S = Z^3 = Z$, $H\cdot S\cdot H = Z$, `CX;T;CX` confusion) and **P3** (builds instant algebraic certainty so `<think>` stops second-guessing trivial identities 25 times!).
- **Exact Input Sources**: **Zero external scraping needed — 100% programmatic exact unitary/symbolic generator** (MIT/Apache-2.0 clean, Tier-1 Permissive), grounded in the formal Clifford+T, Pauli, CZ/Neutral-Atom, Phase-Polynomial, and ZX-calculus axiom catalogs (plus verified rule tables from `pyzx_and_quizx`, `deepmind_formal_quantum`, and `Quartz`/`VOQC` literature).
- **Exact Synthesis Spec (4 Structured Exercise Families)**:
  1. **Family 2A — Atomic Single- & Two-Qubit Algebraic Axiom Drills (`12,000` recs)**:
     - Exact matrix + Bloch-sphere + phase-exponent verification for the full single-qubit Clifford+T group ($\langle H, S, T \rangle$ up to length 6) and 2-qubit Clifford+T templates:
       - Pauli involutions & products: $X^2=Y^2=Z^2=I$, $XY=iZ$, $YX=-iZ$, $XZ=-iY$, $HXH=Z$, $HZH=X$, $HYH=-Y$.
       - $Z$-axis cyclic group $\mathbb{Z}_8$ (exponent mod 8 in units of $\pi/4$!): $T^2 = S$, $(T^\dagger)^2 = S^\dagger$ (**NOT $S$!**), $S^2 = Z$, $(S^\dagger)^2 = Z$, $Z\cdot S = S^3 = S^\dagger$ (**NOT $Z$!**), $Z\cdot T = T^5 = S^\dagger T^\dagger$, $T\cdot T^\dagger = I$, $S\cdot T = T^3$, $T^8 = I$.
       - Hadamard conjugation (explicitly separating Clifford vs non-Clifford!): $HSH \neq Z$ (instead $HSH = e^{i\pi/4} R_x(\pi/2) = \sqrt{X}$ up to global phase, and $HSHSH = e^{i\pi/4} S^\dagger H S^\dagger$ — Euler/Braiding relation!).
       - 2-qubit conjugation & basis switching: $(I\otimes H)\,\text{CX}_{0,1}\,(I\otimes H) = \text{CZ}_{0,1}$, $(H\otimes H)\,\text{CX}_{0,1}\,(H\otimes H) = \text{CX}_{1,0}$, $\text{CX}_{0,1}\text{CX}_{1,0}\text{CX}_{0,1} = \text{SWAP}_{0,1}$, $\text{CZ}_{0,1} = \text{CZ}_{1,0}$.
       - Commutation laws: $Z$ commutes with $\text{CX}$ control & $\text{CZ}$ both qubits; $X$ commutes with $\text{CX}$ target; $Z$ pushed through $\text{CX}$ target spawns $Z\otimes Z$; $X$ pushed through $\text{CX}$ control spawns $X\otimes X$; **$T$ commutes with $\text{CX}$ control, NOT target**; phase gadgets `CX(a,b); Rz(θ,b); CX(a,b)` equal $\exp(-i\frac{\theta}{2} Z_a Z_b)$ (**NOT** controlled-$R_z$! Controlled-$T$ requires $T(a)\,T(b)\,\text{CX}(a,b)\,T^\dagger(b)\,\text{CX}(a,b)$!).
       - Phase-polynomial & CNOT-dihedral parity-table synthesis (`Amy et al., arXiv:1303.2042`) + ZX spider fusion, color-change, and local complementation (`PyZX`).
  2. **Family 2B — Contrastive "Spot the Algebra Bug & Refute" (CFT Format, `10,000` recs)**:
     - Explicitly construct **adversarial false-identity claims** sampled directly from our empirical `Qwen3-8B` error taxonomy AND automated mutations (sign flips `T↔Tdg`, `S↔Sdg`, wrong conjugation target/control, false commutation `CX;T(target);CX == T(target)`, wrong $Y^2=Z$, missing $Z$-kickback, invalid global-vs-relative phase cancellation).
     - Each record gives: (a) the **Flawed Claim / Proposed Rewrite**, (b) **Counterexample Proof** (exact computational-basis or $|+\rangle$ state evaluation showing $U_{\text{bad}}|\psi\rangle \neq e^{i\phi} U_{\text{orig}}|\psi\rangle$, plus Frobenius distance / fidelity gap), (c) **Exact Algebraic Diagnosis** (which axiom was violated), and (d) **Verified Correct Rewrite**.
  3. **Family 2C — Autoregressive "Retry / Mid-Step Self-Catch" Traces (`6,000` recs, *Allen-Zhu Part 2.2* style)**:
     - Compact 150–400 token CPT/Mid-training derivations where a solver briefly considers a tempting false shortcut (e.g., *"Wait: check whether $(T^\dagger)^2 = S$. Exponent of $T^\dagger$ is $-\pi/4$, so $2\times(-\pi/4)=-\pi/2 \Rightarrow S^\dagger \neq S$. Correcting: use $S^\dagger$."*), **verifies algebraically in 1 line, and immediately resolves without looping!** Directly inoculates against both algebraic bugs AND infinite `"Wait..."` loops.
  4. **Family 2D — Multi-Step Gate-Sequence Simplification Composition (`8,000` recs)**:
     - 3-to-8 gate micro-circuits on 1–4 qubits composed from verified identities + randomized distractors, asking for canonical minimal form + exact unitary proof.
- **Deterministic Verification Oracle**: **100% `V-L2` (`qiskit.quantum_info.Operator` exact $2^n \times 2^n$ matrix verification, $n \le 4$)** — for every positive identity, assert `Operator(lhs).equiv(Operator(rhs)) == True`; for every negative/buggy claim in Family 2B/2C, assert `Operator(lhs).equiv(Operator(bad)) == False` AND verify the explicit counterexample witness $|\psi\rangle$ satisfies $|\langle \psi | U_{\text{bad}}^\dagger U_{\text{lhs}} | \psi \rangle| < 0.99$! **0% hallucination is mathematically guaranteed.**
- **Anti-Leakage Check**: Purely programmatic micro-identities ($n \le 4$, $\le 12$ gates); still run through post-synthesis 5-layer decontamination against `eval_isolated` & `eval_hashes.json` (excluding any trivial exact overlap).
- **Target Volume**: `~36,000` records = **`~13.5M` exact Qwen3 tokens** (est. `~11.0M` heuristic tokens — high text/math density, low QASM bloat!).
- **Overnight Execution on `sczc457`**: Pure CPU (`16–32` workers), est. **10–15 min**, Peak RAM `< 4 GiB`, disk `< 30 MiB` `.jsonl.zst`.
- **Training Stage Consumers**: `Stage 2 Mid-training` (Families 2A + 2C + 2D as dense math/algebra CPT), `Stage 3 Decay` (all 4 families), `Stage 4 SFT` (Families 2B + 2D as crisp Q&A/critique), `Vendor Tier-1 Drop` (Families 2A + 2B + 2D formatted as textbook exercises).

---

### Track 3: Multi-Compiler Verifiable Causal Rewrites & Compact Step-by-Step CoT Traces

- **Paper Inspiration**:
  - *rStar-Math* (Guan et al., ICML 2025, [`arXiv:2501.04519`](https://arxiv.org/abs/2501.04519)) & *Math-Shepherd* ([`arXiv:2312.08935`](https://arxiv.org/abs/2312.08935)) — process-verified step-by-step CoT enables small models (`1.7B–8B`) to master complex symbolic search without frontier distillation.
  - *Lean-STaR* ([`arXiv:2407.10040`](https://arxiv.org/abs/2407.10040)) & *DeepSeek-Prover-V1.5/V2* ([`arXiv:2408.08152`](https://arxiv.org/abs/2408.08152), [`arXiv:2504.21801`](https://arxiv.org/abs/2504.21801)) — interleaving concise reasoning rationale with kernel-verified formal rewrite tactics.
  - *Why Do Reasoning Models Loop?* (Pipis et al., [`arXiv:2512.12895`](https://arxiv.org/abs/2512.12895)), *O1-Pruner* ([`arXiv:2501.12570`](https://arxiv.org/abs/2501.12570)), *L1* ([`arXiv:2503.04697`](https://arxiv.org/abs/2503.04697)), *ThinkPrune* ([`arXiv:2504.01296`](https://arxiv.org/abs/2504.01296)), *OctoThinker* ([`arXiv:2506.20512`](https://arxiv.org/abs/2506.20512)) — strictly bounded, convergent CoT (`200–1,200` tokens) with clear termination signals eliminates `wait`-loops and stabilizes downstream RLVR.
  - **Team Assets**: **LuWu** (`arXiv:2612.04231v2`, bounded-excursion ZX compiler) + **GraftQ** (`arXiv:2611.35822`, SFT+MaxRL cost objective $J$) + **PyZX** ([`arXiv:1903.10477`](https://arxiv.org/abs/1903.10477)) + **Nam et al.** ([`arXiv:1710.07345`](https://arxiv.org/abs/1710.07345)).
- **Target Pathology Cured**: **P3** (replaces shallow 2-sentence `sft_cot.jsonl` summary template AND cures `Qwen3-8B`'s `24.7` wait-loop / `0/20` unclosed `</think>` failure by teaching exact, bounded, step-verified causal derivations!).
- **Exact Input Sources (Tier-1 Permissive Only + Track 4 Subcircuit Windows)**:
  - Clean Tier-1 circuits ($3 \le n \le 16$, $15 \le |C| \le 180$ gates) from `mqt_bench`, `hamlib`, `queko_benchmark`, `nwqbench`, `quspect_arxiv_circuits`, `qaoakit`, non-eval `feynman_circuits`, `baqis_zap`, and **Track 4 extracted 20–60g windows** from large circuits (`feynman_circuits`, `hamlib`, `mqt_qmap`, `nwqbench`, `queko_benchmark`) + programmatic Clifford+T random-structured synthesis circuits (phase-polynomial + Toffoli/adder + Grover/QFT building blocks, strictly disjoint from `eval_hashes.json`).
- **Exact Multi-Compiler Verifiable Trace Generation Algorithm**:
  For each input circuit $C_0$, compute baseline cost vector $(N_T, N_{2Q}, N_{\text{1Q}}, \text{depth}, J)$ where the composite compilation cost $J$ matches `qco_scaling` (e.g., Clifford+T fault-tolerant cost $J_{\text{FT}} = \alpha N_T + \beta N_{2Q} + \gamma N_{\text{tot}}$ AND NISQ/Neutral-Atom cost $J_{\text{NA}} = w_{\text{CZ}} N_{\text{CZ}} + w_{\text{1Q}} N_{\text{1Q}} + w_d \cdot \text{depth}$). Run a **4-engine deterministic compiler portfolio** and decompose the winning transformation into **explicit atomic verified steps** $C_0 \to C_1 \to \dots \to C_k$:
  1. **Engine 1 — Instrumented Local Peephole & Commutation-Reduction Engine (Python)**:
     - Explicitly logs every atomic rule firing with qubit coordinates and line indices: `[Step i] Rule: Commute Rz(q2) past CX(q2,q4) (control commutes with Z-axis) → Fuse T(q2)+T(q2) = S(q2) → Cancel CX(q1,q2)·CX(q1,q2) = I | ΔN_T = -2, ΔN_2Q = -2, ΔJ = -X`.
  2. **Engine 2 — PyZX Phase-Teleportation / Spider-Fusion Pass (`pyzx.full_reduce` / `teleport_reduce` + `extract_circuit`)**:
     - Logs exact ZX rewrite telemetry: phase-gadgets merged, non-Clifford spiders fused, Clifford spiders eliminated, circuit extraction pass, plus post-extraction peephole cleanup. Keeps trace ONLY when $\Delta J < 0$ (strict improvement over input AND verified equivalent!).
  3. **Engine 3 — Qiskit O3 Transpiler Pass-by-Pass Inspector (`qiskit.transpile(..., optimization_level=3, callback=...)`)**:
     - Hooks Qiskit's PassManager callback to capture every non-no-op pass (`InverseCancellation`, `CommutativeCancellation`, `Optimize1qGatesDecomposition`, `Collect2qBlocks` + `ConsolidateBlocks`) with exact before/after gate deltas!
  4. **Engine 4 — LuWu Bounded-Excursion ZX Compiler (`sczc457:~/run/yhj/qco_scaling/`, read-only import if available) & TKET (`pytket` if installed)**:
     - Captures construction-preserving bounded-excursion rewrites that beat Qiskit O3 on Clifford+T T-count and 2Q count!
  - **Best-of-Portfolio + Compact `<think>` Formatting Rule**:
    - Select the lowest-$J$ verified trajectory (plus retain up to 1 distinct Pareto-optimal alternative, e.g., min-$N_T$ vs min-$N_{2Q}$).
    - **Strict Conciseness Envelope (Anti-Overthinking Gate)**: Enforce **`200 <= think_tokens <= 1,200`** (exact Qwen3 tokens). Every `<think>` block follows a **4-part deterministic state machine** with ZERO hedging words (`"Wait"`, `"Hold on"`, `"Let me double check"` = **0 occurrences**):
      1. `Profile`: qubits, gate counts $(N_T, N_{2Q}, N_{\text{tot}}, J_0)$, detected bottleneck patterns (adjacent inverses, commuting phase gadgets, $H$-conjugated `CX`/`CZ`, redundant 1Q runs).
      2. `Atomic Rewrites (Step 1..K, K ≤ 8)`: each step cites the exact axiom/pass, affected qubits/window, and exact delta $(\Delta N_T, \Delta N_{2Q}, \Delta J)$.
      3. `Verification Check`: confirms register preservation, basis validity, and exact metric gain $J_K < J_0$.
      4. `Terminate`: immediately close `</think>` and emit the clean canonical optimized circuit!
    - Also include **~8% "Already-Optimal / Irreducible Certificate" negative examples** (where no compiler improves $J$): teaches the model to recognize near-optimal circuits in `<300` think tokens and return cleanly instead of hallucinating invalid reductions!
- **Deterministic Verification Oracle**:
  - **Step-level verification** (`V-L1` / `V-L2` on every intermediate step $C_{i-1} \equiv C_i$ for $n \le 10$, or on the modified active window for $n > 10$) **AND end-to-end verification** (`V-L1/V-L2/V-L3/V-L4` on $C_0 \equiv C_K$) **AND strict metric check** ($J(C_K) < J(C_0)$ for optimization traces; exact `ΔN_T`, `ΔN_2Q`, `ΔJ` recomputed from parsed `C_0` and `C_K` so logged numbers can NEVER disagree with the actual circuit!).
- **Anti-Leakage Check**: Pre-seed exclusion of `eval_isolated` & `qco_scaling/eval_hashes.json` (incl. held-out Feynman/Easy/Medium/Hard eval circuits!) + post-synthesis 5-layer decontamination on both `C_0` and `C_K`.
- **Target Volume**: `~16,000` verified step-CoT traces (`~12,000` Clifford+T + `~4,000` Neutral-Atom `{CZ, Rx, Ry, Rz}` / OpenQASM 3.0) = **`~17.5M` exact Qwen3 tokens** (avg `~1,090` exact tokens per full prompt+think+output record).
- **Overnight Execution on `sczc457`**: Pure CPU (`32–48` workers), est. **45–90 min**, Peak RAM `< 24 GiB`, disk `< 60 MiB` `.jsonl.zst`.
- **Training Stage Consumers**: `Stage 3 High-Quality Decay` (formatted as plain CPT worked-optimization case studies — OctoThinker Short/Hybrid branch!), `Stage 4 CoT-SFT` (primary `<think>...</think>` supervision replacing the 2-sentence template!), `Stage 5 RLVR` (paired difficulty-bucketed prompt pool with ground-truth compiler reference $J^*$ for reward shaping), `Vendor Tier-1 Drop` (plain-text verified optimization articles).

---

### Track 4: Compositional Windowed Subcircuit Slicing & Equivalence-Preserving Structural Perturbation

- **Paper Inspiration**:
  - *DeepSeek-Prover-V2* (Ren et al., [`arXiv:2504.21801`](https://arxiv.org/abs/2504.21801)) & *Least-to-Most* (Zhou et al., [`arXiv:2205.10625`](https://arxiv.org/abs/2205.10625)) — recursive subproblem slicing unlocks generalization from easy/short instances to hard/long OOD instances.
  - *ProLong* (Gao et al., [`arXiv:2410.02660`](https://arxiv.org/abs/2410.02660)) — breaks the `44.35% >128K` monolithic circuit bottleneck by converting huge unreadable QASM files into context-window-friendly `20–60g` and `60–240g` compositional training units.
  - *RL + Commutation-and-Reduction* (Tao et al., [`arXiv:2608.19103`](https://arxiv.org/abs/2608.19103)) & *AlphaTensor-Quantum* (Ruiz et al., [`arXiv:2402.14396`](https://arxiv.org/abs/2402.14396)) — structural symmetries (qubit permutation, commuting layer reordering, inverse-pair insertion) yield infinite provably equivalent training augmentations without changing the underlying unitary.
- **Target Pathology Cured**: **P4** (directly breaks `1.7B Direct SFT`'s hard `0.0%` wall on Hard `120–240g` circuits & Feynman OOD, AND solves V1's catastrophic `4K` drop retention of `15.64%`!).
- **Exact Input Sources (Tier-1 Permissive Only)**:
  - Large high-value circuits that were previously truncated/dropped at `4K/8K`: `feynman_circuits` (non-eval seeds only!), `hamlib`, `queko_benchmark`, `nwqbench`, `mqt_bench`, `mqt_qmap`, `baqis_zap`, `bqskit` (clean algorithmic subset), `dasatom` (**non-QV** algorithmic subset only!).
- **Exact Synthesis Spec (3 Compositional Generators)**:
  1. **Generator 4A — DAG-Aware Sliding-Window Subcircuit Slicing & Local Re-Optimization (`10,000` recs)**:
     - Parse giant circuits ($120\text{–}50,000$ gates) into a Qiskit `DAGCircuit`.
     - Extract **causally contiguous subcircuit windows** of `20–60` gates spanning `3–10` active qubits (remapping active qubits compactly to `q[0..k-1]` while preserving boundary ordering), deduplicated by canonical DAG hash.
     - Optimize each extracted window with Track 3's compiler portfolio (`V-L1/V-L2` exact verification on $k \le 10$ qubits!), and create **both**:
       - *Standalone Window Rewrites* (feeds Track 3 directly);
       - *Compositional Full-Circuit Patching Traces* on **Medium/Hard (`80–240g`) circuits**: identify 2–4 local reducible windows `[gates i..j]` inside a `120–240g` circuit, optimize each window independently (`<think>` explicitly scopes to `[Window 1: gates 18..54 on {q1,q3,q5}]` → locally verified rewrite → `[Window 2: gates 92..138 ...]` → stitch back full circuit), teaching the model **divide-and-conquer compilation** instead of trying to hold 240 gates in flat working memory!
  2. **Generator 4B — Equivalence-Preserving Structural Perturbation & Symmetry Augmentation (`8,000` recs)**:
     - Given a verified optimal/clean circuit $C^*$, synthesize harder, functionally identical inputs $C_{\text{pert}} \equiv C^*$ via **4 mathematically sound operators**:
       - **Qubit Relabeling ($\pi \in S_n$)**: random wire permutation breaking qubit-index memorization (`q[0]` bias).
       - **DAG Commuting-Gate Permutation**: topological re-linearization shuffling independent/commuting gates across DAG layers (e.g., interleaving commuting `Z/S/T/CZ` gates so reducible pairs are separated by 5–25 intervening gates — directly training **non-local cancellation**!).
       - **Controlled Identity-Mask / Inverse-Pair Obfuscation**: inject exact verified identities ($H \cdot H$, $X \cdot X$, $\text{CX}_{a,b}\text{CX}_{a,b}$, $T \cdot T^\dagger$, $H\,\text{CX}_{a,b}\,H \leftrightarrow \text{CZ}_{a,b}$, conjugated Pauli sandwiches $U P U^\dagger$) and commute half of each pair across 3–15 intervening layers! This produces **exact ground-truth lower bounds** ($C^*$ is provably at least as good as the unperturbed circuit!) at arbitrary target lengths (`60g`, `120g`, `180g`, `240g`)!
       - **Basis-Conjugation Wrapping**: insert local Clifford conjugation pairs ($H\otimes H$, $S\otimes S^\dagger$) across subcircuit boundaries and fuse into neighboring single-qubit layers.
  3. **Generator 4C — Progressive Length-Curriculum Buckets (`60g → 120g → 180g → 240g`)**:
     - Explicitly tag every record in `structured.difficulty_bucket` (`easy_20_60g`, `medium_60_120g`, `hard_120_180g`, `xl_180_240g`) so Stage 4 SFT and Stage 5 RLVR (following OctoThinker's progressive max-length curriculum!) ramp smoothly from `20–60g` up to `240g` without collapsing!
- **Deterministic Verification Oracle**:
  - Every sliced window ($k \le 10$) verified by `V-L1/V-L2` (`Operator.equiv` exact); every patched `80–240g` circuit verified by `V-L4` (construction-preserving local proof + `V-L3` `mqt.qcec`/statevector when $n \le 20$); every obfuscated circuit $C_{\text{pert}} \equiv C^*$ verified by construction AND `V-L1/V-L2/V-L3`.
- **Anti-Leakage Check**: Pre-seed exclusion of `eval_isolated` & `qco_scaling/eval_hashes.json` (especially Feynman eval seeds!) BEFORE slicing/perturbing + post-synthesis 5-layer decontamination including permutation-invariant circuit hash.
- **Target Volume**: `~18,000` records (`~10,000` windowed/compositional patching + `~8,000` obfuscated/length-curriculum `60–240g`) = **`~13.0M` exact Qwen3 tokens** (est. `~7.8M` heuristic tokens).
- **Overnight Execution on `sczc457`**: Pure CPU (`32–48` workers), est. **30–50 min**, Peak RAM `< 16 GiB`, disk `< 50 MiB` `.jsonl.zst`.
- **Training Stage Consumers**: `Stage 2 Mid-training` (sliced windows replacing raw >128K truncation waste), `Stage 4 CoT-SFT` (windowed compositional patching on `120–240g`), `Stage 5 RLVR` (exact difficulty-stratified `60g→240g` prompt curriculum with known $J(C^*)$ oracle baselines!), `Vendor Tier-1 Drop` (clean length-balanced sliced circuits).

---

### Track 5: Deterministic Cross-Modal Linking, Qiskit 2.x Migration Pairs, Neutral-Atom Hardware Q&A & EN↔ZH Scientific Bridges

- **Paper Inspiration**:
  - *EntiGraph* (Yang et al., [`arXiv:2409.07431`](https://arxiv.org/abs/2409.07431)) — deterministic cross-entity linking across isolated source silos multiplies relational knowledge without hallucination.
  - *SWE-smith* (Yang et al., [`arXiv:2504.21798`](https://arxiv.org/abs/2504.21798)) & *quantum-api-drift* ([`arXiv:2607.04072`](https://arxiv.org/abs/2607.04072)) + *Qiskit Code Migration with LLMs* ([`arXiv:2606.20173`](https://arxiv.org/abs/2606.20173)) + *Quantum Verifiable Rewards* (Dupuis et al., [`arXiv:2508.20907`](https://arxiv.org/abs/2508.20907)) — execution-verified SDK migration & bug-fix trajectories cure API drift.
  - *Phi-4 Instruction Reversal* ([`arXiv:2412.08905`](https://arxiv.org/abs/2412.08905)) — artifact → specification synthesis.
  - *Enola* ([`arXiv:2405.06183`](https://arxiv.org/abs/2405.06183)), *ZAC* ([`arXiv:2411.11784`](https://arxiv.org/abs/2411.11784)), *DasAtom* ([`arXiv:2408.08288`](https://arxiv.org/abs/2408.08288)), *MQT QMAP* ([`arXiv:2301.11935`](https://arxiv.org/abs/2301.11935)).
- **Target Pathology Cured**: **P5** (F3 neutral-atom `93.2%` generic-QASM dilution; `quantum_api_drift` Qiskit `0.x → 2.x` failures; `0.030%` Chinese scientific share; lack of cross-modal Circuit↔Code↔Spec↔Hardware reasoning).
- **Exact Input Sources (Tier-1 Permissive Only)**:
  - `openqasm3_and_qir_spec` (`220` recs)
  - `qiskit_transpiler_migration_docs` (`1,600` recs) & `ibm_qiskit_core` (`3,917` recs)
  - `quera_bloqade_kirin` (`2,052` recs), `pasqal_pulser` (`203` recs), `ucla_vast_zac` (`348` recs), `ucla_vast_enola` (`20` recs), `mqt_qmap` (`485` recs), `dasatom` (compiler Python source only, NOT QV QASM!), `baqis_zap` (compiler code/docs)
  - `neura_parse_quantum_v3_1_0` (`53,875` recs, clean Qiskit-2.x-safe subset), `pennylane_official_demos` (`208` recs), `google_cirq_recirq` (`1,581` recs), `quantinuum_tket_pytket` (`919` recs), `originq_qpanda2_qpanda3` (`2,515` recs), `qudoor_qutrunk` (`378` recs)
  - `hamlib` (`5,363` recs — already contains `structured.hamiltonian_attrs`!), `qaoakit` (`868` recs — already contains graph `edges`, `MaxCut`, `Goemans_Williamson_average`, optimal `angles`!).
- **Exact Synthesis Spec (4 100%-Deterministic Cross-Modal Generators — ZERO LLM Required)**:
  1. **Sub-Track 5A — Circuit ↔ Mathematical Spec ↔ Multi-SDK Executable Code Triplets (`6,000` recs)**:
     - **HamLib Hamiltonian → Trotter Circuit Spec**: Deterministically pair `hamlib`'s `structured.hamiltonian_attrs` (Pauli sum terms, `nqubits`, `one_norm`, physical system metadata) with its 1st-order Trotter OpenQASM 3.0 circuit AND runnable `qiskit 2.6.3` (`SparsePauliOp` + `PauliEvolutionGate`) + `pennylane 0.45.1` code, verified via sandbox execution (`V-Code`)!
     - **QAOAKit Graph → MaxCut Cost Hamiltonian → QAOA OpenQASM 3.0 + Optimal Angles**: Deterministically pair `qaoakit`'s `edges`, `p`, optimal `angles`, and exact `MaxCut` ratio with runnable Qiskit 2.x + Bloqade/Neutral-Atom Rydberg MIS/QAOA circuit code!
     - **Cross-SDK Rosetta Translation (`Qiskit 2.x ↔ PennyLane ↔ OpenQASM 3.0`)**: Programmatically synthesize & cross-verify clean runnable circuit-construction functions in both `qiskit 2.6.3` and `pennylane 0.45.1` (mirroring `QuanBench+` task structure while using completely distinct synthetic algorithms/parameters, strictly decontaminated!).
  2. **Sub-Track 5B — Executable Qiskit `0.x/1.x → 2.x` API Drift Migration & Bug-Fix Pairs (`4,000` recs)**:
     - Inspired by **SWE-smith** (`arXiv:2504.21798`) and **quantum-api-drift** (`arXiv:2607.04072`): start from clean, live-verified `qiskit 2.6.3` scripts (`ibm_qiskit_core` docstrings/examples, `qiskit_transpiler_migration_docs`, clean `neura_parse` Python snippets).
     - Programmatically apply **deterministic AST-level reverse-drift mutators** covering the top Qiskit breaking-change taxonomy: `StatevectorSampler`/`SamplerV2` ↔ deprecated `execute(qc, Aer.get_backend('qasm_simulator'))`, `generate_preset_pass_manager` ↔ deprecated `assemble`/`transpile` kwargs, `qiskit.circuit.library` V2 functional gates ↔ deprecated `qiskit.extensions` / `cnot()` / `u3()`, `BackendV2`/`Target` ↔ `BackendV1` / `Provider` / `IBMQ.load_account()`.
     - Emit structured **(Broken Legacy 0.x/1.x Code + Exact Migration Rationale citing `qiskit_transpiler_migration_docs` → Verified Clean Qiskit 2.6.3 Fix)** pairs! Every target solution is **actually executed in `qiskit 2.6.3`** (`V-Code`: exit code `0`, zero `DeprecationWarning`!).
  3. **Sub-Track 5C — Neutral-Atom Hardware-Constraint & Architecture-Aware Compilation Synthesis (`3,000` recs)**:
     - Directly cures F3's `93.2%` generic-QASM dilution by turning true neutral-atom compiler telemetry (`ucla_vast_zac` zoned-architecture schedules, `ucla_vast_enola` DPQA scheduling, `quera_bloqade_kirin` Rydberg blockade/Kirin IR, `pasqal_pulser` pulse schedules, `mqt_qmap` neutral-atom mapping) + Track 1's `{CZ, Rx, Ry, Rz}` circuits into **deterministic hardware-aware compilation profiles**:
       - Compute exact **2Q interaction graphs**, **edge-coloring parallel CZ layers** (Enola's exact graph-coloring scheduling!), **storage↔entanglement zone shuttling cost estimates** (ZAC model), **Rydberg blockade-radius feasibility checks**, and **parallelism / coherence-time budgets**.
       - Emit structured technical briefs & Q&A cards explaining *why* a circuit requires $L$ parallel CZ layers, which qubits form high-degree shuttling bottlenecks, and how CZ-native routing differs from superconducting SWAP routing!
  4. **Sub-Track 5D — Deterministic Bilingual EN↔ZH Quantum Compilation Glossary, Axiom & Spec Bridge Cards (`5,000` recs)**:
     - Directly fixes V1's `0.030%` CJK share for domestic trillion-scale joint pre-training and Chinese user queries, with **zero LLM hallucination**:
       - Build a curated **400+ term authoritative EN↔ZH quantum computing & neutral-atom compilation terminology ontology** (e.g., *Clifford+T gate set ↔ Clifford+T 门集*, *phase polynomial ↔ 相位多项式*, *ZX-calculus spider fusion ↔ ZX 演算蜘蛛融合*, *Rydberg blockade radius ↔ 里德堡阻塞半径*, *Acousto-Optic Deflector (AOD) atom shuttling ↔ 声光偏转器原子穿梭*, *zoned neutral-atom architecture ↔ 分区中性原子架构*, *T-count / T-depth ↔ T 门数 / T 深度*, *unitary equivalence up to global phase ↔ 忽略全局相位的酉等价*, *transpiler pass manager ↔ 转译器通道管理器*).
       - Deterministically generate **bilingual EN↔ZH parallel cards** from verified Track 2 axioms, Track 3 optimization summaries, `openqasm3_and_qir_spec` syntax specs, `qiskit_transpiler_migration_docs` rule cards, and `originq_qpanda2_qpanda3` / `qudoor_qutrunk` bilingual API alignments.
- **Deterministic Verification Oracle**:
  - `V-Code` live execution in `qiskit 2.6.3` & `pennylane 0.45.1` for 100% of Sub-Tracks 5A & 5B; exact `networkx` graph-coloring & metric verification for 5C; deterministic schema/template + `V-L2` equivalence check for all embedded circuits/identities in 5D.
- **Anti-Leakage Check**: Run full 5-layer decontamination specifically checking against `qiskit_humaneval`, `quantum_api_drift`, `quanbench_plus`, and `qcircuitbench` (zero 13-gram code/doc overlap or function-block overlap!).
- **Target Volume**: `~18,000` records = **`~11.5M` exact Qwen3 tokens** (est. `~9.8M` heuristic tokens; lifts corpus CJK/bilingual share from `0.03%` to **`~3.5–4.5%`** without needing Track 6!).
- **Overnight Execution on `sczc457`**: Pure CPU (`16–32` workers, `ai4s-data` env with `qiskit 2.6.3`, `pennylane 0.45.1`, `networkx 3.7`), est. **30–60 min**, Peak RAM `< 12 GiB`, disk `< 45 MiB` `.jsonl.zst`.
- **Training Stage Consumers**: `Stage 1/2 CPT` (5A, 5C, 5D), `Stage 3 Decay` (5B, 5C, 5D), `Stage 4 SFT` (5A cross-SDK, 5B migration bug-fix, 5C NA Q&A, 5D EN↔ZH QA), `Vendor Tier-1 Drop` (all 4 sub-tracks — high value for domestic Chinese+English LLM vendors!).

---

### Track 6 (Bonus / Experimental Comparison): Local GPU-Assisted WRAP / EntiGraph Prose Rephrasing

This track directly answers the strategic architectural question: **Should we use locally cached `Qwen3-8B` (`sczc457:~/run/yhj/models/Qwen3-8B`, or `/data/public/models/Qwen/Qwen3-32B`) to run WRAP/EntiGraph synthetic rephrasing on `para-4090-N16R4-sczc457`, or stay 100% symbolic?**

#### 6.1 Sharp Engineering Verdict: **STRICT DOMAIN BIFURCATION**

| Domain / Modality | Use Local LLM (`Qwen3-8B` / `Qwen3-32B`)? | Evidence-Based Rationale |
|---|---|---|
| **Circuits, Gate Algebra, Rewrites, Cost Deltas (Tracks 1–4)** | **HARD NO (0% LLM)** | Empirically, untrained `Qwen3-8B` gets **0/140** valid optimizations, hallucinates basic Clifford+T identities ($Y^2=Z$, $(T^\dagger)^2=S$), and loops `24.7` times/trace. Even with rejection sampling, acceptance rate is ~0% — pure GPU burn and high risk of subtle algebraic bias / *Model Collapse* (Shumailov et al., *Nature* 2024). Deterministic compilers + formal oracles are **1000× faster and 100% sound**. |
| **High-Density Prose, Papers, Docs, Specs (`arxiv_quant_ph` CC-BY-4.0, `openqasm3_spec`, `pennylane_demos`, `qiskit_migration`, `bloqade` docs)** | **CONDITIONAL YES — Isolated Experimental Add-on (Track 6-Prose)** | Unlike formal circuit optimization, `Qwen3-8B` (and especially `/data/public/models/Qwen/Qwen3-32B` already cached on `sczc457`!) excels at **extractive rephrasing, textbook-style restructuring (WRAP, `arXiv:2401.16380`), cross-concept EntiGraph synthesis (`arXiv:2409.07431`), and EN↔ZH technical translation** when strictly grounded in source text chunks and run in **`/no_think` mode** (preventing `<think>` loop stalls). Directly fixes **P6** (Allen-Zhu Part 3.1 single-view recall bottleneck on our scarce `67.8M` non-QASM tokens). |

#### 6.2 Pros vs. Cons Matrix (Why Track 6 Must Remain an Isolated Ablation Shard)

- **Pros**:
  1. Multiplies our highest-value, scarcest scientific prose (`715` Tier-1 `CC-BY-4.0` arXiv papers = `2.82M` exact tok + `openqasm3_spec` `0.25M` + `qiskit_migration` `3.80M` + `pennylane_demos` `1.06M` + `bloqade` docs) by **2.5–3×** into textbook, Q&A, comparative-synthesis (EntiGraph), and fluent EN↔ZH prose — directly boosting closed-book scientific QA and domestic vendor utility.
  2. Zero external API cost or data-egress risk: runs locally via `sbatch` on `para-4090-N16R4-sczc457` (`9–11` immediate RTX 4090 GPUs observed in `catalog/hpc_audit.json`).
  3. Cleanly ablatable: keeping Track 6 in `synthetic_v2/track6_llm_prose/` lets us run `V2-Symbolic-Only (Tracks 1–5)` vs `V2-Full (Tracks 1–6)` head-to-head on `Qwen3-1.7B`!
- **Cons & Failure Modes (and How Our Spec Neutralizes Them)**:
  1. **Math/Equation Drift**: An 8B model paraphrasing LaTeX papers may silently drop a minus sign, $\pi/4$ factor, or Hermitian dagger. → *Mitigation*: **Prefer `Qwen3-32B`** (2×4090 quantized/BF16, already on `/data/public/models/Qwen/Qwen3-32B`) over `Qwen3-8B` where GPUs allow; otherwise run `Qwen3-8B` strictly in **`/no_think` mode** (`temperature=0.3`, `top_p=0.9`, `max_tokens=1024`) with a **Deterministic Verbatim-Equation & Symbol Grounding Verifier**!
  2. **Legacy Qiskit 0.x Hallucination in Paraphrased Docs**: Pre-trained Qwen3 priors still remember Qiskit 0.x `execute`/`Aer`. → *Mitigation*: Every fenced Python code block in Track 6 output MUST pass `V-Code` (`ast.parse` + 0.x denylist + `qiskit 2.6.3` import/exec check); every QASM block MUST pass OpenQASM syntax validation.
  3. **Sycophantic / Verbose LLM-ese & Vendor Contamination Risk**: Some domestic LLM vendors filter generic synthetic phrasing or require strict source traceability. → *Mitigation*: Tag every record `lineage.is_llm_synthetic=true`, `lineage.generator_model=...`, and keep Track 6 **opt-in** for vendor drops while strictly enforcing high lexical grounding (`>= 35%` technical-term overlap with source chunk, `< 0.80` n-gram copy ratio so it's neither hallucinated nor verbatim duplicated).

#### 6.3 Exact Track 6 Specification (If Enabled Overnight via `sbatch`)

- **Exact Input Sources (Tier-1 Permissive High-Density Prose ONLY)**:
  - `arxiv_quant_ph_compilation_papers` (**strictly `license == "CC-BY-4.0"` subset**: `715` recs, `2.82M` exact tok, excluding LaTeX preamble/macro-only files)
  - `openqasm3_and_qir_spec` (`220` recs)
  - `qiskit_transpiler_migration_docs` (`1,600` recs)
  - `pennylane_official_demos` (`208` recs)
  - `qiskit_textbook_and_quantumkatas` (`292` recs, clean 2.x/math subset)
  - `quera_bloqade_kirin` (Markdown/docstring prose subset) & `pasqal_pulser` (Markdown/tutorial prose subset).
- **3 Strictly Grounded Synthesis Modes**:
  1. **WRAP-Textbook / Structured Q&A (`6,000` recs)**: Chunk source doc (`500–1,500` tok) → prompt with *"Rewrite strictly from the provided source excerpt into a concise, self-contained technical encyclopedia section + 3 concept-check Q&A pairs. Preserve every mathematical formula and API signature verbatim; do not invent facts."*
  2. **EntiGraph Cross-Document Concept Synthesis (`3,000` recs)**: Deterministically extract TF-IDF/ontology entities (e.g., `["Rydberg blockade", "CZ native gate", "AOD shuttling"]` or `["phase polynomial", "T-depth", "ZX spider fusion"]`), retrieve 2–3 source excerpts sharing the edge, and generate a grounded comparative technical synthesis connecting them.
  3. **Grounded EN→ZH Scientific Technical Translation (`3,000` recs)**: High-fluency Chinese technical summaries & concept cards of Tier-1 `CC-BY-4.0` arXiv papers, OpenQASM 3.0 specs, and Neutral-Atom compiler docs — lifting real Chinese scientific coverage cleanly!
- **Automated Verification Gate (Zero Unverified Prose Passes)**:
  - **Formula & Citation Preservation Gate**: Extract all LaTeX inline/display math tokens & numeric constants from output; reject if >15% of numeric/gate constants are ungrounded in source excerpt.
  - **Code/QASM Gate**: Any embedded `python`/`qasm` block must pass `V-Code` (0.x denylist + syntax/exec) or OpenQASM parser.
  - **Anti-Loop & Quality Gate**: Reject any output containing `<think>` bleed, `>3` repeated 6-grams, `Wait,`/`Hold on` hedging loops, or `< 80` tokens.
  - **Dual Anti-Leakage Check**: Full 5-layer decontamination against all 5 `eval_isolated` benchmarks + `eval_hashes.json`.
- **Target Volume**: `~12,000` verified prose records = **`~12.0M–15.0M` exact Qwen3 tokens** (kept strictly isolated in `synthetic_v2/track6_llm_prose/`).
- **Overnight Execution on `sczc457`**: Slurm `sbatch -p gpu --gres=gpu:1 -J yhj_aug_t6` (`Qwen3-8B` `/no_think` via batched `vLLM`/HF BF16, `~3–4 hours` for `15,000` raw → `~12,000` verified outputs) OR `--gres=gpu:2` with `/data/public/models/Qwen/Qwen3-32B` (`~5–6 hours`, higher scientific prose fidelity — **recommended if 2 GPUs free**).
- **Training Stage Consumers**: `Stage 1/2 CPT` (optional ablation branch), `Stage 3 Decay` (grounded Q&A + EN↔ZH cards), `Vendor Tier-1 Drop` (**opt-in** separated shard with explicit `is_llm_synthetic=true` provenance flag).

---

## 4. Consolidated Track Inventory & Overnight Compute Schedule (`sczc457`)

| Track | Core Method | Primary Inspiration | Verification Oracle | Seed Tier | Target Records | Target Exact Qwen3 Tokens | `sczc457` Resource & Runtime | Overnight Priority |
|---|---|---|---|---|---:|---:|---|---|
| **Track 1** | Multi-Dialect & NA-CZ Parallelism (`QASM2↔3↔NA-CZ↔DSL` + Algorithmic Oracles) | Allen-Zhu Pt 3.1, Agent-Q, QUASAR, OpenQASM 3 | `V-L1/L2/L3` + `qasm3.loads` round-trip | 100% Tier-1 | `24,000` | **`18.0M`** | CPU (32–48c), `30–45 min` | **P0 (Must-Run)** |
| **Track 2** | Algebraic Axiom Drills + Contrastive False-Identity Refutation + Retry Traces | Allen-Zhu Pt 2.2, CFT, Phi-4, Quartz, SCoRe | 100% `V-L2` exact matrix (`equiv==True` / `False` + witness) | 100% Tier-1 (programmatic) | `36,000` | **`13.5M`** | CPU (16–32c), `10–15 min` | **P0 (Must-Run)** |
| **Track 3** | Multi-Compiler Causal Rewrites & Compact Step-CoT (`200–1200` tok) | rStar-Math, Lean-STaR, Pipis '25, L1, ThinkPrune, LuWu | Step + E2E `V-L1..L4` + exact metric check ($J_K < J_0$) | 100% Tier-1 | `16,000` | **`17.5M`** | CPU (32–48c), `45–90 min` | **P0 (Must-Run)** |
| **Track 4** | Windowed `20–60g` Slicing, Compositional Patching & Structural Perturbation | DeepSeek-Prover-V2, Least-to-Most, ProLong, Tao '26 | Exact window `V-L1/L2` + construction-preserving `V-L4` | 100% Tier-1 | `18,000` | **`13.0M`** | CPU (32–48c), `30–50 min` | **P0 (Must-Run)** |
| **Track 5** | Cross-Modal Circuit↔Spec↔Code, Qiskit 2.x Migration, NA Hardware Q&A, EN↔ZH | EntiGraph, SWE-smith, `quantum-api-drift`, Dupuis '25 | `V-Code` live `qiskit 2.6.3`/`pennylane` + graph/equiv checks | 100% Tier-1 | `18,000` | **`11.5M`** | CPU (16–32c), `30–60 min` | **P0 (Must-Run)** |
| **Subtotal (Core Symbolic)** | **Tracks 1–5 (100% Formal/Deterministic, Zero LLM Hallucination)** | — | **100% Formally/Runtime Verified** | **100% Tier-1** | **`112,000`** | **`73.5M`** | **CPU-only, ~2.5–4.0h total** (`< 265 MiB` `.zst`) | **Core V2 Production** |
| **Track 6 (Opt)** | Grounded Local LLM WRAP / EntiGraph / EN→ZH Prose (`Qwen3-32B` or `8B /no_think`) | WRAP, EntiGraph, Nemotron-CC, Phi-4 | Formula/symbol grounding + `V-Code` + anti-loop gate | 100% Tier-1 | `12,000` | **`13.5M`** | Slurm `1–2× RTX 4090`, `3–6h` | **P1 (Isolated Ablation)** |
| **Grand Total** | **Tracks 1–6 Combined** | — | **Zero Unverified Output** | **100% Tier-1** | **`124,000`** | **`87.0M`** | **Overnight (`< 6h` wall)** | **Dual-Use V2 Ready** |

> **Dependency Ordering**: Run **Track 4A** (DAG window extraction) and **Track 1** (dialect/NA-CZ conversion + algorithmic oracles) first so **Track 3** can immediately ingest both clean seeds and extracted `20–60g` windows; **Track 2** and **Track 5** run completely in parallel; **Track 6** launches asynchronously on Slurm GPU (`-J yhj_aug_t6`) without blocking CPU Tracks 1–5.

---

## 5. V1→V2 Refinement + Stage-by-Stage Training Mixing Architecture

### 5.1 Pre-Mixing V1 Corpus Hygiene (Mandatory Before Blending Synthetic V2)

Consistent with our `analysis_sczc457` findings (and pending `@corpus-auditor` exact defect counts), V2 cleans and re-weights V1 organic shards **before** mixing Tracks 1–6:

1. **Drop/Cap Low-Signal V1 Bloat**:
   - **Drop `DasAtom` random Quantum Volume circuits** (`~71.5M` exact tok of structureless random noise) while keeping `DasAtom` compiler Python code + algorithmic QASM.
   - **Cap all monolithic `>32K` exact-token QASM files** (`142.3M` exact tok `>128K` in V1): do **NOT** feed truncated fragments into `4K/8K` CPT! Route `>32K` circuits through **Track 4A** (DAG-aware window slicing) for `Stage 1/2`, and keep a capped `<= 5%` long-context stratified subset strictly for `Stage 3` / `32K+` ProLong extension.
   - **Strip repo engineering boilerplate** (CI YAML, lockfiles, `LICENSE`, LaTeX preamble-only `.tex`, residual Qiskit 0.x snippets) and **deduplicate cross-format `feynman_circuits`** `.qc`/`.qasm` twins.
2. **Reclaim Tier-1 `CC-BY-4.0` arXiv Papers**: Promote the **`715` `CC-BY-4.0` records (`2.82M` exact Qwen3 tokens, `102` papers)** from `train_tier2_research/arxiv_quant_ph_compilation_papers` cleanly into Tier-1 Permissive!
3. **Separate Semantic Slices**: Never weight by raw `source_id` (which drowned F3 in `93.2%` bundled QASM); always sample by **`semantic_slice`** (`na_compiler_sdk_ir`, `na_pulse_analog`, `quantum_sdk_compiler`, `quantum_docs_papers_qa`, `clean_circuits_capped`, plus `synthetic_track_1..6`).

### 5.2 Five-Stage Curriculum Mixing Matrix (Self-Trained `Qwen3-1.7B/4B/8B` Closed Loop)

Directly applying the empirical recipes of **Qwen3** (`arXiv:2505.09388`), **OctoThinker** (`arXiv:2506.20512` Stable-then-Decay), **ProLong** (`arXiv:2410.02660`), **Allen-Zhu Part 2.2/3.1** (`arXiv:2408.16293`, `arXiv:2309.14316`), and **rStar-Math** (`arXiv:2501.04519`):

| Training Stage | Objective & Context / LR Regime | Total Token / Sample Budget (`1.7B / 4B / 8B`) | Exact Mixing Ratio by Data Stream (Exact Qwen3 Tokens) | Anti-Forgetting Anchor |
|---|---|---|---|---|
| **Stage 1: Base Quantum CPT** (`stage_1_quantum_base`) | Broad quantum SDK, physics, papers, multi-dialect circuit literacy (`8K` ctx, constant LR after warmup) | `150M–300M` tok (1–2 epochs) | • **30%** Clean V1 Non-QASM (`code`, `doc_markdown`, `paper_latex` incl. reclaimed `CC-BY-4.0`, `notebook`, `structured_data`)<br>• **15%** Capped V1 Algorithmic QASM (`<= 16K` tok, `0` random QV)<br>• **18%** **Track 1** (Rosetta `QASM2↔3↔NA-CZ↔DSL`)<br>• **12%** **Track 5** (5A Circuit↔Spec, 5D EN↔ZH bridges)<br>• **5%** **Track 6** *(if ablated positive; else split across V1 Non-QASM + Track 5)* | **20%** General Replay (clean Python/C++ code + STEM math like FineMath/MegaMath subset + EN/ZH wiki prose) |
| **Stage 2: Domain & Algebraic Mid-Training** (`stage_2_midtrain`, OctoThinker *Stable Stage*) | Cure Clifford+T algebra, neutral-atom compilation, Qiskit 2.x APIs, windowed circuit structure (`8K→16K` ctx, constant LR) | `120M–250M` tok | • **20%** **Track 2** (2A Axioms + 2C Retry traces + 2D Multi-step simplification)<br>• **18%** **Track 4** (4A `20–60g` slices + 4B structural permutations)<br>• **16%** **Track 1** (emphasizing OpenQASM 3.0 + `{CZ, Rx, Ry, Rz}` + algorithmic oracles)<br>• **16%** **Track 5** (5B Qiskit 2.x migration + 5C Neutral-Atom hardware Q&A + 5D EN↔ZH)<br>• **15%** True V1 Neutral-Atom SDK/Pulse (`quera_bloqade_kirin`, `pasqal_pulser`, `ucla_vast_enola/zac`, `mqt_qmap` code) + `pyzx` + `stim` + `mqt_qcec` + `qiskit_migration` | **15%** General Math & Code Replay (protects `general_antiforgetting_eval_suite`: MMLU-Pro / HumanEval+ / LiveCodeBench) |
| **Stage 3: High-Quality Annealing / Decay** (`stage_3_decay`, OctoThinker *Decay Branch* + ProLong) | Transition smoothly to convergent reasoning, zero-loop syntax & long-context (`16K→32K` ctx, cosine LR decay to 0) | `40M–80M` tok | • **30%** **Track 3** (Compact `200–1200` tok worked compiler optimization traces — OctoThinker *Short/Hybrid* branch!)<br>• **20%** **Track 2** (2B Contrastive refutation + 2C Retry self-catch)<br>• **15%** **Track 4** (Compositional `80–240g` windowed patching)<br>• **15%** **Track 5** (5B verified Qiskit 2.x fixes + 5C NA hardware constraints + 5D bilingual)<br>• **10%** Clean long-context V1 (`16K–32K` papers/notebooks/SDKs — ProLong mix) | **10%** High-Quality General Reasoning / Instruction Replay (protects IFEval & general math) |
| **Stage 4: CoT-SFT (Supervised Fine-Tuning)** (`stage_4_sft`) | Teach crisp `<think>` (`200–1200` tok, `0` wait-loops), compositional patching, cross-SDK & critique skills | `45K–65K` curated turns (`~45M–60M` tok, 2–3 epochs) | • **35%** **Track 3** (Verified multi-compiler step-by-step `<think>` optimization + 8% irreducible certificates)<br>• **20%** **Track 2** (2B Contrastive CFT bug-spot/refute + 2D micro-simplification)<br>• **20%** **Track 4** (Windowed `120–240g` compositional patching & obfuscated length curriculum)<br>• **15%** **Track 1 + Track 5** (QASM2↔3/NA-CZ rebasing, Qiskit 2.x migration bug-fix, Cross-SDK Qiskit↔PennyLane, NA hardware Q&A, EN↔ZH)<br>• **10%** General Instruction / Concise-Reasoning Replay (IFEval / coding / math anti-forgetting) | Built-in **10%** replay |
| **Stage 5: Verifier-Guided RLVR** (`stage_5_rlvr`, GRPO / MaxRL + SCoRe + L1) | Maximize verified $\Delta J$ (beating Qiskit O3 / PyZX), unlock online multi-turn self-correction & break Hard/Feynman OOD wall | `25K–40K` prompt pool (progressive max response `1024 → 2048 → 4096` tok per OctoThinker & L1) | • **45%** **Track 4** progressive difficulty prompt pool (`20–60g` → `60–120g` → `120–180g` → `180–240g`, including structural perturbations with known oracle $J^*$!)<br>• **25%** **Track 3** diverse algorithmic seeds (Clifford+T & Neutral-Atom `{CZ, Rx, Ry, Rz}` OpenQASM 3.0)<br>• **15%** **Track 2** adversarial equivalence-check & bug-repair RL prompts<br>• **15%** **Track 5** execution-verified Qiskit 2.x & Cross-SDK synthesis prompts (à la Dupuis et al., `arXiv:2508.20907`) | **Reward Function**: $R = R_{\text{syntax}} + R_{\text{equiv}}(\text{Oracle}) + \lambda \cdot \max(0, \frac{J_0 - J_{\text{out}}}{J_0}) - \mu \cdot \text{LengthPenalty}(L > L_{\text{budget}}) - \nu \cdot \mathbb{I}[\text{loop}]$ (GraftQ + L1 + ThinkPrune) |

### 5.3 Domestic Trillion-Scale Joint Pre-Training Package (Vendor Tier-1 Clean Drop)

For delivery to domestic LLM vendors (1T–36T pre-training mixes), package a **strictly Tier-1 Permissive, Zero-Chat-Template, Zero-Eval-Leakage Pre-Training Drop** (`~160M–185M` exact Qwen3 tokens of ultra-high signal density, zero random QV bloat, zero `CC-BY-SA`/`AGPL`/`arXiv-nonexclusive`):

| Package Partition | License Status | Exact Qwen3 Tokens | Notes for Vendor Integration |
|---|---|---:|---|
| **V2-Organic-Tier1-Refined** (Clean V1 Tier-1 Non-QASM + Reclaimed `715` `CC-BY-4.0` arXiv + Capped `<= 32K` Algorithmic QASM, `0` DasAtom QV, `0` boilerplate) | 100% Permissive (`MIT`, `Apache-2.0`, `BSD`, `CC-BY-4.0`) | `~95M` | Recommended for general STEM/Code pre-training & mid-training upsampling (`2–3×` weight). |
| **V2-Synthetic-Formal-Core (Tracks 1–5)** (Formatted as clean encyclopedic CPT documents, parallel Rosetta blocks, textbook axiom drills, worked optimization derivations, migration guides, and EN↔ZH bridges — no chat `<think>` tags unless requested for reasoning mid-train!) | 100% Permissive (derived strictly from Tier-1 seeds + programmatic oracles) | `~73.5M` | **100% formally verified (`0` LLM hallucination)**; explicitly documented `verification_rate = 100.0%` audit report builds maximum vendor trust! |
| **V2-Synthetic-Prose-OptIn (Track 6)** *(Separate optional shard)* | 100% Permissive (`CC-BY-4.0` / `Apache-2.0` seeds; `is_llm_synthetic=true`) | `~13.5M` | Delivered in an isolated directory so vendors with strict anti-LLM-synthetic policies can omit it with zero effort. |

---

## 6. Projected V1 → V2 Corpus Health Transformation & Ablation Plan

### 6.1 Expected V1 → V2 Distributional Shift (Train Split, Exact Qwen3 Tokens)

| Corpus Health Metric | V1 Live Baseline (`320.91M` exact) | V2 Refined + Core Tracks 1–5 (`~195M–210M` high-density exact)* | Target / Eval Alignment Impact |
|---|---:|---:|---|
| **Static single-circuit QASM share** | `78.86%` (`253.1M`) | **`~28–33%`** (capped, algorithmic, multi-dialect) | Eliminates monolithic QASM dominance; triples effective knowledge density. |
| **Non-static-QASM / Reasoning / Code / Spec / Axiom share** | `21.14%` (`67.8M`) | **`~67–72%`** | Matches MegaMath / Qwen3 Stage-2 STEM+Code+Reasoning mid-training profile. |
| **OpenQASM 3.0 share (of circuit records)** | `1.97%` (`JSD = 0.930` vs Eval) | **`~45–55%`** (`JSD < 0.15`) | Directly closes the `QCircuitBench` `100%` QASM 3.0 dialect cliff (**P1**). |
| **Neutral-Atom `cz` share (of 2Q gates)** | `0.25%` (`35.9×` below Eval) | **`~25–35%`** | Eliminates `cx`-only blindspot; natively equips Neutral-Atom compilation (**P1/P5**). |
| **Overlong `>128K` token bloat** | `44.35%` (`142.3M`) | **`< 3.0%`** (sliced into `20–240g` windows via Track 4) | Raises `4K`/`8K` context retention from `15.6% / 20.4%` to **`> 78% / > 90%`** (**P4**). |
| **Source concentration Gini (exact tokens)** | `0.7116` (`N_eff = 7.86/35`) | **`< 0.45`** (`N_eff > 18`) | Stops 3 QASM repos from monopolizing 53.6% of gradient updates. |
| **Verified Clifford+T algebra + contrastive refutation** | `0` recs | **`36,000` recs (`13.5M` exact tok)** | Directly targets all 5 empirical `Qwen3-8B` hallucination bugs (**P2**). |
| **Step-verified compact CoT traces (`200–1200` tok)** | `0` (2-sentence template only) | **`16,000` recs (`17.5M` exact tok)** | Directly cures `24.7` wait-loop / `0/20` unclosed `</think>` failure (**P3**). |
| **Chinese / Bilingual (`EN↔ZH`) scientific share** | `0.030%` (`>5%` CJK docs) | **`~3.5–4.5%`** (`~6–8%` with Track 6) | Unlocks Chinese quantum compilation QA & domestic vendor utility (**P5**). |
| **Tier-1 Commercial Permissive Share (Core V2)** | `79.47%` (`255.0M` exact) | **`100%` of Core Tracks 1–5** + reclaimed arXiv `CC-BY-4.0` | Zero legal blocker for trillion-scale commercial joint pre-training. |

*\*Note: V2 Tier-2 research shards (`mnisq`, `quantum_computing_stackexchange`, non-CC-BY arXiv) remain preserved in `train_tier2_research/` for internal academic ablations if desired, strictly separated from the Tier-1 Commercial Drop.*

### 6.2 Controlled Scientific Ablation Protocol (For Our `Scaling AI for Science` Paper)

To turn our V2 augmentation architecture into publishable, causal scaling evidence on `Qwen3-1.7B` (and confirm transfer on `Qwen3-8B`), run a **5-point additive ablation** evaluated on locked `qco_scaling` (Easy / Medium / Hard `120–240g` / Feynman OOD), `QCircuitBench`, `Qiskit HumanEval`, `quantum-api-drift`, `QuanBench+`, and `general_antiforgetting_eval_suite`:

| Ablation ID | Corpus Configuration | Causal Hypothesis Tested | Primary Pass/Fail Metric |
|---|---|---|---|
| **A0 (Baseline)** | V1 Raw Organic + Existing 2-sentence `sft_cot.jsonl` | Reproduces V1 baseline (`Easy 33.3%`, `Hard/Feynman 0.0%`, `Qwen3-8B 0/140`). | Baseline anchor |
| **A1 (+Track 1 & 2)** | V2 Refined Organic + **Track 1** (Multi-Dialect/NA-CZ) + **Track 2** (Axioms + CFT Refutation + Retry) | Eliminates Clifford+T algebraic hallucinations (`Y^2=Z`, `(T†)^2=S`, etc.) and bridges QASM3/`cz` OOD gap. | **Algebraic Identity Probe Accuracy** `→ >95%`; **QCircuitBench QASM3 valid syntax & `cz` rate** jumps; non-equivalent output rate drops sharply. |
| **A2 (+Track 3)** | `A1` + **Track 3** (Multi-Compiler Verified Compact Step-CoT, `200–1200` tok) | Eliminates infinite `"Wait..."` loops (`24.7 → <1.0`) and drives `</think>` closure `0/20 → >95%` while beating Direct SFT on Easy/Medium $\Delta J$. | `</think>` closure rate `>95%`, Easy/Medium NonCopy@1 & Win-vs-Qiskit-O3 jump. |
| **A3 (+Track 4)** | `A2` + **Track 4** (Windowed `20–60g` Slicing, Compositional Patching & `60–240g` Structural Perturbation) | Breaks the **Hard (`120–240g`) & Feynman OOD `0.0%` wall** via divide-and-conquer window optimization. | **Hard (`120–240g`) & Feynman OOD Valid NonCopy@1** breaks cleanly above `0.0%` (target `>20–35%` post-SFT, `>45%` post-RLVR!). |
| **A4 (+Track 5)** | `A3` + **Track 5** (Cross-Modal, Qiskit 2.x Migration, NA Hardware Q&A, EN↔ZH) | Closes SDK API drift, cross-framework generalization, Neutral-Atom hardware reasoning, and ZH accuracy without harming circuit optimization. | **`quantum_api_drift`**, **`Qiskit HumanEval`**, **`QuanBench+`**, and ZH QA scores jump with `< 1%` drift on `general_antiforgetting_eval_suite`. |
| **A5 (+Track 6 Opt)** | `A4` + **Track 6** (Isolated Grounded Local LLM WRAP/EntiGraph Prose) | Tests whether grounded local LLM prose rephrasing improves closed-book scientific QA (`arxiv`/specs) **without** hurting formal equivalence accuracy or causing model collapse. | Keep Track 6 in final V2 **if and only if** closed-book science QA improves AND formal circuit equivalence does not regress (`Δ <= 0.5%`). |

---

## 7. Complete Verified Reference List (2024–2026 & Core Formal Foundations)

### A. Synthetic Continued Pre-training, Mid-Training & Data Mixing
1. **Yang, Z., Band, N., Li, S., Candès, E., & Hashimoto, T. (2024).** *Synthetic Continued Pretraining* (**EntiGraph**). [`arXiv:2409.07431`](https://arxiv.org/abs/2409.07431)
2. **Allen-Zhu, Z., & Li, Y. (2024).** *Physics of Language Models: Part 3.1, Knowledge Storage and Extraction*. ICML 2024. [`arXiv:2309.14316`](https://arxiv.org/abs/2309.14316)
3. **Maini, P., Seto, S., Bai, H., Grangier, D., Zhang, Y., & Jaitly, N. (2024).** *Rephrasing the Web: A Recipe for Compute and Data-Efficient Language Modeling* (**WRAP**). ACL 2024. [`arXiv:2401.16380`](https://arxiv.org/abs/2401.16380)
4. **Su, D., Kong, K., Lin, Y., Jennings, J., Norick, B., Kliegl, M., Patwary, M., Shoeybi, M., & Catanzaro, B. (2024).** *Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset*. NVIDIA. [`arXiv:2412.02595`](https://arxiv.org/abs/2412.02595)
5. **Ben Allal, L., Lozhkov, A., Penedo, G., Wolf, T., & von Werra, L. (2024).** *Cosmopedia: How to Create Large-Scale Synthetic Data for Pre-Training*. Hugging Face. [huggingface.co/blog/cosmopedia](https://huggingface.co/blog/cosmopedia)
6. **Allal, L. B., et al. (2025).** *SmolLM2: When Smol Goes Big — Data-Centric Training of a Small Language Model* (**FineMath**). Hugging Face. [`arXiv:2502.02737`](https://arxiv.org/abs/2502.02737)
7. **Abdin, M., et al. (2024).** *Phi-4 Technical Report*. Microsoft Research. [`arXiv:2412.08905`](https://arxiv.org/abs/2412.08905)
8. **Shao, Z., et al. (2024).** *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*. [`arXiv:2402.03300`](https://arxiv.org/abs/2402.03300) *(and DeepSeekMath-V2, 2025: [`arXiv:2511.22570`](https://arxiv.org/abs/2511.22570))*
9. **Yang, A., et al. (2024).** *Qwen2.5-Math Technical Report: Toward Mathematical Expert Model via Self-Improvement*. [`arXiv:2409.12122`](https://arxiv.org/abs/2409.12122)
10. **Hui, B., et al. (2024).** *Qwen2.5-Coder Technical Report*. [`arXiv:2409.12186`](https://arxiv.org/abs/2409.12186)
11. **Yang, A., et al. (2025).** *Qwen3 Technical Report*. [`arXiv:2505.09388`](https://arxiv.org/abs/2505.09388)
12. **Zhou, F., et al. (2025).** *MegaMath: Pushing the Limits of Open Math Corpora*. COLM 2025. [`arXiv:2504.02807`](https://arxiv.org/abs/2504.02807)
13. **Gao, T., Wettig, A., Yen, H., & Chen, D. (2024).** *How to Train Long-Context Language Models (Effectively)* (**ProLong**). [`arXiv:2410.02660`](https://arxiv.org/abs/2410.02660)
14. **Wang, Z., et al. (2025).** *OctoThinker: Mid-training Incentivizes Reinforcement Learning Scaling*. [`arXiv:2506.20512`](https://arxiv.org/abs/2506.20512)
15. **Li, J., et al. (2024).** *DataComp-LM: In search of the next generation of training sets for language models* (**DCLM**). [`arXiv:2406.11794`](https://arxiv.org/abs/2406.11794)
16. **Shumailov, I., Shumaylov, Z., Zhao, Y., Papernot, N., Anderson, R., & Gal, Y. (2024).** *AI models collapse when trained on recursively generated data*. *Nature*, 631, 755–759. [nature.com/articles/s41586-024-07566-y](https://www.nature.com/articles/s41586-024-07566-y)

### B. Formal Verifier-Guided, Process-Supervised, Contrastive & Concise-Reasoning Synthesis
17. **Xin, H., et al. (2024).** *DeepSeek-Prover: Advancing Theorem Proving in LLMs through Large-Scale Synthetic Data*. [`arXiv:2405.14333`](https://arxiv.org/abs/2405.14333)
18. **Xin, H., et al. (2024).** *DeepSeek-Prover-V1.5: Harnessing Proof Assistant Feedback for Reinforcement Learning and Monte-Carlo Tree Search*. [`arXiv:2408.08152`](https://arxiv.org/abs/2408.08152)
19. **Ren, Z. Z., et al. (2025).** *DeepSeek-Prover-V2: Advancing Formal Mathematical Reasoning via Reinforcement Learning for Subgoal Decomposition*. [`arXiv:2504.21801`](https://arxiv.org/abs/2504.21801)
20. **Lin, H., Sun, Z., Yang, Y., & Welleck, S. (2024).** *Lean-STaR: Learning to Interleave Thinking and Proving*. [`arXiv:2407.10040`](https://arxiv.org/abs/2407.10040)
21. **Google DeepMind (2024–2025).** *AlphaProof: Formal Mathematical Reasoning via Reinforcement Learning in Lean* (*Nature*, 2025). [deepmind.google](https://deepmind.google/discover/blog/ai-solves-imo-problems-at-silver-medal-level/)
22. **Zelikman, E., Wu, Y., Mu, J., & Goodman, N. D. (2022).** *STaR: Bootstrapping Reasoning With Reasoning*. NeurIPS 2022. [`arXiv:2203.14465`](https://arxiv.org/abs/2203.14465)
23. **Singh, A., et al. (2024).** *Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models* (**ReST$^{\text{EM}}$**). TMLR 2024. [`arXiv:2312.06585`](https://arxiv.org/abs/2312.06585)
24. **Wang, P., et al. (2024).** *Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations*. ACL 2024. [`arXiv:2312.08935`](https://arxiv.org/abs/2312.08935)
25. **Guan, X., Zhang, L. L., et al. (2025).** *rStar-Math: Small LLMs Can Master Math Reasoning with Self-Evolved Deep Thinking*. ICML 2025. [`arXiv:2501.04519`](https://arxiv.org/abs/2501.04519)
26. **DeepSeek-AI (2025).** *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*. [`arXiv:2501.12948`](https://arxiv.org/abs/2501.12948)
27. **Ye, T., Xu, Z., Li, Y., & Allen-Zhu, Z. (2024).** *Physics of Language Models: Part 2.2, How to Learn From Mistakes on Grade-School Math Problems*. [`arXiv:2408.16293`](https://arxiv.org/abs/2408.16293)
28. **Kumar, A., Zhuang, V., Agarwal, R., et al. (2025).** *Training Language Models to Self-Correct via Reinforcement Learning* (**SCoRe**). ICLR 2025. [`arXiv:2409.12917`](https://arxiv.org/abs/2409.12917)
29. **Wang, Y., Yue, X., & Chen, W. (2025).** *Critique Fine-Tuning: Learning to Critique is More Effective than Learning to Imitate* (**CFT**). [`arXiv:2501.17703`](https://arxiv.org/abs/2501.17703)
30. **Yang, J., Zhang, Y., Lieret, K., et al. (2025).** *SWE-smith: Scaling Data for Software Engineering Agents*. [`arXiv:2504.21798`](https://arxiv.org/abs/2504.21798)
31. **Wei, Y., Wang, Z., Liu, J., Ding, Y., & Zhang, L. (2024).** *Magicoder: Empowering Code Generation with OSS-Instruct*. ICML 2024. [`arXiv:2312.02120`](https://arxiv.org/abs/2312.02120)
32. **NVIDIA (2025).** *OpenMathReasoning* ([`arXiv:2504.16891`](https://arxiv.org/abs/2504.16891)), *OpenCodeReasoning* ([`arXiv:2504.01943`](https://arxiv.org/abs/2504.01943)), & *OpenCodeReasoning-II: Self-Critique* ([`arXiv:2507.09075`](https://arxiv.org/abs/2507.09075))
33. **Pipis, A., et al. (2025).** *Wait, Wait, Wait... Why Do Reasoning Models Loop?* [`arXiv:2512.12895`](https://arxiv.org/abs/2512.12895)
34. **Chen, X., et al. (2025).** *Do NOT Think That Much for 2+3=? On the Overthinking of o1-Like LLMs*. ICML 2025. [`arXiv:2412.21187`](https://arxiv.org/abs/2412.21187)
35. **Luo, H., et al. (2025).** *O1-Pruner: Length-Harmonizing Fine-Tuning for O1-Like Reasoning Pruning*. [`arXiv:2501.12570`](https://arxiv.org/abs/2501.12570)
36. **Aggarwal, P., & Welleck, S. (2025).** *L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning*. [`arXiv:2503.04697`](https://arxiv.org/abs/2503.04697)
37. **Hou, B., et al. (2025).** *ThinkPrune: Pruning Long Chain-of-Thought of LLMs via Reinforcement Learning*. [`arXiv:2504.01296`](https://arxiv.org/abs/2504.01296)
38. **Muennighoff, N., et al. (2025).** *s1: Simple Test-Time Scaling*. [`arXiv:2501.19393`](https://arxiv.org/abs/2501.19393)
39. **Zhou, D., et al. (2023).** *Least-to-Most Prompting Enables Complex Reasoning in Large Language Models*. ICLR 2023. [`arXiv:2205.10625`](https://arxiv.org/abs/2205.10625)

### C. Quantum Computing LLMs, Circuit Optimization, Equivalence Checking & Neutral-Atom Compilation
40. **Dupuis, N., et al. (2024).** *Qiskit Code Assistant: Training LLMs for Generating Quantum Computing Code*. IBM Research. [`arXiv:2405.19495`](https://arxiv.org/abs/2405.19495)
41. **Dupuis, N., et al. (2025).** *Quantum Verifiable Rewards for Post-Training Qiskit Code Assistant*. IBM Research. [`arXiv:2508.20907`](https://arxiv.org/abs/2508.20907)
42. **Vishwakarma, S., et al. (2024).** *Qiskit HumanEval: An Evaluation Benchmark For Quantum Code Generative Models*. IBM Research. [`arXiv:2406.14712`](https://arxiv.org/abs/2406.14712)
43. **Yang, Z., et al. (2024).** *QCircuitNet / QCircuitBench: A Large-Scale Hierarchical Dataset for Quantum Algorithm Design*. [`arXiv:2410.07961`](https://arxiv.org/abs/2410.07961)
44. **QuanBench & QuanBench+ (2025–2026).** *Benchmarking Quantum Code Generation with Large Language Models*. [`arXiv:2510.16779`](https://arxiv.org/abs/2510.16779); [`arXiv:2604.08570`](https://arxiv.org/abs/2604.08570)
45. **Rasyidi, M. A., & Faiz, S. (2026).** *Benchmarking API Drift in LLM-Generated Quantum Code Across Successive SDK Versions* (`quantum-api-drift`). [`arXiv:2607.04072`](https://arxiv.org/abs/2607.04072) *(see also Qiskit Code Migration with LLMs, [`arXiv:2606.20173`](https://arxiv.org/abs/2606.20173))*
46. **Apak, B., Bandic, M., Sarkar, A., & Feld, S. (2024).** *KetGPT – Dataset Augmentation of Quantum Circuits using Transformers*. [`arXiv:2402.13352`](https://arxiv.org/abs/2402.13352)
47. **Jern, et al. (2025).** *Agent-Q: Synthetic OpenQASM 3.0 Dataset Generation for Quantum LLM Fine-Tuning*. [`arXiv:2504.11109`](https://arxiv.org/abs/2504.11109)
48. **QUASAR (2025).** *QUASAR: Quantum Assembly Code Generation Using Tool-Augmented LLMs via Agentic RL*. [`arXiv:2510.00967`](https://arxiv.org/abs/2510.00967)
49. **Ruiz, F. J. R., et al. (2024/2025).** *Quantum Circuit Optimization with AlphaTensor* (**AlphaTensor-Quantum**). *Nature Machine Intelligence*. [`arXiv:2402.14396`](https://arxiv.org/abs/2402.14396)
50. **Tao, et al. (2026).** *Reinforcement Learning + Commutation-and-Reduction for Scalable Clifford+T Optimization*. [`arXiv:2608.19103`](https://arxiv.org/abs/2608.19103)
51. **Fischbach, et al. (2025).** *A Review on Quantum Circuit Optimization using ZX-Calculus*. [`arXiv:2509.20663`](https://arxiv.org/abs/2509.20663)
52. **Kissinger, A., & van de Wetering, J. (2019).** *PyZX: Large Scale Automated Diagrammatic Reasoning* ([`arXiv:1904.04735`](https://arxiv.org/abs/1904.04735)) & *Reducing T-count with the ZX-calculus* ([`arXiv:1903.10477`](https://arxiv.org/abs/1903.10477))
53. **Burgholzer, L., Quetschlich, N., & Wille, R. (2020–2023).** *MQT QCEC* ([`arXiv:2004.08420`](https://arxiv.org/abs/2004.08420), [`arXiv:2208.12820`](https://arxiv.org/abs/2208.12820)), *MQT Bench* ([`arXiv:2204.13719`](https://arxiv.org/abs/2204.13719)), & *MQT QMAP* ([`arXiv:2301.11935`](https://arxiv.org/abs/2301.11935))
54. **Xu, M., et al. (2022–2023).** *Quartz: Superoptimization of Quantum Circuits* (PLDI 2022, [`arXiv:2204.09033`](https://arxiv.org/abs/2204.09033)) & *QUESO: Automating Quantum-Circuit Optimizer Synthesis* (ASPLOS 2023, [`arXiv:2211.09691`](https://arxiv.org/abs/2211.09691))
55. **Formal & Compiler Primitives**: *VOQC* (Hietala et al., POPL 2021, [`arXiv:1912.02250`](https://arxiv.org/abs/1912.02250)); *TKET* (Sivarajah et al., [`arXiv:2003.10611`](https://arxiv.org/abs/2003.10611)); *Nam et al.* (*npj Quantum Inf.* 2018, [`arXiv:1710.07345`](https://arxiv.org/abs/1710.07345)); *Amy et al.* (Feynman/T-par, [`arXiv:1303.2042`](https://arxiv.org/abs/1303.2042)); *Stim* (Gidney, *Quantum* 2021, [`arXiv:2103.02202`](https://arxiv.org/abs/2103.02202)); *OpenQASM 3* (Cross et al., [`arXiv:2104.14722`](https://arxiv.org/abs/2104.14722)).
56. **Neutral-Atom Compilation**: *Enola* (Tan et al., [`arXiv:2405.06183`](https://arxiv.org/abs/2405.06183)); *DasAtom* (Huang et al., [`arXiv:2408.08288`](https://arxiv.org/abs/2408.08288)); *ZAC* (Lin et al., [`arXiv:2411.11784`](https://arxiv.org/abs/2411.11784)).
57. **Team Assets**: **LuWu** (`arXiv:2612.04231v2`, ZX-calculus bounded-excursion compiler, construction-preserving equivalence); **GraftQ** (`arXiv:2611.35822`, SFT+MaxRL); **End-to-End ML ZX** (`arXiv:2612.07437`).
