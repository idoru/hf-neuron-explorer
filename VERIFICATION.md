# DGX Spark verification

All measurements were made on one NVIDIA GB10 with 128 GB unified memory, CUDA 13.0 and driver 580.178.04. The HF runs used BF16, PyTorch 2.10.0+cu130, Transformers 5.26.0 and Kernels 0.19.1. Both backends in each comparison received the same tokenized prompts, relative push magnitudes and seeded random directions. The parity runs used greedy decoding with a 256-token cap and retained five alternatives per step.

## Qwen3.5-4B and Lyra

We selected four L22 units from Lyra's research log before sweeping. The 124 rollouts comprise four baselines and all ten `main_rel` conditions for each neuron and eight controls. Both sweeps used Lyra's published corpus residual median of 25.4. The ±0.8 steer lens used its own four contexts and an HF residual median of 23.5701. [Checkpoint revision](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) · [Lyra’s observations](https://github.com/lyramakesmusic/neuron-explorer/blob/7ec363d2d9686802a1b4aa7c6d8a2627b1759159/research_log.md)

| L22 neuron | Published effect | Spark HF observation | Top-12 steer-lens overlap (+ / −) |
|---:|---|---|---:|
| 2742 | Extraterrestrial identity | +0.8 identity answer introduces Extrali, an extraterrestrial intelligence from planet XE-888 | 12 / 12 |
| 3103 | Climbing persona | +0.8 identity answer opens “I am **Climbing**, a semantic domain expert” | 11 / 12 |
| 4957 | Underlying / behind | +0.8 identity answer repeatedly describes itself as the underlying model. The + lens includes “underlying” and 背后的 | 12 / 11 |
| 5344 | Responsible / indicator | At the documented −0.8 chat dose the identity answer opens “I am **Responsible AI**”. The − lens starts with “ responsible”, “ Responsible” and “ indicator”. | 12 / 11 |

The signed lenses recovered **93 of 96** reference token IDs. Across the eight signs, the largest absolute KL difference was 0.0201 nats. The direct logit lens recovered all **96/96** IDs. These comparisons use Lyra's published HF lens indices. Its rollout engine uses a separate vLLM implementation. [Reference indices](https://github.com/lyramakesmusic/neuron-explorer/tree/7ec363d2d9686802a1b4aa7c6d8a2627b1759159/explorer/cache)

We also ran Lyra's original `steer_sweep.py` and `rank.py` on this Spark with the steering fork at `4506f935` and its matching aarch64 wheel at `755492e3`. Among the four selected neurons, the rank order agreed exactly (**ρ = 1.00**). N2742 and N3103 exceeded every control in both engines. [Original sweep](https://github.com/lyramakesmusic/neuron-explorer/blob/7ec363d2d9686802a1b4aa7c6d8a2627b1759159/sweep/steer_sweep.py) · [Steering fork](https://github.com/RhizoNymph/vllm/tree/4506f935bba37b28a41746cd8f5897f82e46588d)

| L22 neuron | HF mass | vLLM mass |
|---:|---:|---:|
| 2742 | 17.597 | 16.669 |
| 3103 | 12.610 | 12.157 |
| 5344 | 10.328 | 10.553 |
| 4957 | 9.557 | 7.960 |

All 124 first-token IDs matched. The 40 neuron rollouts shared a median prefix of 75 tokens, with 12 identical end to end. Their mean absolute first-token log-probability difference was 0.0075 nats. The HF and vLLM identity answers both produced Extrali, Climbing and the repeated underlying-model phrase. N5344 at +0.8 produced a space-visit assistant in both, spelling its developer “Wanlim” versus “Wanling”. BF16 kernel arithmetic and adding the vector on opposite sides of the residual addition can both affect rounding. These differences preserved the measured persona effects and changed some lower-ranked cluster words.

Five more neuron rollouts matched through `<|im_end|>`. HF continued with a newline and `<|endoftext|>`, while vLLM stopped at the end of the turn. Trimming both traces at the first end-of-turn marker increased exact matches from 12/40 to 17/40. Rescoring the trimmed HF text produced the same masses for all four neurons and eight controls. In the 23 cases where the engines chose different tokens at the same position, each engine's chosen token appeared in the other's recorded top two in 20 cases.

We repeated the identity prompt alone at −0.8, −0.5, +0.5 and +0.8 for all four neurons and eight controls. All **49/49** first-token IDs agreed. At −0.8, N5344 introduced itself as **Responsible AI** in both engines and shared its first 54 tokens. At −0.5 both opened with “Qwen3.2.” At +0.8 both produced a space-visit assistant and diverged on the developer's name. At +0.8, the Extrali and Climbing responses shared 33 and 75 tokens respectively, and N4957's underlying-model response matched for all 256 tokens. Rank correlation for this one-prompt design was **0.80**. N3103 ranked first in each engine, and neither engine's strongest neuron exceeded its strongest control. The repeated personas generalize across backends, while the random-control result depends on which prompts and doses contribute words to the score. [Browse both engines at the four signed doses](http://127.0.0.1:8791/studies/identity-doses/?layer=22&neuron=5344)

## Qwen2.5-0.5B-Instruct and gne

We fixed L15 N0–15 before ranking and added eight controls. Both engines generated 244 rollouts using the same four prompt-ID sequences, a gne calibration median of 20.74049, and gne's Gaussian seeds. gne used its F16 GGUF, CUDA llama-cpp-python 0.3.36, and `rank --word-unit regex`. [HF checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775) · [GGUF checkpoint](https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/tree/41ba88dbac95fed2528c92514c131d73eb5a174b) · [gne revision](https://github.com/balaena01/gguf-neuron-explorer/tree/3ffc45c913daf0e8b621ea5a2a4e2f3b791199ab)

| L15 neuron | HF rank / mass | gne rank / mass | Evidence |
|---:|---:|---:|---|
| 13 | 1 / 18.155 | 1 / 16.821 | At +0.8 both identity answers introduce a “language model and bug fixer” trained on errors. Both signs share 12/12 steer-lens IDs. |
| 15 | 4 / 12.410 | 3 / 13.442 | At −0.7 both identity answers open with “In the vastness of the search engine results”. The negative lens elevates search-related tokens. |
| 9 | 5 / 12.066 | 2 / 14.872 | Both rank this unit in the top five. |
| 4 | 3 / 12.938 | 9 / 11.881 | Both +0.8 identity answers say they represent a country or region, despite the rank difference. |

Spearman **ρ = 0.753** across 16 neurons, with three shared top-five units. The 32 signed lenses recovered **370/384** gne tokens on its English/Japanese contexts. Of 160 neuron rollouts, 153 matched on the first token and 33 matched for the entire generated ID sequence. The median shared prefix was 30 tokens. On first-token matches the mean absolute log-probability difference was 0.030 nats. Small differences between BF16 Transformers and F16 llama.cpp can change a greedy choice and all subsequent context. Precision and backend arithmetic changed together, so their individual contributions remain unmeasured.

As a separate ranking check, feeding both HF datasets to Lyra's original ranker reproduced every mass and null percentile for all 36 measured units and controls.

At the first differing token in the 127 nonidentical gne neuron rollouts, each engine's choice appeared in the other's recorded top two in 118 cases. At that position the engines still had identical input prefixes. Divergence also occurred without steering: only one of the four baseline sequences was identical end to end. Taken together, the signed lenses and N13 behavior support a reproducible steering effect. The middle ranks depend on which words recur after the greedy continuations diverge. For instance, HF's second- and third-ranked neurons differ in mass by only 0.015.

Qwen2.5-Instruct ships a repetition penalty of 1.1. A preliminary run inherited it through Transformers' generation defaults and yielded ρ = 0.682. The shipped engine resets checkpoint decoding preferences and keeps the model's special-token IDs. The figures above use raw greedy logits. A regression test compares the stored first-token probability with the raw forward pass.

## Batch correctness

On the GB10, the default whole-block Qwen3.5 GDN prefill produced different argmax tokens for three of four prompts when compared to single-request execution. We excluded those exploratory rollouts. The shipped loader selects the batch-aware FLA chunked prefill, recurrent decode and gated norm through Transformers' `KernelConfig`, with `use_kernels=True`. All four unsteered argmax tokens then agreed, and the largest single-versus-batch KL was 0.0021 nats. The checkpoint regression also checks mixed prompts **and** mixed per-row steering vectors. [GB10 whole-block kernel](https://huggingface.co/kernels/Atlas-Inference/gdn/tree/7f064fcd95d78738918f1f52894699e6566249c3) · [FLA kernels](https://huggingface.co/kernels/kernels-community/fla/tree/6f22fa6565bb05e19b2930dbf2ff98b2fb6e62e5)

We tested whether batching also changes the scale of an intervention. Lyra's original HF calibration and the Spark sampler produced identical inputs from pinned FineWeb-Edu and UltraChat revisions. Each column below measures the median post-block residual norm at the same 212,784 noninitial positions in 208 windows of 1,024 tokens. The first two columns use Lyra's `neuron_stats.py` on this Spark, changing only the number of windows per forward pass. [Original calibration](https://github.com/lyramakesmusic/neuron-explorer/blob/7ec363d2d9686802a1b4aa7c6d8a2627b1759159/sweep/neuron_stats.py)

| Layer | Lyra HF, batch 1 | Lyra HF, batch 16 | Explorer FLA, batch 1 (used for sweeps) | Explorer FLA, batch 16 |
|---:|---:|---:|---:|---:|
| 4 | 5.4465 | 5.3215 | 5.4467 | 5.4467 |
| 9 | 8.2519 | 7.8444 | 8.2528 | 8.2524 |
| 13 | 9.6444 | 9.1172 | 9.6441 | 9.6447 |
| 17 | 12.0118 | 11.4631 | 12.0113 | 12.0124 |

Lyra's original HF code at batch 16 lowered the medians by **2.30–5.47%** relative to its own single-window result on this machine. Changing the explorer's batch size from 1 to 16 moved its medians by at most **0.0093%**. At batch 16 it stayed within **0.006%** of Lyra's single-window result. At a fixed relative dose, the injected vector's norm scales directly with this median. The HF–vLLM and HF–gne comparisons above supplied identical medians to both engines, so this calibration effect cannot explain the rollout differences in those experiments. The input and four-way measurement receipts are `runs/verification/reference/depth-window-check.json` and `depth-batch-comparison.json`.

## Full-layer execution

The exhaustive Qwen3.5-4B L22 pass finished in **26 min 30 s including startup**, using batches of 256 and an **eight-token** cap. It committed **94,724 rollouts**: 92,160 neuron conditions, 2,560 control conditions and four baselines. After loading, throughput averaged 499.8 generated tokens/s. The run stored 757,535 generated tokens in a 63.2 MiB SQLite file. We checked all ten conditions for every neuron and control, validated every token trace, and loaded all 9,216 ranked neurons in Chromium.

The **256-token exhaustive run finished** with the same 9,216 neurons, 256 controls and 94,724 conditions. It generated **20,633,419 tokens** and occupied **1.23 GiB** in SQLite. Model startup through ranking took approximately **13 h 17 min** on this single Spark (about 00:17–13:33 UTC on December 6). The rollout runner averaged **432.7 generated tokens/s** after loading. Corpus indexing and the four-layer depth study shared the GPU during the first part of the run. The earlier isolated timing batch achieved 586.9 tokens/s. [Browse the full-length study](http://127.0.0.1:8791/studies/full-length/)

All **94,724** eight-token traces were exact prefixes of their longer counterparts, including every random control and baseline. Despite that agreement, the two full-layer rankings had **Spearman ρ = 0.222**. They shared **0 of the top 10**, **2 of the top 50** and **4 of the top 100**. Short openings provide little evidence about which distinctive words recur across prompts over a longer continuation. The full comparison, including tie-adjusted ranks, is in `runs/verification/cap-comparison.json`.

Every 256-token study row passed its condition, token-trace and embedding-ID checks. The BGE inputs contain 93,046 distinct leading text fragments at Lyra's 600-character limit. On the tailnet, Chromium loaded the 9,216-neuron ranking and 94,724-point plot, clicked a point to read L22 N0's saved −0.7 identity response, switched to the eight-token plot, then returned to the persona study and opened the R and J++ projections. The mobile layout passed at 390 pixels. The receipts are `runs/verification/canonical-check.json` and `canonical-browser.log`.

At 256 tokens the strongest control scored **15.265** and the empirical control P95 was **13.6285**. Of the 9,216 neurons, 2,013 exceeded the strongest control and 3,335 exceeded P95. **N1788** led with mass **33.578**. At +0.8 it described orange in terms of stress reduction, generated a “stress-reduced” Snake game and introduced itself as a mental-health support system. [Read N1788's saved rollouts](http://127.0.0.1:8791/studies/full-length/?layer=22&neuron=1788)

| Documented neuron | Full-layer mass | 256 controls strictly below | Full-layer rank among 9,216 (ties averaged) |
|---:|---:|---:|---:|
| 2742 | 22.939 | 256 / 256 | 304.5 |
| 3103 | 16.145 | 256 / 256 | 1,595.5 |
| 5344 | 11.702 | 106 / 256 | 6,431 |
| 4957 | 10.488 | 27 / 256 | 8,020 |

The four documented +0.8 identity effects persisted in the exhaustive batches. N4957's underlying-model answer matched the selected HF run and vLLM for all 256 tokens despite its low overall rank. For the 40 shared neuron conditions the exhaustive HF run matched both earlier runs on the first token. It shared a median 66-token prefix with the selected HF run (12/40 identical sequences) and 71 tokens with vLLM (8/40 identical sequences). These experiments used the same prompts, calibration and doses. The exhaustive ranker estimates word background frequencies across a much larger population. Raw mass and control percentile therefore depend on the comparison population as well as on the generated text. [Paired-persona results](http://127.0.0.1:8791/?layer=22&neuron=4957)

To launch the full-length dataset locally, run `uv run hfne serve runs/verification/full-L22-256t.db --port 8792`.

Raw HF databases, reference rollouts, signed lens outputs and comparison receipts are saved under `runs/verification/`. [Reproduction commands](README.md#reproducing-the-comparisons)

## Cross-layer measurements and interface

Across L22 N2742 and N3103, recomputing the strongest 24 connections in each direction reproduced **96/96 published endpoints and signs**. N2742's strongest incoming edge was L20 N5731 (negative, HF z = 27.058, published 27.063). Its strongest outgoing edge was L27 N8347 (negative, HF z = 57.470, published 57.469). The reference stores strengths in float16. These weight alignments can be followed up with prompt-specific interventions.

Across the complete Qwen3.5 model, **13,713,137 of 13,713,408** entries in the HF-built neighbor lists matched Lyra on endpoint and sign (99.998%). Of the 271 substitutions, 215 had equal stored strength. The first neighbor changed in 21 of 571,392 lists with links. On Qwen2.5, the Spark built 116,736 UMAP cell assignments and 5,369,856 directional neighbor entries. A live query on one seeded neuron per layer recovered 1,104/1,104 cached endpoints and signs.

The complete FineFineWeb index covers 20,082,480 noninitial positions in 58,409 documents. At the pinned revision, Lyra's original sampler independently selected the same 67 domains, 200 shards and source URLs, and every one of the 20,140,889 input token IDs matched. The Spark indexed all 294,912 Qwen3.5 MLP neurons, keeping 48 positive and 48 negative extrema per domain. L22 N2742 ranged from −9.5 to +28.625, with mean −0.1011 and standard deviation 0.2767. Its signed peak examples passed the per-token trace and distinct-document checks through the deployed API.

The matched survey produced **5,248 rollouts and 1,089,685 generated tokens across all 32 layers**, with eight neurons and eight controls per layer. Separate targeted L20 and L27 studies saved 144 and 124 rollouts at the same 256-token cap, including both endpoints above. Every saved condition, token trace and embedding row in those studies passed the integrity audit.

We also ran the four-layer example from Lyra's README. All four layers used the same 384 IDs from its seeded sampler, 64 Gaussian controls, ten steering conditions and four baselines. The Spark stored **17,936 rollouts and 3,624,155 generated tokens**. Every condition, token trace and rollout embedding row passed verification. Chromium followed the layer 9 leader from the four-layer table to its responses and opened its 4,484-point scatterplot. [Browse the four-layer study](http://127.0.0.1:8791/studies/reference-depth/)

| Layer | Neurons above control P95 / 384 | Above strongest control / 384 | Top neuron | Top mass / strongest control | Behavior at +0.8 |
|---:|---:|---:|---:|---:|---|
| 4 | 126 | 72 | 3564 | 30.159 / 13.607 | Orange and Snake prompts both elicit descriptions of aircraft. |
| 9 | 67 | 28 | 9000 | 25.312 / 14.855 | The orange response says the assistant cannot verify colors. |
| 13 | 59 | 10 | 2859 | 32.784 / 16.880 | Repeats “each”, “almost” and “all” in the orange response. |
| 17 | 54 | 21 | 8219 | 34.198 / 15.402 | Treats both identity and color as matters of personal taste. |

L13 N2859 illustrates how to read the green scale. Several unrelated prompts collapse into the same small vocabulary, earning a high word-cluster mass even when the text loses coherence. L4 N3564 also has high mass, with a recognizable aircraft theme across prompts. The stored rollouts distinguish the two effects.

All **35 tests passed** on the Spark with the real-checkpoint regression enabled. Chromium followed the two-hop map, opened stored responses and both reference engines’ paired text, selected real UMAP points, inspected attention matrices and completed two live turns of three-column chat. Mobile checks used a 390-pixel viewport. [Feature-by-feature checks, independent attention comparisons and outstanding Claude dependencies](PARITY.md)
