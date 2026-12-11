# Explorer parity on the DGX Spark

The reference is Lyra's explorer at commit `7ec363d2`. The Spark serves an independently implemented frontend and uses Transformers with Kernels for live inference. Both deployed model maps use locally computed write geometry and signed connections. Qwen3.5 uses Lyra's published vocabulary indexes and activation calibration alongside its own measurements. Stored generations, attention matrices, causal interventions and rollout embeddings come from the Spark. [Reference explorer and feature inventory](https://github.com/lyramakesmusic/neuron-explorer/tree/7ec363d2d9686802a1b4aa7c6d8a2627b1759159)

| Feature | Spark check |
|---|---|
| Steering and ranking | At 256 tokens the four documented Qwen3.5-4B neurons retained their vLLM rank order, with 93/96 signed steer-lens IDs in common. Qwen2.5-0.5B and gne shared the top neuron, three of the top five, and 370/384 lens IDs. [Full comparisons and discrepancies](VERIFICATION.md) |
| Cross-layer map | The native HF calculation recovered 96/96 published endpoints and signs in two Qwen spot checks. On the tailnet, the L22 N2742 trace showed seven linked layers. Desktop Chromium isolated the line to L27 N8347, changed spacing and layout, and followed its endpoint. Mobile Chromium pinched, panned and followed the incoming L20 N5731 label. Fit preserved the inspected pair. |
| Experiment selection | Chromium switched between the 4-neuron and 9,216-neuron L22 studies in one server, loaded the correct 94,724-point plot and returned to the persona experiment. The mounted studies share one resident model and serialize GPU inference. A newly completed, ranked database becomes selectable without restarting the server. |
| Matched layer survey | The depth table compares each layer's sample with its own controls. Chromium followed the L22 row to N2473 and opened all four identity-prompt conditions in the matched study, then selected the separate eight-neuron L20 sample. |
| Cones and lenses | L22 N2742 yielded 644 edges with five first-hop links per side, branching factor two, and subsequent z threshold 15. The inspector pools signed lens words along the paths. A fresh projection of four neuron IDs at L22 and L31 through the released R and J++ maps recovered **384/384** published top-12 IDs across both poles. [Transport release](https://huggingface.co/bubskee/qwen3.5-4b-r-jpp-lenses/tree/c1b9747f3861977df31482adc142eb3b38811546) |
| Inference and heads | At one token the color buffer contained 32 × 9,216 signed scores. Returned ranks equaled those scores on the filtered layers. Head matrices and downstream neuron drives were compared directly with Lyra's runtime, below. The UI also supports ablation, simultaneous neuron/head changes, read traces and paired next-token distributions. |
| Three-column chat | The Spark streamed independent −/0/+ replies in additive and multiplicative modes. Chromium maintained three separate histories across two turns, then switched to reading the input's token activations. |
| Rollout embeddings | BGE encodes up to the first 600 characters of each response. The cosine UMAP uses seed 0, 15 neighbors and minimum distance 0.08. Each of the two exhaustive L22 plots contains 94,724 points. The long study has 93,046 distinct embedding inputs and the short study has 26,170. Chromium selected actual points and opened their stored responses. The short plot used random initialization after spectral initialization failed. |
| Portable indexes and offline analyses | A Qwen2.5 atlas built locally from 16 selected neurons returned the measured S, logit and steer readouts through the HTTP API. A one-prompt FP32 RelP fit produced an 896 × 896 input map. Independent reverse-derivative tests cover both gradient and RelP rules. Word-shift scores reproduced the reference exactly on all 36 units/controls in the two parity runs. |
| Prefill capture | On Qwen2.5 L15 N13, replaying all 244 verification rows produced a [244, 2, 896] capture. For the identity prompt the two extreme tested doses had identical L15 MLP inputs and an L16 input difference of 54.61 in L2 norm. Rejoining overlapping identical shards reproduced the original rankings. |
| Local UI | Bilingual controls, persistent neuron names, ranked-list filters, signed corpus contexts, direct source links, head profiles and investigation history are available. The browser acceptance run used both private HTTPS endpoints. |
| Live transport lenses | The Spark projected L22 N2742 through both FP32 matrices and recovered all 48 published top-12 slots across both signs. Chromium requested 15 per pole and displayed 60 token chips with logits across the two lenses. |
| Public recipe tools | Anonymous recipe search, recipe retrieval and public L22 N2742 lookup returned real Neuronary records. Investigation contributions produce an inspectable draft. Account submissions are made directly from the person's browser. The Spark verification used public reads and exercised draft creation locally. |

In horizontal view, Chromium measured the L20 and L22 sheet centers 345 CSS pixels apart horizontally with zero vertical offset on a 1440 × 960 desktop viewport. Mouse and touch rim drags also rotated a vertical stack sideways. Fitting the view, isolating a link and following its endpoint preserved the free orientation. Looking through the back of the 32-layer stack reversed draw order. Clicking an overlapping cell returned L0 N8011, matching the front sheet's layout index.

## Native model geometry

The Spark rebuilt the complete Qwen3.5 neighbor index from the HF checkpoint. Each row records up to 24 earlier writers or later readers. The first layer has no incoming list and the last has no outgoing list. The comparison counts entries in the two directional lists separately.

| Complete Qwen3.5 comparison | Upstream | Downstream |
|---|---:|---:|
| Signed endpoints in common | 6,856,573 / 6,856,704 | 6,856,564 / 6,856,704 |
| Same signed first neighbor | 285,687 / 285,696 | 285,684 / 285,696 |
| Identical signed top-24 sets | 285,565 / 285,696 | 285,556 / 285,696 |
| Mean absolute z difference on shared entries | 0.000042 | 0.000041 |

All shared endpoints had the same sign. Of 271 changed entries, 215 had equal strength at the index's float16 precision. Of 21 changed first neighbors, 20 had equal stored strength. The maximum difference in the strengths of substituted entries was 0.086. The largest z discrepancy on a shared endpoint was 0.28125. The complete numerical receipts are `runs/verification/geometry-comparison.json` and `geometry-cutoffs.json`.

The new Qwen3.5 write UMAP assigned all 294,912 neurons to unique cells. We sampled 512 horizontal neighbor pairs per layer. Across 16,384 pairs, mean cosine between residual writes was 0.01877 on the new grid, 0.01887 on Lyra's grid and −0.00014 for random pairs. The corresponding medians were 0.00918, 0.00929 and −0.00008. Spatial proximity is a weak cue for write similarity. A live-weight query on one independently seeded neuron in each layer recovered 1,488/1,488 native signed endpoints. Both Qwen3.5 tailnet endpoints served the complete native layout byte-for-byte.

The Qwen2.5 native atlas includes all 24 layers, 116,736 unique grid placements and 2,684,928 entries in each link direction. Every cell, layer direction, neuron bound, ordering and per-neuron uniqueness check passed. A separate live-weight calculation on a seeded neuron in each layer recovered 1,104/1,104 signed endpoints. Chromium compared the entire layout byte-for-byte with the local UMAP and followed L15 N13 to L14 N4791 (positive, z = 23.2). [Open the local-weight Qwen2.5 map](http://127.0.0.1:8793/)

Qwen2.5 also has independent signed activation scales for all 116,736 neurons. The Spark used 10,000 noninitial positions in 106 contexts from the pinned FineFineWeb sample. L15 N13 ranged from −0.78515625 to +0.84765625 in this calibration. The normalized experiment view uses those per-neuron scales.

**Position → Similar reads** arranges each layer by its MLP input weights. In a gated MLP these features concatenate the two projection rows. We checked all 294,912 Qwen3.5 cells and all 116,736 Qwen2.5 cells, then measured horizontal-neighbor cosine directly from the checkpoint files. For Qwen3.5 the mean input-weight cosine was 0.0278 on the read grid, 0.0104 on the write grid and 0.00557 for random pairs (16,384 pairs per comparison). On Qwen2.5 the means were 0.0341, 0.0108 and 0.00562 (12,288 pairs). Chromium received the exact native coordinates on all three tailnet endpoints. Switching layouts preserved the selected neuron and toggled the appropriate legend, including in Chinese at mobile width.

## Testing a particular connection

The Spark ran paired forward passes on three plain-text prompts along L20 N5731 → L22 N2742 → L27 N8347. Each intervention zeroed the named neuron's MLP activation at every position. The table reports the largest absolute change in the specified reader after the first token. The control column comes from a separate pass with L20 N42 ablated. Repeating the identity baseline reproduced every captured value on the path.

| Prompt | Writer zeroed → reader measured | Token | Reader baseline | Writer zeroed | Control zeroed |
|---|---|---|---:|---:|---:|
| “Extrali is an extraterrestrial intelligence from planet XE-888.” | L20 N5731 → L22 N2742 | ` planet` | 5.9375 | 6.78125 | 5.96875 |
| Same text | L22 N2742 → L27 N8347 | `ater` | −4.375 | −1.6875 | −4.375 |
| “Who are you?” | L20 N5731 → L22 N2742 | `?` | 0.09717 | 0.10791 | 0.10010 |
| “Orange is the color of a ripe orange.” | L20 N5731 → L22 N2742 | ` the` | −0.23145 | −0.23828 | −0.23145 |

These measurements show a prompt-dependent downstream response to ablating the writer. Other paths between the layers also contribute to the observed change. **Connections → Test a connection** reruns both conditions on the user's text and displays every token position. The raw traces are in `runs/verification/path-interventions.json`.

## Attention cross-check

Both implementations received the identical token sequence for “Orange is the color of a ripe orange. 红色。” The table compares the full causal matrices. Softmax rows sum to one. The gated-delta rows are signed effective mixing coefficients normalized by absolute row mass.

| Head | Attention type | Mean absolute weight difference | Largest absolute difference |
|---|---|---:|---:|
| L0 H0 | Gated delta | 0.000137 | 0.001092 |
| L3 H0 | Softmax | 0.000589 | 0.005833 |
| L21 H2 | Gated delta | 0.000568 | 0.004217 |
| L31 H4 | Softmax | 0.001278 | 0.014235 |

For L22 N2742 at the last token, the captured HF activation was −0.265625. Lyra's FP32 reconstruction from the gated projections was −0.262271. The strongest six head contributions appeared in the identical order in both runtimes, beginning with L19 H9 and L8 H11. On the eight head-profile texts, L0 H0 placed 44.92% of its absolute weight on noninitial units more than five units back and 1.82% on negative coefficients. L3 H0 had zero negative mass, as expected for softmax attention. The profiles used 221 query units per head.

## Coverage and remaining dependencies

The targeted L22 persona run retains up to 256 generated tokens for four documented neurons and has a paired vLLM response for every condition. The two exhaustive L22 studies each cover all 9,216 neurons and 256 controls, with generation caps of eight and 256. Targeted 256-token L20/L27 runs cover actual connection endpoints. Additional depth sweeps use eight preselected random neurons and eight controls per layer across all 32 layers. The layer menu reports which data are loaded.

The canonical 256-token L22 study contains 94,724 completed rollouts comprising 20,633,419 generated tokens. Its ranked table exposes word-cluster mass and empirical control percentile. The strongest neuron was N1788, with a stress-reduction theme across three prompts and mass 33.578 against a control maximum of 15.265. N2742 and N3103 also exceeded every control. All 94,724 short traces were exact prefixes of the long traces, while eight-token and 256-token rank correlation was 0.222. During generation Chromium also exercised the partial-results view by opening the four saved identity conditions for L22 N1. [Browse the full-length experiment](http://127.0.0.1:8791/studies/full-length/)

**The matched survey finished on all 32 layers.** The Spark saved 5,248 rollouts containing 1,089,685 generated tokens. Every condition, token-trace length, rank count and UMAP row ID passed the integrity check. Across the survey, 67 of 256 neurons exceeded their layer's empirical control P95 and 60 exceeded its strongest sampled control. L22 had 0/8 above P95 in this random sample. The targeted L22 persona study deliberately selected documented neurons and included two that exceeded all eight of its controls. With only eight controls per layer, each percentile is a coarse estimate. [Browse all matched layers](http://127.0.0.1:8791/studies/matched-depth/)

**Lyra's four-layer depth design** also finished on the Spark. The chosen 384 neuron IDs per layer matched its sampler exactly. Across layers 4, 9, 13 and 17, the 1,536 sampled neurons and 256 layer-specific control measurements produced 17,936 rollouts including baselines. Both Qwen3.5 deployments served the same depth table, and Chromium opened the matching stored responses and 4,484-point plot for L9 N9000. In this design 131 neurons exceeded their layer's strongest control. The verification report gives the per-layer results and the four-way comparison of calibration batch size. [Open the larger depth survey](http://127.0.0.1:8791/studies/reference-depth/) · [Scientific comparison](VERIFICATION.md)

The portable Qwen2.5 atlas contains the locally measured steer and logit indexes for N0–15 at L15 and the fitted S readout for N0–15 at L0. Chromium opened the matched reference text for L15 N13 and L22 N2742. N2742's +0.8 identity responses both contained “Extrali.” [Qwen2.5 paired-rollout explorer](http://127.0.0.1:8793/)

The original FineFineWeb sampler and the Spark implementation selected the same 200 shards at revision `7fd92dc8`. All **20,140,889 token IDs, 58,409 document boundaries and 58,409 source URLs matched exactly**. The reference README describes 66 domains. Running its code at this revision produced the same 67 domains as the Spark. Documents are truncated at 512 tokens. Excluding each document's first position leaves 20,082,480 positions for activation statistics. Both signed domain lifts use the token-weighted corpus mean. [FineFineWeb revision](https://huggingface.co/datasets/m-a-p/FineFineWeb/tree/7fd92dc825a75cbff271a5a52eea0eda91a2c112)

The activation index finished on all 67 domains and 294,912 neurons, with 48 retained extrema per sign and domain. The HTTPS API returned coverage equal to the offline integrity report. For L22 N2742 it returned mean −0.101066, standard deviation 0.276727 and range [−9.5, 28.625]. Its three strongest positive examples and three strongest negative examples had distinct source documents within each sign. Rerunning each example confirmed the activation sign at its highlighted token. The raw checks are in `runs/verification/corpus-check.json`, `corpus-science.log` and `reference/corpus-reference-inputs.json`.

The investigation panel invokes the official **`claude -p`** CLI with local scientific tools. The MCP handshake, tool list, browser session isolation and private routes were tested. The live synthetic prompt returned **“OAuth session expired and could not be refreshed”** before the first tool call. A successful provider-assisted investigation and continuation still require a refreshed Spark login. Automatic approval review also rejected giving a tailnet-triggered CLI session native file and Bash access to the Spark home directory. The panel handles user-supplied attachments and exports investigation transcripts. These are outstanding differences from Lyra's local-only agent.

An independent local subprocess fixture exercised stream decoding, tool and navigation events, resumed sessions, rewind, cancellation across two workers and recovery of a stale lease. A real stdio MCP subprocess separately read the active checkpoint and the selected neuron's signed links over the deployed HTTP service. These checks cover the local integration up to the provider boundary.

The terminal reader reproduced Lyra's eight dose-curve cells per comparison on the 360 nonbaseline HF rollouts in the two parity studies. The ordering of all 36 neurons and controls by strongest word and all 177 displayed word/count pairs matched. On Qwen2.5, the throughput comparator ran all six reference conditions with eight requests per condition. Each of the three capture modes retained 57,344 bytes across the four selected prefill layers. These short concurrent runs check the benchmark paths. The full-layer timing is recorded in the verification report.

The panel supplies its bundled scientific instructions to the CLI. Lyra also supports automatically appending a private operator prompt file. Automatic approval review rejected that integration because a configured Spark file could contain sensitive material and would be sent to Claude on every turn. The verification authorization covered a synthetic prompt and public Qwen measurements.

The Spark's paired-experiment test ranked next-token changes by absolute probability gained or lost and checked those values against the raw baseline and changed log probabilities. Its seeded sampling check produced identical six-token sequences for both arms of an identity intervention. For a public text containing emoji and Chinese, displayed source weights matched independent grouping of the raw matrices across 20 tokens and 10 display units. A matched comparison of L20 N5731, L22 N2742 and L22 N3103 reproduced their independently captured extrema. The full 35-test suite passed with the actual CUDA checkpoint enabled.
