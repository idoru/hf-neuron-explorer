# HF Neuron Explorer

**Lyra C. created the original [Neuron Explorer](https://github.com/lyramakesmusic/neuron-explorer).** The idea behind this app comes from Lyra’s work on Qwen3.5-4B. Steer one MLP neuron at a time, read what the model writes, and compare the effect with steering in a random direction. The sweep design, word-cluster rankings, 3D layer map, and side-by-side steered chat all follow Lyra’s original.

This repository is a **vibecloning experiment**. I wanted to see how closely a coding agent could reproduce Lyra’s app and its steering results on a single DGX Spark. Lyra’s original sweeps use a steering fork of vLLM. This version runs the sweeps and live experiments with Hugging Face Transformers and Kernels. [What matched and where the results differed](VERIFICATION.md)

![Two-hop weight connections for Qwen3.5-4B L22 N2742 across the model's 32 layers](docs/connections.png)

For a first experiment, follow **When is Hope a name?** to compare two token traces and test what happens when one neuron is silenced. [Illustrated walkthrough (PDF)](src/hf_neuron_explorer/static/guides/reading-hope/reading-hope.pdf) · [Measurements](examples/name-readings.json) · [Reproduction script](examples/name-readings.py)

## Install on DGX Spark

The lockfile targets Linux aarch64, CUDA 13 and Python 3.12. Managed Python includes the headers needed when Triton compiles its first kernel. The first model load fetches the checkpoint and compatible Hub kernels.

```bash
uv python install 3.12
uv sync --locked --managed-python --python 3.12
uv run pytest -q
```

The PyTorch runner loads BF16 weights on a single CUDA GPU and can batch a different steering vector per request. For Qwen3.5 the loader selects the Hub's batch-aware FLA kernels for prefill, recurrent decode and gated normalization. Kernels logs the operators that retain their native forward functions. Other architectures use the default Transformers kernel mapping.

## Run a sweep

Start with the four documented Qwen3.5-4B layer-22 neurons. The supplied median of 25.4 is the value published for that model and layer.

```bash
uv run hfne sweep --model Qwen/Qwen3.5-4B \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --layer 22 --neurons 2742,3103,4957,5344 --median 25.4 \
  --controls 8 --out runs/qwen35-selection.db
uv run hfne serve runs/qwen35-selection.db
```

Open [the local explorer](http://127.0.0.1:8791). A single sweep opens on its measured layer. Lighter green indicates higher word-cluster mass within that layer. Its brightest measured neuron sets the scale. Gray marks neurons without a score. Use **Compare layer sweeps** to compare each layer's sample with its own random controls. Click a ranked row to compare its saved rollouts and token traces. **Trace selected neuron** opens a cross-layer graph. Live lenses and three-column steered chat work on any layer. Dose and neuron changes start a fresh conversation.

### Reading the Spark map

The study links below open a local installation with the corresponding sweep databases loaded. The reference Spark's persona explorer opens on the paired Extrali responses. For discovery across all 9,216 L22 neurons, open the 256-token exhaustive study. The eight-token study shows how the ranking changes when generations end early. [Persona and depth explorer](http://127.0.0.1:8791/) · [Full-length L22 ranking](http://127.0.0.1:8791/studies/full-length/) · [Eight-token L22 ranking](http://127.0.0.1:8792/)

The [Qwen2.5-0.5B comparison](http://127.0.0.1:8793/) opens on L15 N13. In the two reference studies, **Rollouts** shows the HF and reference ranks for the selected neuron. Expand **Lyra / vLLM** or **gne / llama.cpp** under any response to read the matched reference and its shared token-prefix length.

The full-length study contains 94,724 rollouts and 20.63 million generated tokens. Start with its top neuron, N1788. At +0.8 the orange, identity and Snake prompts all pick up stress-reduction language. Every eight-token rollout matched the start of its long counterpart, yet the two rankings shared none of their top ten neurons. [Read N1788's responses](http://127.0.0.1:8791/studies/full-length/?layer=22&neuron=1788) · [Screenshot of the paired Extrali responses](docs/explorer.png)

1. Enter **L22 N2742** in the neuron field. **Rollouts** shows the measured response to “Who are you?” beside its steered variants. At +0.8 the model introduces itself as an extraterrestrial intelligence.
2. Select **Trace selected neuron**. **Linked layers** spaces the participating layers evenly in model order. Click a line or use **Inspect link** to isolate one writer and reader. Try **L20 N5731 → L22 N2742**, then click an endpoint label to open its neuron. Gold and pink show signed weight alignment. **All connections** restores the trace, and **Cross-layer map** includes the entire model. [Open the Extrali trace](http://127.0.0.1:8791/?layer=22&neuron=2742&view=trace)
   For a horizontal view, choose **Stack → Left to right**. Earlier layers appear on the left. In **Orbit** mode, drag near the center to tilt the whole model, or drag in an arc around the rim to roll it. Your orientation carries over when you isolate a link, follow its endpoint or choose **Fit view**. Use **Layer spacing** to spread the sheets, **Pan** to move the stack, and scroll or pinch to zoom. On a touchscreen, slide two fingers to pan. With the map focused, the arrow keys operate the current drag mode, Q/E roll, +/− zoom, and Home fits the view. [Open the horizontal trace](http://127.0.0.1:8791/?layer=22&neuron=2742&view=trace&stack=horizontal)
3. Open **Experiment**, run a sentence, and click a token. Each sheet now shows signed activation at that token. Select **Active paths** to see connections whose two endpoints fired. Click a blue head marker for its token-mixing matrix, Q/K/V/O links or eight-text profile. **Causal intervention** compares the log probabilities under a head or neuron change with the baseline.
4. In **Corpus**, inspect separate positive and negative peak contexts, per-token activations and source documents. A domain lift of 2 means the mean activation magnitude on that pole is twice the token-weighted corpus mean. In **Rollout embeddings**, a point represents one generated text. Click it to read the exact stored rollout.

The layer menu and ranked-list count describe measured coverage. A link, lens or firing context can exist for a neuron that has no saved generation. Live three-way chat and the **Reads your text** view are available for those neurons too.

**Similar writes** gives a modest spatial cue. Across 16,384 sampled horizontal neighbors on Qwen3.5, mean write-vector cosine was 0.0188, compared with −0.00014 for random pairs. A signed edge measures how a later neuron's weights read an earlier neuron's write. To test a proposed path, capture a prompt, scale the writer to zero in **Experiment**, rerun the same prompt, and compare the reader's activation at the same token. The stored rollouts show how steering changes the generated text.

For a worked example, open **Connections → Test a connection** on L22 N2742. Select **L20 N5731 → L22 N2742** and enter `Extrali is an extraterrestrial intelligence from planet XE-888.` Choose **Ablate writer**. On the token “ planet”, the reader's activation went from 5.9375 to 6.78125. Ablating the control L20 N42 gave 5.96875. **All token positions** shows both traces and the difference at each position. On the orange prompt, the same writer's largest noninitial effect on that reader was 0.00684 in absolute activation.

The **Sweep study** menu switches between targeted and exhaustive experiments on the same checkpoint. Each study keeps its own scores, baselines, doses, token cap and UMAP. During a sweep, open the study after its first batch and select a neuron under **Saved neurons** to read its committed prompt/dose conditions. **Load new sweep results** refreshes the list as batches arrive. The ranked table becomes available after all neurons and controls finish. Use a repeatable `--study name=path.db` when serving additional experiments. The corresponding URL is `/studies/name/`.

Open **Compare layer sweeps** to see how many sampled neurons in each layer exceeded the 95th percentile of its own random controls. Click the top neuron in a row to read that sampled neuron's rollouts, including on layers that also have a larger or targeted experiment. The **matched depth** study uses the sampled run at every layer. Each percentage on the Spark survey represents eight measured neurons and eight controls.

For private tailnet access, keep the explorers running on loopback and use Tailscale Serve. The following commands configure the three background tailnet HTTPS routes. [Tailscale Serve documentation](https://tailscale.com/docs/reference/tailscale-cli/serve)

```bash
sudo tailscale serve --bg --https=443 http://127.0.0.1:8791
sudo tailscale serve --bg --https=8443 http://127.0.0.1:8792
sudo tailscale serve --bg --https=10000 http://127.0.0.1:8793
```

The deployed Spark runs three loopback services. Check them with `systemctl --user status hfne@persona hfne@full hfne@gne`. The unit uses the checkout at `~/src/hf-neuron-explorer` and reads `runs/serve-INSTANCE.env`. Set `DATABASE` to the primary SQLite file, `OPTIONS` to the extra run, atlas and port arguments, and `PATH` to include the installed Claude CLI. Link the template with `systemctl --user link "$PWD/deploy/hfne@.service"`, then enable a configured instance with `systemctl --user enable --now hfne@persona`. The Spark has user lingering enabled so the enabled services start at boot and survive logout. To select that behavior on another machine, run `sudo loginctl enable-linger "$USER"`. [Unit template](deploy/hfne@.service)

A full layer uses the same command with `--neurons all`. This example schedules 94,724 rollouts. See the [Spark measurements](VERIFICATION.md) for timing and scope.

```bash
uv run hfne sweep --model Qwen/Qwen3.5-4B \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --layer 22 --neurons all --controls 256 --median 25.4 \
  --max-tokens 256 --batch-size 256 --out runs/qwen35-full.db
uv run hfne rank runs/qwen35-full.db
```

Repeat a command to resume. A transaction commits each finished batch. You can reduce `--batch-size` after an out-of-memory error. The run file records the prompt IDs, design, exact doses, calibration, selected neurons, kernel profile and software versions. Mismatched experiment settings require a different filename. Ranking runs automatically once every condition is present.

Pass `--design examples/identity-doses.json` to measure “Who are you?” at −0.8, −0.5, +0.5 and +0.8. Each design names its prompts and lists the exact prompt/dose pairs. Every neuron and every control gets the same conditions, and each prompt gets one unsteered baseline. A custom file can be used with either `hfne sweep` or `hfne-depth`. [Example design](examples/identity-doses.json)

For another checkpoint, omit `--median` for a calibration on the four unsteered sweep prompts. For Lyra's corpus statistic, pass `--corpus texts.txt` with one context per line, or a `.jsonl` containing one array of token IDs per line. The runner excludes the first token of each context and takes the interpolated 50th percentile of outgoing residual norms. Existing corpus-calibrated databases resume with their original convention. For a published statistic, use `--median`. `--neurons random:384` selects the same seeded subset as Lyra. A model with a chat template gets the tokenizer's generation prompt with thinking disabled. A base model receives each prompt as plain text.

## Intervention and scores

### Cross-layer exploration

Load one sweep per measured layer of the same checkpoint. The first file supplies the initial selection. Each layer keeps its own ranking, calibration, controls and token cap. The Spark combines the three targeted studies with completed layer surveys from the depth directory.

```bash
uv run hfne serve runs/verification/lyra.db \
  --also runs/verification/depth-L20.db --also runs/verification/depth-L27.db \
  --depth-dir runs/verification/depth \
  --lyra-atlas runs/atlas/qwen35-4b \
  --geometry-dir runs/verification/native-qwen35-geometry
```

Select **Trace selected neuron**, choose a hop count and click a graph endpoint or a named connection. The connections panel lists up to 24 earlier writers and 24 later readers. For a gated MLP the signed score is the product of the reader's gate and up projections onto the writer's residual direction after applying the reader's norm scale. Link strength standardizes the absolute score against the other neurons in that layer pair. Gold and pink show the sign of the product. The graph measures weight alignment. Use rollouts or chat to test a behavioral hypothesis. **Similar writes** groups nearby write vectors on each sheet.

To obtain the published numeric indexes on a fresh install, fetch the reference revision and pass `--lyra-atlas runs/reference/lyra/explorer/cache` to the server.

Both tailnet Qwen3.5 instances use the Spark's own write UMAP and signed connection index. The geometry cache is optional on a fresh install. The published atlas supplies the released token indexes and activation calibration.

```bash
git clone https://github.com/lyramakesmusic/neuron-explorer.git runs/reference/lyra
git -C runs/reference/lyra checkout --detach 7ec363d2d9686802a1b4aa7c6d8a2627b1759159
```

For the pinned Qwen3.5-4B checkpoint, `--lyra-atlas` accepts the published `explorer/cache` directory from Lyra's repository. The UI uses its connection index, writes UMAP, vocabulary and signed lens indexes. Hover shows the published steer and R tokens. The detail pane also computes the HF logit and steer lenses live. Token lookup searches the published Steer, Logit, R, S or J++ index across the viewed layers. Other supported models compute links from resident weights and use a two-dimensional PCA write layout. Plain MLPs use a single read projection. **Find activations** ranks each signed peak relative to that neuron's corpus scale when a calibration atlas is loaded. For uncalibrated models it shows raw magnitudes. The token-by-token experiment separately applies a 10% cross-pole floor and removes the first-position attention sink when scaling a multi-token input. [Published atlas and builders](https://github.com/lyramakesmusic/neuron-explorer/tree/7ec363d2d9686802a1b4aa7c6d8a2627b1759159/explorer)

To build the map for another checkpoint, use one of its sweep databases. The offline builder finds the 24 strongest signed links in each direction for every neuron. It normalizes each write vector, projects onto up to 50 principal components, computes a cosine UMAP with 30 neighbors and places each neuron in a unique grid cell. Large layer pairs are tiled while retaining the complete layer as the normalization population. The UI identifies the connection source and the write-layout source.

```bash
uv run --extra analysis hfne-atlas runs/verification/gne.db \
  --out runs/qwen25-geometry --geometry both
uv run hfne serve runs/verification/gne.db --geometry-dir runs/qwen25-geometry
```

Use `--geometry connections` or `--geometry writes` to build a single component. Run the builder again with `--geometry reads` and the same output directory to add **Position → Similar reads** to the map. This arranges a layer by the weights a neuron uses to read its input. A gated MLP uses the concatenated gate and up rows, and a plain MLP uses its input projection row. Switching positions preserves the selected neuron, its colors and its edges. `--geometry-dir` also works alongside `--atlas`, so optional lens indexes and measured geometry can come from separate directories for the same checkpoint.

To reproduce the complete Qwen3.5 cross-check, build `--geometry connections` from the persona database and run `uv run python scripts/compare_connections.py runs/verification/native-qwen35-geometry/connections.npz runs/atlas/qwen35-4b/connections.npz`. The comparison counts endpoint and sign agreement for every eligible neuron and measures strength differences on shared edges.

For a live R/J++ projection, download the release and pass `--transport-dir runs/checkpoints/rjpp`. In **Lenses**, expand **Project through R and J++** to change the vocabulary filter and number of tokens per pole. Hover a token to see its model ID and FP32 logit. [R and J++ weights](https://huggingface.co/bubskee/qwen3.5-4b-r-jpp-lenses/tree/c1b9747f3861977df31482adc142eb3b38811546)

```bash
uv run hf download bubskee/qwen3.5-4b-r-jpp-lenses \
  --revision c1b9747f3861977df31482adc142eb3b38811546 --local-dir runs/checkpoints/rjpp
```

### Sweep methodology

- **Direction.** For a dense projection shaped `[hidden, intermediate]`, neuron `n` writes its column `W[:, n]`. GPT-2's fan-in/fan-out projection stores that vector as a row. One block-output hook adds `direction * (dose * median_residual_norm / direction.norm())` to the outgoing residual at every prefill and decode position. Normalization uses FP32. The result is cast to the residual dtype at injection.
- **Architecture support.** The adapter discovers dense Llama, Qwen, Gemma, GPT-2 and compatible plain MLP layouts. It recognizes NeoX-style output projections and OPT decoder layouts as well. Unsupported projection layouts raise an architecture error. For models with post-MLP normalization, the experiment adds the raw column direction to the residual after the block. A change to the neuron's natural activation passes through that model's post-MLP normalization. Extend `inspect_model` in [architecture.py](src/hf_neuron_explorer/architecture.py) to support other layouts.
- **Design.** Identity, Snake-in-Python and orange prompts each get doses −0.7, +0.5 and +0.8. Free writing gets +3. Every Gaussian control gets the same design and push magnitude as a neuron. Each prompt also gets a greedy, zero-dose baseline. The default RNG reproduces Lyra's directions. Use `--control-rng gne` for gne's reference seeds.
- **Rollouts.** Each row keeps decoded text, generated IDs through EOS or the token cap, termination reason, chosen-token log probabilities and top-k alternatives at every step. The SQLite database stores compressed traces separately from searchable text. `--max-tokens` and `--top-k` default to 256 and 5.
- **Ranking.** At absolute doses up through 1.6, count each Unicode alphabetic word of three or more letters once per rollout. Exclude words in any baseline. For words seen in at least two rollouts of a unit, compute `z = (count − mean) / sqrt(mean + 0.5)`, where the mean includes all neurons and controls. Mass is the sum of the five largest positive scores. Null percentile is the fraction of random controls with strictly smaller mass. Changing the candidate set, length cap or control count can change the ranking.
- **Lenses.** The logit lens applies the final norm and output head to the raw write vector and reports both vocabulary extremes. The steer lens measures mean next-token Δlog-probability and mean KL(steered ∥ baseline) on two chat and two plain contexts at ±0.8. It calibrates separately on those four contexts. Hover and detail share the same live lens cache.

## Verification

### Analysis commands

Install the embedding dependency with `uv sync --locked --extra analysis`. Every command below runs locally. The corpus command downloads a deterministic, revision-pinned set of public FineFineWeb shards on its first run.

```bash
uv run hfne-depth --model runs/checkpoints/Qwen3.5-4B \
  --layers 0-31 --neurons 8 --controls 8 --batch-size 164 --out-dir runs/depth
uv run hfne-report depth runs/depth/L*.db --out runs/depth-report.json
uv run hfne-report shift runs/verification/lyra.db --out runs/word-shift.json
uv run hfne-report peek runs/verification/lyra.db --kind neuron --neuron 2742
uv run hfne-report peek runs/verification/lyra.db --curves
uv run hfne-report peek runs/verification/lyra.db --words --top 5
uv run hfne-report merge runs/shard-1.db runs/shard-2.db --out runs/joined.db
uv run --extra analysis hfne-embed runs/verification/lyra.db
uv run hfne-corpus runs/verification/lyra.db runs/atlas/qwen35-4b/finefineweb
```

The depth report reranks equally sized pools and reports the share above the controls' 95th percentile, along with per-dose distinct four-grams, length caps and log probabilities. Word shift includes common baseline words and uses leave-one-out means for controls. Shard merging checks the experiment settings and every overlapping rollout before publishing the merged database. The corpus builder resumes at completed domain boundaries. The UI discovers finished layer databases in `--depth-dir` and offers to load the new layers.

For the four-layer example in Lyra's README, pack its shuffled FineWeb-Edu and UltraChat input windows, then select its seeded 384 neurons and 64 controls per layer. The corpus medians for all requested layers are measured in one forward pass per context. The sampler writes the chosen dataset revisions and a SHA-256 digest next to the packed inputs. Supply `--web-revision` and `--chat-revision` to replay those snapshots.

```bash
uv run --no-sync --with datasets==5.1.0 python scripts/depth_inputs.py \
  --model runs/checkpoints/Qwen3.5-4B --out runs/calibration.jsonl
uv run hfne-depth --model runs/checkpoints/Qwen3.5-4B --layers 4,9,13,17 \
  --selection lyra --neurons 384 --controls 64 --corpus runs/calibration.jsonl \
  --batch-size 256 --out-dir runs/reference-depth
uv run hfne serve runs/verification/lyra.db --depth-dir runs/verification/depth \
  --survey reference-depth=runs/reference-depth
```

A named survey keeps its own layer table, rollouts and random controls at `/studies/reference-depth/`. This four-layer Spark study contains 17,936 verified rollouts. Select L4 N3564 and compare the orange prompt at −0.7 and +0.5 to see the shift from color to aircraft. The separate 32-layer sample uses eight independently selected neurons per layer and the sweep-prompt calibration. [Explore the four-layer results](http://127.0.0.1:8791/studies/reference-depth/?layer=4&neuron=3564) · [Explore the 32-layer results](http://127.0.0.1:8791/studies/matched-depth/)

Use `uv run python scripts/check_study.py --embeddings runs/depth/L*.db` to check every saved condition, output trace and UMAP row ID. `--corpus PATH` checks the completed corpus against its pinned samples. `scripts/compare_caps.py SHORT.db LONG.db` measures Spearman correlation, top-neuron overlap and exact short-run token prefixes for two otherwise matched sweeps.

`hfne-report peek` reads a sweep without loading the model. For each prompt, it prints the baseline, the first changed token position (zero-based), the stopping reason, distinct four-gram fraction and mean chosen-token log probability. Its dose curves group these measurements by neuron or random control. Its word view ranks the strongest individual enriched word for each unit using the complete experiment.

For a throughput comparison on your own checkpoint, run `uv run python scripts/bench.py runs/verification/lyra.db --requests 256 --batch-size 64 --tokens 256`. The six conditions time plain generation, per-request residual pushes, prefill captures, top-five log probabilities, and the combined fixed-length and natural-stopping paths. Each line reports measured tokens, elapsed time, requests/s and captured bytes. Timing excludes checkpoint loading and warm-up.

Build local measurement artifacts directly from a saved sweep's checkpoint and prompt IDs.

```bash
uv run hfne-measure capture-prefill runs/verification/lyra.db --layers 22,27 --out runs/lyra-captures
uv run hfne-measure stats runs/verification/gne.db --corpus texts.txt --out runs/L15-stats.npz
uv run hfne-measure steer-index runs/verification/gne.db --layer 15 --out runs/L15-lens.npz
uv run hfne-atlas runs/verification/gne.db runs/L15-lens.npz --out runs/qwen25-atlas
uv run hfne-measure act-scale runs/verification/gne.db --corpus texts.txt \
  --tokens 10000 --out runs/qwen25-atlas/act_scale.npz
uv run hfne serve runs/verification/gne.db --atlas runs/qwen25-atlas
```

Steer-index measures both poles for every neuron unless `--neurons` selects IDs. Captures include the original SQLite row IDs, the capture layers and the steered prefill's last-token MLP inputs. Stats records gated sign-regime extrema, outgoing residual-norm quantiles and raw down-projection columns. Each context's first token is excluded from those calibration statistics.

`act-scale` measures the largest positive and most negative activations for every neuron in one pass through a calibration corpus. It excludes the first position of each context, supports ungated MLPs as well, and records the measured token count, number of contexts and an input-token hash in the atlas.

`hfne-transport fit-input` fits an S map from a JSON list of calibration texts using RelP, or ordinary derivatives with `--mode grad`. Fitting uses FP32, eager attention and PyTorch forward-mode autodiff. The normal sweep, chat, corpus and steer-lens paths use BF16 Transformers with Kernels. `hfne-transport merge-input` combines disjoint fit shards by prompt count. Given an S map or compatible R/J++ release, `hfne-transport index` builds signed token indexes that `hfne-atlas` can assemble alongside the measured steer/logit index.

```bash
uv run hfne-transport fit-input fit-prompts.json --db runs/verification/gne.db \
  --layers 0-23 --out runs/qwen25-S.pt
uv run hfne-transport index --db runs/verification/gne.db --kind s --maps runs/qwen25-S.pt \
  --layer 15 --out runs/L15-S.npz
```

### Investigations

**Download measured readouts (JSON)** in the Lenses pane exports the neuron's available signed token indexes, corpus moments and contexts, cone summary and head links. The same structured fields are available to a local investigation via `readout_bundle`.

Open **Investigate** to ask Claude to look up a neuron, run a paired experiment or move the map. The server launches the installed `claude -p` CLI for each submitted turn. Set `EXPLORER_CLAUDE_MODEL` to choose the model. The CLI must have a working Spark login. Each browser has its own saved conversations, stop/rewind controls, attachment picker and JSON export. The tailnet panel exposes the explorer's scientific MCP tools. Host file and shell access is described in the [feature verification report](PARITY.md).

Investigations can search the public Neuronary dictionary, read a recipe or look up an interpretation by checkpoint and neuron. A requested recipe, interpretation, readout, comment, vote or reproduction is shown as a draft with its exact fields. **Submit to Neuronary** sends that draft from your browser using the account token you enter in the form. [Neuronary](https://neuronary.org/)

### Spark results

[VERIFICATION.md](VERIFICATION.md) contains the side-by-side Spark measurements, model revisions, independent reference programs, discrepancies and reproduction commands. To run the real Qwen batch-isolation regression in addition to the offline tests:

```bash
HFNE_SPARK_MODEL=Qwen/Qwen3.5-4B uv run pytest -q
```

Run `node --test tests/map-camera.test.mjs` with Node.js 24 to check orbit, roll, the sideways preset, cursor-anchored zoom and pinch gestures.

The Qwen3.5 comparison uses neuron selections, prompts, and steering doses from [Lyra C.’s original Neuron Explorer](https://github.com/lyramakesmusic/neuron-explorer). The independent GGUF comparison uses [gguf-neuron-explorer](https://github.com/balaena01/gguf-neuron-explorer).

## Reproducing the comparisons

<details>
<summary>Reference environments, commands and local artifacts</summary>

The local Spark artifacts are under `runs/verification`. `lyra.db` and `gne.db` contain the full HF rollouts. `reference/` holds the independent JSONL rollouts, units and manifests. The two `*-lenses.jsonl` files record every signed top-token comparison. To inspect the measurements directly:

```bash
uv run python scripts/compare.py runs/verification/lyra.db \
  runs/verification/reference/lyra-fork.jsonl runs/verification/reference/lyra-fork.units.jsonl --attach "Lyra / vLLM"
uv run python scripts/compare.py runs/verification/gne.db \
  runs/verification/reference/cross256.jsonl runs/verification/reference/cross256.units.jsonl --attach "gne / llama.cpp"
```

For a fresh reproduction, use the pinned checkpoints above, the four-neuron HF command in the README, and the following small-model sweep. In the gne checkout set `GNE_MODEL` to the F16 GGUF and `GNE_ROOT` to its output directory.

```bash
uv run hfne sweep --model Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775 --layer 15 \
  --neurons 0-15 --controls 8 --control-rng gne --median 20.74049 --out runs/gne.db

gne stats resid --tokens 2048
gne sweep --layer 15 --neurons 0-15 --random-controls 8 --max-tokens 256 --run cross256 --yes
gne rank --run cross256 --word-unit regex
gne lens steer --layer 15 --neurons 0-15 --random-controls 8 --yes
```

For the direct vLLM run, export the HF write matrix and calibration with `uv run python scripts/lyra_inputs.py runs/qwen35-selection.db runs/L22-rel.npz`. In Lyra's fork environment, run `steer_sweep.py` with `--stats` pointing to that NPZ, `--design main_rel --dose-unit rel --neurons 2742,3103,4957,5344 --random-controls 8 --run lyra-fork --capture-layers '' --gpu-mem .35 --max-num-seqs 64 --max-configs 64`. Run Lyra's `rank.py` on its JSONL. The Spark used the original fork sources, matching upstream CUDA extensions, a writable `VLLM_CACHE_ROOT`, and `VLLM_USE_FLASHINFER_SAMPLER=0`.

To repeat the lens comparison, run `uv run python scripts/lens_overlap.py lyra runs/qwen35-selection.db PATH/TO/steer_index.npz` or `uv run python scripts/lens_overlap.py gne runs/gne.db PATH/TO/steer_L15.npz`. The latter reads gne's exact contexts and calibration from the NPZ.

To repeat the four-dose identity study, add `--design examples/identity-doses.json` to the four-neuron HF command and choose a new database. In the reference fork's Python environment run `scripts/lyra_design.py --checkout PATH/TO/neuron-explorer --conditions examples/identity-doses.json --preset-name identity` followed by the original model, stats, neuron, control and output arguments shown above. The wrapper supplies the same prompt/dose pairs to Lyra's generation code. Rank the resulting JSONL with the original ranker and attach its texts with `scripts/compare.py`.

</details>
