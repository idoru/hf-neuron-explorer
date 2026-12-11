"""Build local write layouts and signed cross-layer indexes from an HF architecture."""

import numpy as np
import torch

from .explore import grid_cells
from .measure import save_npz


@torch.inference_mode()
def umap_layout(arch, kind="writes"):
    if kind not in ("writes", "reads"):
        raise ValueError("Choose a writes or reads layout")
    try:
        from umap import UMAP
    except ImportError as exc:
        raise ValueError("Install the analysis extra to build a UMAP layout") from exc
    layout = []
    for layer_id, layer in enumerate(arch.layers):
        rows = layer.writes.T if kind == "writes" else layer.read_features()
        x = torch.nn.functional.normalize(rows.float(), dim=1)
        x -= x.mean(dim=0)
        # Project onto the leading principal axes via the smaller of the two Gram matrices.
        if x.shape[0] < x.shape[1]:
            values, vectors = torch.linalg.eigh(x @ x.T)
            reduced = vectors[:, -50:] * values[-50:].clamp_min(0).sqrt()
        else:
            _, axes = torch.linalg.eigh(x.T @ x)
            reduced = x @ axes[:, -50:]
        features = reduced.flip((1,)).contiguous().cpu().numpy()
        if layer.width < 4:
            xy = features[:, :2]
        else:
            mapper = UMAP(
                n_neighbors=min(30, layer.width - 1),
                min_dist=0.05,
                metric="cosine",
                random_state=0,
                init="random" if layer.width == 4 else "spectral",
            )
            xy = mapper.fit_transform(features)
        layout.append(grid_cells(xy))
        print(f"Computed {kind} layout for layer {layer_id}", flush=True)
    return np.concatenate(layout)


class LinkTable:
    """Retain the strongest standardized edges across all opposing layers."""

    def __init__(self, widths, limit):
        shape = (len(widths), max(widths), limit)
        self.z = np.full(shape, -np.inf, dtype=np.float32)
        self.layer = np.zeros(shape, dtype=np.int32)
        self.neuron = np.zeros(shape, dtype=np.int32)
        self.sign = np.zeros(shape, dtype=np.int8)

    def add(self, layer, start, peer, scores):
        # Every row includes every opposing neuron in this layer pair.
        magnitude = scores.abs()
        k = self.z.shape[-1]
        values, indices = magnitude.topk(min(k, magnitude.shape[1]), dim=1)
        std, mean = torch.std_mean(
            magnitude, dim=1, correction=int(magnitude.shape[1] > 1), keepdim=True
        )
        z = ((values - mean) / (std + 1e-8)).cpu().numpy()
        sign = scores.gather(1, indices).sign().to(torch.int8).cpu().numpy()
        neurons = indices.to(torch.int32).cpu().numpy()
        rows = (layer, slice(start, start + len(z)))
        combined = np.concatenate((self.z[rows], z), axis=1)
        order = np.argsort(-combined, axis=1, kind="stable")[:, :k]
        self.z[rows] = np.take_along_axis(combined, order, axis=1)
        for field, new in (
            (self.layer, np.full_like(neurons, peer)),
            (self.neuron, neurons),
            (self.sign, sign),
        ):
            both = np.concatenate((field[rows], new), axis=1)
            field[rows] = np.take_along_axis(both, order, axis=1)

    def arrays(self, side):
        return {
            side + "_z": np.maximum(self.z, -60000).astype(np.float16),
            side + "_layer": self.layer,
            side + "_n": self.neuron,
            side + "_sign": self.sign,
        }


@torch.inference_mode()
def connection_index(arch, limit=24, max_elements=32 * 1024**2):
    widths = [layer.width for layer in arch.layers]
    incoming, outgoing = (LinkTable(widths, limit) for _ in range(2))
    for j, reader in enumerate(arch.layers):
        for i, writer in enumerate(arch.layers[:j]):
            if writer.width * reader.width <= max_elements:
                pair = reader.read_alignment(writer.writes)
                incoming.add(j, 0, i, pair)
                outgoing.add(i, 0, j, pair.T)
                del pair
                continue
            # Tile by the queried neurons; each normalization still sees its complete comparison layer.
            rows = max(1, max_elements // writer.width)
            for start in range(0, reader.width, rows):
                part = slice(start, start + rows)
                incoming.add(j, start, i, reader.read_alignment(writer.writes, part))
            cols = max(1, max_elements // reader.width)
            for start in range(0, writer.width, cols):
                part = writer.writes[:, start : start + cols]
                outgoing.add(i, start, j, reader.read_alignment(part).T)
        print(f"Computed connection pairs through layer {j}", flush=True)
    return incoming.arrays("up") | outgoing.arrays("down")


def build_geometry(engine, out, kind):
    if kind in ("both", "connections"):
        save_npz(out / "connections.npz", **connection_index(engine.arch), k=24)
    if kind in ("both", "writes", "reads"):
        layout_kind = "writes" if kind == "both" else kind
        save_npz(
            out / f"layout_{layout_kind}.npz",
            cell=umap_layout(engine.arch, layout_kind),
            pca=50,
            neighbors=30,
            min_dist=0.05,
            seed=0,
        )
