"""Compare signed endpoints and strengths in two complete neuron connection indexes."""

import argparse
import json

import numpy as np


def compare_index(local, reference):
    summary = {}
    with np.load(local) as left, np.load(reference) as right:
        for side in ("up", "down"):
            a, b = (
                [file[f"{side}_{key}"] for key in ("z", "layer", "n", "sign")]
                for file in (left, right)
            )
            if a[0].shape != b[0].shape:
                raise ValueError("Index dimensions differ")
            k = a[0].shape[-1]
            width = a[0].shape[1]
            az, al, an, asign = (v.reshape(-1, k) for v in a)
            bz, bl, bn, bsign = (v.reshape(-1, k) for v in b)
            endpoints = signed = total = top1 = rows = full_sets = 0
            error_sum = error_max = 0.0
            for start in range(0, len(az), 512):
                part = slice(start, start + 512)
                valid_a, valid_b = az[part] > -1000, bz[part] > -1000
                if not np.array_equal(valid_a.sum(1), valid_b.sum(1)):
                    raise ValueError(
                        "The indexes have different numbers of edges per neuron"
                    )
                ids = al[part].astype(np.int64) * width + an[part]
                ref_ids = bl[part].astype(np.int64) * width + bn[part]
                matches = (
                    (ids[:, :, None] == ref_ids[:, None, :])
                    & valid_a[:, :, None]
                    & valid_b[:, None, :]
                )
                found = matches.any(-1)
                signs = asign[part][:, :, None] == bsign[part][:, None, :]
                signed_matches = (matches & signs).any(-1)
                active = valid_a.any(1)
                top1 += int((matches[:, 0, 0] & signs[:, 0, 0]).sum())
                rows += int(active.sum())
                total += int(valid_a.sum())
                endpoints += int(found.sum())
                signed += int(signed_matches.sum())
                full_sets += int(
                    (active & (signed_matches.sum(1) == valid_a.sum(1))).sum()
                )
                if found.any():
                    paired = np.take_along_axis(bz[part], matches.argmax(-1), axis=1)
                    error = np.abs(
                        paired[found].astype(np.float32)
                        - az[part][found].astype(np.float32)
                    )
                    error_sum += error.sum(dtype=np.float64)
                    error_max = max(error_max, float(error.max()))
            summary[side] = {
                "rows_with_edges": rows,
                "edges": total,
                "common_endpoints": endpoints,
                "common_signed_endpoints": signed,
                "identical_signed_top1": top1,
                "identical_signed_sets": full_sets,
                "mean_abs_z_on_shared": error_sum / endpoints if endpoints else None,
                "max_abs_z_on_shared": error_max if endpoints else None,
            }
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("local")
    p.add_argument("reference")
    args = p.parse_args()
    print(json.dumps(compare_index(args.local, args.reference), indent=2))
