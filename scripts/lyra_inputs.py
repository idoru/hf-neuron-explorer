"""Export direction columns and the common dose scale for Lyra's relative-dose runner."""

import argparse

import numpy as np

from hf_neuron_explorer.engine import Engine
from hf_neuron_explorer.store import Store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db")
    parser.add_argument(
        "out", help="Destination .npz for --design main_rel --dose-unit rel"
    )
    args = parser.parse_args()
    store = Store(args.db)
    config = store.config
    store.close()
    model = Engine.load(config["model"], config["revision"])
    layer = model.arch.layer(config["layer"])
    # In relative-dose mode the upstream program reads only len(abs_max) and
    # the middle quantile. NaNs distinguish unmeasured statistics from zeros.
    np.savez(
        args.out,
        layer=config["layer"],
        w_down=layer.writes.T.half().cpu().numpy(),
        abs_max=np.full(layer.width, np.nan),
        resid_norm_q10_50_90=np.array([np.nan, config["median"], np.nan]),
    )


if __name__ == "__main__":
    main()
