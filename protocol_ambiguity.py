"""Range of the verbalized-vs-token gap left open by an unstated protocol.

The audit records that half of the compared studies do not state the context
their token score is read under, and two do not identify the scored string.  A
reimplementation must then pick one of several defensible token protocols.
This script measures what that pick costs: for each model-dataset setting it
takes the gap under every protocol combination we instantiate and reports the
width of their range, and whether the range contains both signs, i.e. whether
the sign of the conclusion is determined.

The grid is three answer slots x two scored strings x two readouts.  It is the
set of protocols measured in this paper, not the full design space, so every
number here is a lower bound on the ambiguity a reader faces.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SLOTS = ["bare", "answer_slot", "prompt"]
FAMILIES = {"gen_": "own answer, span", "gold_": "reference, span",
            "gen_first_": "own answer, first token",
            "gold_first_": "reference, first token"}
ECE_GRID = [f"g_{fam}{slot}" for fam in FAMILIES for slot in SLOTS]
AUROC_GRID = [f"g_{fam}{slot}_auroc" for fam in ("gen_", "gold_")
              for slot in SLOTS]

SUBSETS = {
    "answer slot only": [f"g_gen_{s}" for s in SLOTS],
    "slot x readout": ([f"g_gen_{s}" for s in SLOTS]
                       + [f"g_gen_first_{s}" for s in SLOTS]),
    "slot x scored string": ([f"g_gen_{s}" for s in SLOTS]
                             + [f"g_gold_{s}" for s in SLOTS]),
    "full grid": ECE_GRID,
}
# Aligned AUROC subsets (own answer only).  Older cell files have no
# first-token AUROC columns, so these are written only when present.
AUROC_SUBSETS = {
    "answer slot only": [f"g_gen_{s}_auroc" for s in SLOTS],
    "slot x readout": ([f"g_gen_{s}_auroc" for s in SLOTS]
                       + [f"g_gen_first_{s}_auroc" for s in SLOTS]),
    "full grid": [f"g_{fam}{s}_auroc" for fam in FAMILIES for s in SLOTS],
}


def _band(cells: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    v = cells[cols].to_numpy(dtype=float)
    width = v.max(axis=1) - v.min(axis=1)
    undetermined = (v.min(axis=1) < 0) & (v.max(axis=1) > 0)
    return width, undetermined


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=Path,
                    default=Path("results_csv/gold_string_cells.csv"))
    ap.add_argument("--out", type=Path,
                    default=Path("results_csv/protocol_ambiguity.csv"))
    ap.add_argument("--n_settings", type=int, default=12)
    args = ap.parse_args()

    cells = pd.read_csv(args.cells)
    if len(cells) != args.n_settings:
        raise RuntimeError(
            f"expected {args.n_settings} settings, found {len(cells)}")

    rows = pd.DataFrame({"model_pair": cells.model_pair,
                         "dataset": cells.dataset})
    for name, cols in SUBSETS.items():
        w, u = _band(cells, cols)
        key = name.replace(" ", "_")
        rows[f"{key}_width"] = w
        rows[f"{key}_undetermined"] = u
    wa, ua = _band(cells, AUROC_GRID)
    rows["auroc_width"] = wa
    rows["auroc_undetermined"] = ua
    auroc_subsets = {name: cols for name, cols in AUROC_SUBSETS.items()
                     if all(c in cells.columns for c in cols)}
    for name, cols in auroc_subsets.items():
        w, u = _band(cells, cols)
        key = name.replace(" ", "_")
        rows[f"auroc_{key}_width"] = w
        rows[f"auroc_{key}_undetermined"] = u
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.out, index=False)

    for name, cols in SUBSETS.items():
        w, u = _band(cells, cols)
        print(f"ECE  {name:22s} ({len(cols):2d} protocols): mean width "
              f"{w.mean():.3f}, median {np.median(w):.3f}, "
              f"sign undetermined {int(u.sum())}/{len(cells)}")
    print(f"AUROC {'span protocols':21s} ({len(AUROC_GRID):2d} protocols): "
          f"mean width {wa.mean():.3f}, median {np.median(wa):.3f}, "
          f"sign undetermined {int(ua.sum())}/{len(cells)}")
    for name, cols in auroc_subsets.items():
        w, u = _band(cells, cols)
        print(f"AUROC {name:21s} ({len(cols):2d} protocols): mean width "
              f"{w.mean():.3f}, median {np.median(w):.3f}, "
              f"sign undetermined {int(u.sum())}/{len(cells)}")
    print(f"[done] {args.out}")


if __name__ == "__main__":
    main()
