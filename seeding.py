"""Order-independent bootstrap seeds.

Most summaries originally seeded each cell's bootstrap with its position in
the iteration order (``seed + len(rows)``), so adding a model shifted the
seeds, and therefore the intervals, of cells that were already present.
``cell_seed`` derives the seed from the cell's identity instead, so a cell's
interval does not depend on which other cells are summarized with it.
"""

from __future__ import annotations

import zlib


def cell_seed(seed: int, *keys: str) -> int:
    """Seed determined by ``seed`` and the cell's identifying keys."""
    return seed + zlib.crc32("/".join(keys).encode("utf-8"))
