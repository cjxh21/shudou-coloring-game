"""The 48-color outline-free upload path, also used by the rollout preview."""
from pathlib import Path

import numpy as np

from . import fidelity_partition, fidelity_trace, flat_game, flat_partition, relative_partition


BUDGET = 48


def build_level(redraw: Path) -> dict:
    rgb = flat_game.read_redraw(redraw)
    labels, _ = fidelity_partition.partition(rgb)
    labels, colors = relative_partition.local(rgb, labels)
    labels, colors = relative_partition.palette(labels, colors, BUDGET)
    if any(np.array_equal(colors[a], colors[b]) for a, b, _ in flat_partition.coedges(labels)):
        raise ValueError("Unmerged shared edge between equal colors")
    level = fidelity_trace.trace(labels, colors, game_budget=BUDGET)
    meta = level["meta"]
    if meta["crossings"] or meta["excludedRegionIds"] or len(level["regions"]) != labels.max():
        raise ValueError("Incomplete or intersecting subdivision")
    flat_game._assist_specks(level)
    return level
