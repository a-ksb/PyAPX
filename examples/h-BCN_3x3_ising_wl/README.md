# h-BCN (3x3) toy example with the Weisfeiler-Lehman (WL) encoding

A toy Ising-type evaluator on the 18-site honeycomb lattice; no DFT code is needed.

    python gen_candidates.py
    PYTHONPATH=../.. python -m pyapx.cli

## Choosing the WL depth (`WL_H`)

The encoder prints the number of distinct labels at each WL level before any energy is evaluated, e.g.

    (apx) WL encoding completed. Feature dimension: 33 (levels: [3, 30])

`levels` lists the number of labels at depth 0, 1, ...; the feature dimension is their sum.
As a rule of thumb, choose the graph (`NEIGHBOR_SITES`) and `WL_H` so that the deepest level has
a few tens of labels. With fewer, the labels may not distinguish the local environments finely
enough; with hundreds or more, the search slows down and the dense feature matrix
(candidates x dimension) may not fit in memory. `WL_H = 1` (the default) is usually appropriate.
