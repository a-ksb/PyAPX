# h-BCN (3x3) toy example with the pair-correlation (PC) encoding

A toy Ising-type evaluator on the 18-site honeycomb lattice; no DFT code is needed.
The encoding uses the point and pair correlation functions of the cluster expansion
(trigonometric site basis).

    python gen_candidates.py
    PYTHONPATH=../.. python -m pyapx.cli

The PC encoding requires the `NEIGHBOR_SITES` card.

    ENCODE_TYPE = PC
    # number of pair shells (default 1)
    PC_SHELLS = 1

- `PC_SHELLS = 1` uses nearest-neighbor pairs only and is equivalent to counting each type of bond.
- For `PC_SHELLS = d > 1`, shell d consists by default of the site pairs at graph distance d on the
  bond graph. This coincides with the geometric neighbor shells only for some lattices and short
  ranges. To give geometric shells explicitly, add the cards `PC_SHELL_2_SITES`, `PC_SHELL_3_SITES`,
  ... in the same format as `NEIGHBOR_SITES` (one line per site listing the sites of that shell;
  write `0` for a site with no site in that shell).
- Features that are constant over the candidate pool (e.g. point correlations at fixed
  composition) are removed.
