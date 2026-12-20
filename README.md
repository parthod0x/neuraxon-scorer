# neuraxon-scorer

A deterministic, fixed-point, **trinary Neuraxon-class scorer** in the shape of Qubic's
consensus useful-proof-of-work scorer — plus a harness that demonstrates the one property such a
scorer must have, and that a floating-point neural engine lacks: **bit-exact re-scoring**.

> Research prototype. MIT. Not affiliated with Qubic; a standalone study of what it would take to
> make a Neuraxon network scorable as a consensus useful-PoW.

## Why

Qubic's "useful proof-of-work" is, concretely, *miners evolving small neural networks that are scored
against a threshold* — a live realization of the long-discussed idea that mining should do useful work
(here, training AI) rather than burn energy on throwaway hashes. Its live scorer (`Bpp9000`, in
`qubic/core` `src/mining/`) is an evolved **trinary cellular
automaton** and is **integer-only on purpose**: the 676 computors each *re-score* a submitted
`(identity, nonce)` and must agree on the exact `Rating`, which folds into the consensus digest. One
bit of disagreement forks the chain.

Qubic reserves a second algorithm — **Neuraxon**, the richer brain-inspired architecture — but its
scorer (`computeNeuraxonScore`) is an **unimplemented placeholder**. The Neuraxon engine
([cuNxon](https://github.com/parthod0x/cunxon)) is floating-point and *not* bit-reproducible (its
equivalence testing exists precisely because of FP-atomic nondeterminism). So the hard blocker to a
Neuraxon useful-PoW is: **make a Neuraxon-class network score bit-deterministically across
heterogeneous validators.**

This prototype shows that a **fixed-point** Neuraxon net — richer than a 27-entry trit-LUT (continuous
membrane integration, a supralinear dendrite, adaptation, a trinary CTSN-style readout) — re-scores
identically across repeated runs *and* across compiler/optimisation settings, while the **identical
model in float32** (cuNxon's regime) diverges between equally-valid reduction orders.

## What it maps to

| Qubic `score_engine` | here |
|---|---|
| `deriveRootANN(pubkey, pool)` | `deriveRoot(genome, seed)` |
| `computeScoreFromParent(...)` (ant-colony mutate + walk) | `mutate(...)` + `IntScorer::score` |
| `Rating{error, shift}` | `Rating{error, shift}` |
| integer trinary LUT neuron | fixed-point membrane + trinary readout neuron |
| the trit→trit task (`task_file.h`) | `makeTask()` |

## Result

- **Integer scorer:** identical `Rating` across **2000 re-scores** *and* across
  `-O0 / -O3 / -ffast-math / -march=native` — **bit-exact. Any two validators agree.**
- **Float32 twin (same model, cuNxon's FP regime):** **`max|ΔU| = 3.05e-5`** between two
  equally-valid reduction orders — *nonzero*, i.e. consensus-unsafe in principle.
- The 64-neuron toy's outputs happen to be robust to that `3e-5` here, but the divergence is real:
  at full scale — hundreds of synapses per neuron summed by **non-associative atomics**, over
  hundreds of steps — the **same Neuraxon model in cuNxon is empirically *not* bit-reproducible**
  (that's why its testing uses a noise-floor equivalence gate, not a hash). The contrast that matters
  is **0 vs nonzero**: integer clears the consensus bar, float does not.

## Build & run

```
g++ -O3 -std=c++17 demo.cpp -o demo && ./demo
```

## Status / next

A design note and this prototype are intended as a concrete contribution to the Neuraxon-3 /
useful-PoW transition. Next: a compact mutable genome + ant-colony search over the real trit-task
format, and a determinism gate reused from the cuNxon work.
