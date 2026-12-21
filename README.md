# neuraxon-scorer — a deterministic, learning, fixed-point Neuraxon useful-PoW scorer

A fixed-point (integer Q16.16) Neuraxon-class network in the shape of Qubic's consensus
useful-proof-of-work scorer, plus the ant-colony search that *trains* it over the Bpp9000
trit-task — all **bit-identical across compilers, optimization levels, and CPU-vs-GPU**, where
the same model in float drifts.

This is the concrete unlock for core's reserved, hard-wired
`computeNeuraxonScore() -> INVALID_SCORE_VALUE` slot (`score_engine.h:37-41`). That slot is empty
precisely because a float network cannot satisfy the consensus fold
`resourceTestingDigest ^= childRating.digestValue() ^ childAnnHash` (`qubic.cpp:3529`): all 676
computors re-score a submitted `(identity, nonce)` and must agree on the exact `Rating` and the
exact packed-ANN bytes, or the chain forks. One flipped bit in one trit is a fork.

## What it does

1. **Derives** a candidate network + a supervised trit-task from `(pubkey ‖ nonce ‖ anchor)` via a
   K12-family KDF — exactly as core's `deriveRootANN` seeds from the identity and epoch pool.
2. **Scores** a candidate by walking it over the task in the Bpp9000 rolling-window form, producing
   `Rating{error, shift}` (error = mismatches in the frame; shift = how far the frame advanced).
3. **Searches** — the ant-colony useful-PoW: inherit a parent, mutate (K12-seeded), re-walk, keep the
   better child; chain that across generations into an improving lineage.
4. **Folds** every `(Rating, compact childAnnHash)` into a running K12 digest, the way core folds
   `resourceTestingDigest`.

Every step is integer-only and runs in a fixed order, so the whole pipeline — the learning curve, the
packed genome, the lineage digest — is reproducible to the bit on any machine.

## Files
- `fixed.h`        — Q16.16 ops, int64 accumulators, round-half-to-even, a tanh LUT with fixed interpolation.
- `turboshake.h`   — K12-permutation KDF (TurboSHAKE128). Production swaps core's exact K12 tree wrapper.
- `neuraxon_fp.h`  — the network, forward dynamics, neuromodulated plasticity (rules pinned per the cuNxon
                     fidelity audit P1/P4/P5/P8), K12-seeded mutation, rolling-window grading, the ant-colony
                     lineage (`runColony`), the compact genome image (`packCompact`), and the consensus fold.
- `scorer.cpp`     — driver: derive from an identity, score one candidate, then run a 12-generation lineage.
- `float_twin.cpp` — the CONTROL: the same net in float; shows a float scorer is not build-invariant.

## Build & verify
```
bash build_check.sh     # fixed-point: 12 builds (g++/clang × O0/O2/O3/-ffast-math/-march=native)
bash float_check.sh     # float twin:  10 builds
```

## Result (Ryzen 5900HX, g++ 15.2 / clang 21.1)

**The search learns the task, deterministically.** A 12-generation lineage on a derived copy-task:

```
gen00  error=11 shift=0     <- root readout is weak; fails most of the frame
gen01  error=11 shift=0
gen02  error=11 shift=0
gen03  error=11 shift=0
gen04  error=4  shift=8     <- breakthrough: the ant finds the gain, frame advances to the cap
gen05  error=1  shift=8
gen06  error=0  shift=8     <- solved: perfect copy, maximum shift
...    error=0  shift=8
```

- **Fixed-point: 1 distinct output across all 12 builds** — PASS. The *entire* run above (every
  generation's Rating, the 781-byte compact genome hash, and the final lineage digest) is byte-identical
  on g++ and clang at every optimization level, including `-march=native`.
- **Float twin: 2 distinct outputs across 10 builds** — DIVERGES. Non-native builds agree; `-march=native`
  (FMA contraction) flips the result on **both** compilers. Two honest computors on different builds would
  compute different ANN bytes → different `childAnnHash` → a fork. That is why fixed point is necessary.

### A note on the harness (determinism ≠ correctness)
While wiring up the learning task, the gate surfaced a real bug it could not catch on its own: the tanh
LUT's interpolation index was computed wrong, pinning the activation to a constant. It had passed every
determinism check — because both sides were *equally* wrong, the outputs still matched to the bit. A
determinism gate proves agreement, not correctness; the two need separate tests. (Fixed in `fixed.h`.)

## Pinned plasticity rules (to confirm with David / QCT before freezing as consensus params)
From the cuNxon fidelity audit P1..P10:
- P1 signed STDP traces, P4 symmetric trinary → adopt the CUDA (comment-flagged) form.
- P5 w_meta serotonin factor → adopt the Python full form (CUDA drops the 5-HT1A term; likely unintended).
- P8 eligibility → adopt the Python separate trace (CUDA aliases it to the STDP dw-stash; likely a bug).

The scored walk is a *static* forward pass (the ant-colony does the learning across candidates); the
plasticity path is exercised and hashed separately, so its determinism is proven too.

## Status
Research prototype, MIT. The determinism + learning pipeline is complete and reproducible. Next, when the
rules are pinned with David/QCT: swap the KDF for core's exact K12 tree wrapper, freeze the Q-widths / LUTs
/ reduction order as versioned consensus params, and wire the `AlgoType` behind the existing placeholder.
