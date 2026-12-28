# MagicBrain Formal Verification (Lean 4 + Mathlib)

Lean formalization of asynchronous binary Hopfield sweeps and the score change from a single sparse swap.

## Toolchain

- **Lean**: `leanprover/lean4:v4.28.0`
- **Mathlib**: `v4.28.0`

## Building

```bash
cd formal
lake build
```

Run `lake env lean Audit.lean` to print the statements and axioms of the fixed-point and swap theorems. The expected dependencies are `propext`, `Classical.choice` and `Quot.sound`.

## Proof Structure

| File | Content | Key Theorems |
|------|---------|-------------|
| `MagicBrainFormal/Hopfield.lean` | Definitions: `sigma`, `spin`, `field`, `updateCoord`, `globalEnergy`, `localEnergy` | `spin_mem_pm_one`, `spin_updateCoord_eq_sign`, `localEnergyAt_nonincreasing_async_sign` |
| `MagicBrainFormal/SumLemmas.lean` | Finite sum manipulation lemmas | `dot_eq_singleton_of_support`, `dot_sub_eq_singleton` |
| `MagicBrainFormal/DeltaE.lean` | Bilinear form symmetry and energy delta formula | `B_symm`, `deltaE_coord` |
| `MagicBrainFormal/Glue.lean` | Bridge from delta formula to monotonicity | `sign_step_deltaE_nonpos`, `globalEnergy_nonincreasing_updateCoord` |
| `MagicBrainFormal/Convergence.lean` | An energy plateau by pigeonhole | `energyAt_antitone`, `state_repeats`, `convergence_bound` |
| `MagicBrainFormal/FixedPoint.lean` | Stationarity of repeated sweeps on the free coordinates | `free_fixed_point`, `fixed_point_of_cover` |
| `MagicBrainFormal/Swap.lean` | Score change on a pair of coordinates | `swap_gain` |
| `MagicBrainFormal.lean` | Root import (entry point) | Imports all modules |

## Main Results

### Theorem 1: Energy Monotonicity (`globalEnergy_nonincreasing_updateCoord`)

For a symmetric weight matrix `W` with zero diagonal, a single asynchronous coordinate update never increases the global Hopfield energy:

```
E(updateCoord(W, s, i)) <= E(s)
```

**Proof outline**:
1. Express `E(s') - E(s)` as `-(x'_i - x_i) * (Wx)_i` via quadratic expansion (`deltaE_coord`)
2. Show sign-aligned update makes this quantity non-positive (`sign_step_deltaE_nonpos`)

### Theorem 2: Energy plateau (`convergence_bound`)

For an arbitrary schedule there is an interval of constant energy. Even a single unchanged update suffices. No fairness is assumed.

```
exists p q, p < q /\ q <= 2^n
/\ energy is constant on [p, q]
```

**Proof outline**:
1. Energy is non-increasing at every step (`energyAt_antitone`, from Theorem 1)
2. State space has cardinality `2^n` (`state_space_card`)
3. By pigeonhole, some state repeats within `2^n + 1` steps (`state_repeats`)
4. Monotone energy + repeated state implies energy is constant between repetitions (`energy_constant_between`)

### Fixed points under repeated sweeps

For symmetric hollow weights over the reals and a binary initial state, `free_fixed_point` proves that repeating the same ordered list of coordinates reaches a state fixed at every listed coordinate after fewer than `2^n` sweeps. Duplicates are allowed. The list can omit clamped coordinates. If the order includes every coordinate, `fixed_point_of_cover` gives a full fixed point.

At zero field, the choice is always +1. Any step that preserves energy can only turn a false bit into a true bit. Two equal states at pass boundaries force every intermediate state to agree by pointwise antisymmetry. Pigeonhole gives such a repetition. In `magicbrain.hopfield.recall`, the binary assumption applies after the first pass has filled all zeros. Convergence alone gives no reconstruction guarantee.

### Sparse score change

For centered real state `x`, field `h = W x` and distinct indices `i,j`, lowering `x[i]` by one and raising `x[j]` by one changes the score `-E` by `h[j] - h[i] - W[i,j]`. The theorem `swap_gain` follows by composing two single-coordinate deltas. It justifies the local gain formula used in `PatternMemory.recall`. The Python implementation also checks the recomputed score before accepting an update. These theorems do not model floating-point rounding, prove convergence of every sparse trajectory or verify the Python implementation.

## Mathematical Setting

- **States**: Binary vectors `s : Fin n -> Bool`, mapped to `{-1, +1}` via `spin`
- **Energy**: `E(s) = -(1/2) * spin(s)^T * W * spin(s)` (standard Hopfield energy)
- **Update rule**: `s'_i = sign(sum_j W_ij * spin(s_j))` (asynchronous, one coordinate at a time)
- **Assumptions**: `W = W^T` (symmetric), `W_ii = 0` (zero diagonal)
