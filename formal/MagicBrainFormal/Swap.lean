import MagicBrainFormal.DeltaE
import Mathlib.Tactic.Linarith

namespace MagicBrainFormal
noncomputable section

/-- The sparse update drops one active bit and activates a distinct idle bit.
The input can already be centered. The difference in the score -E is exactly
the gain tested in PatternMemory.recall. -/
theorem swap_gain {n : ℕ} (W : Matrix (Fin n) (Fin n) ℝ)
    (hsym : W = Matrix.transpose W) (hdiag : ∀ k, W k k = 0)
    (x : Fin n → ℝ) (i j : Fin n) (hij : i ≠ j) :
    let y := Function.update x i (x i - 1)
    let z := Function.update y j (x j + 1)
    globalEnergyVec W x - globalEnergyVec W z =
      W.mulVec x j - W.mulVec x i - W i j := by
  intro y z
  have hy : ∀ k, k ≠ i → y k = x k := by
    intro k hk
    simp [y, hk]
  have hz : ∀ k, k ≠ j → z k = y k := by
    intro k hk
    simp [z, hk]
  have yi : y i = x i - 1 := by simp [y]
  have zj : z j = x j + 1 := by simp [z]
  have h₁ := deltaE_coord W hsym hdiag x y i hy
  have h₂ := deltaE_coord W hsym hdiag y z j hz
  rw [yi] at h₁
  rw [zj, hy j hij.symm] at h₂
  have changeField := dot_sub_eq_singleton x y (W j) i hy
  rw [dotProduct_comm y (W j), dotProduct_comm x (W j), yi] at changeField
  change W.mulVec y j - W.mulVec x j = (x i - 1 - x i) * W j i at changeField
  have sym : W j i = W i j := congrArg (fun M => M j i) hsym
  rw [sym] at changeField
  linarith

end
end MagicBrainFormal
