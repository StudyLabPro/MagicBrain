/-
Fixed points at sweep boundaries. A sweep may list just the free coordinates.
On the real-valued energy plateau a changed coordinate can only rise, since
zero field selects true. Repeating a state after one or more such sweeps
therefore forces *each* intervening coordinate step to have been stationary.
-/
import MagicBrainFormal.Convergence

namespace MagicBrainFormal
noncomputable section

variable {n : ℕ} (W : Matrix (Fin n) (Fin n) ℝ)

/-- A complete pass through the given order. -/
def sweep (s : Fin n → Bool) : List (Fin n) → (Fin n → Bool)
  | [] => s
  | i :: rest => sweep (updateCoord W s i) rest

/-- Energy cannot increase. A tie can only change false bits to true bits. -/
def Progress (s t : Fin n → Bool) : Prop :=
  globalEnergy W t ≤ globalEnergy W s ∧
    (globalEnergy W t = globalEnergy W s → s ≤ t)

private theorem progress_trans {a b c : Fin n → Bool}
    (ab : Progress W a b) (bc : Progress W b c) : Progress W a c := by
  refine ⟨bc.1.trans ab.1, fun eq => ?_⟩
  have h : globalEnergy W b = globalEnergy W a :=
    le_antisymm ab.1 (eq ▸ bc.1 : globalEnergy W a ≤ globalEnergy W b)
  exact (ab.2 h).trans (bc.2 (eq.trans h.symm))

private theorem progress_antisymm {a b : Fin n → Bool}
    (ab : Progress W a b) (ba : Progress W b a) : a = b := by
  have h := le_antisymm ab.1 ba.1
  exact le_antisymm (ab.2 h) (ba.2 h.symm)

variable (hsym : W = Matrix.transpose W) (hdiag : ∀ i : Fin n, W i i = 0)
include hsym hdiag

theorem update_progress (s : Fin n → Bool) (i : Fin n) :
    Progress W s (updateCoord W s i) := by
  refine ⟨globalEnergy_nonincreasing_updateCoord W hsym hdiag s i, ?_⟩
  intro eq k
  by_cases hki : k = i
  · subst k
    cases hs : s i with
    | false => exact Bool.false_le _
    | true =>
      by_cases h : 0 ≤ field W (spin s) i
      · simp [updateCoord, -field_eq_mulVec, h]
      · have hd := deltaE_coord W hsym hdiag (spin s) (spin (updateCoord W s i))
            i (spin_updateCoord_ne W s i)
        change globalEnergy W (updateCoord W s i) - globalEnergy W s = _ at hd
        rw [eq, sub_self, spin_updateCoord_eq_sign, if_neg h] at hd
        have hi : spin s i = 1 := by simp [spin, sigma, hs]
        change 0 = -((-1 : ℝ) - spin s i) * field W (spin s) i at hd
        rw [hi] at hd
        linarith
  · simp [updateCoord, hki]

theorem sweep_progress (s : Fin n → Bool) (order : List (Fin n)) :
    Progress W s (sweep W s order) := by
  induction order generalizing s with
  | nil => exact ⟨le_rfl, fun _ => le_rfl⟩
  | cons i tail ih =>
    exact progress_trans W (update_progress W hsym hdiag s i) (ih _)

theorem stationary_sweep (s : Fin n → Bool) (order : List (Fin n))
    (eq : sweep W s order = s) :
    ∀ i ∈ order, updateCoord W s i = s := by
  induction order generalizing s with
  | nil => simp
  | cons i tail ih =>
    have back := sweep_progress W hsym hdiag (updateCoord W s i) tail
    rw [sweep] at eq
    rw [eq] at back
    have first := progress_antisymm W back (update_progress W hsym hdiag s i)
    rw [first] at eq
    intro j hj
    rcases List.mem_cons.mp hj with rfl | h
    · exact first
    · exact ih s eq j h

omit hsym hdiag in
def passes (s : Fin n → Bool) (order : List (Fin n)) : ℕ → (Fin n → Bool)
  | 0 => s
  | t + 1 => sweep W (passes s order t) order

theorem passes_progress (s : Fin n → Bool) (order : List (Fin n))
    {i j : ℕ} (h : i ≤ j) :
    Progress W (passes W s order i) (passes W s order j) := by
  induction h with
  | refl => exact ⟨le_rfl, fun _ => le_rfl⟩
  | step _ ih =>
    rw [passes]
    exact progress_trans W ih (sweep_progress W hsym hdiag _ _)

/-- In fewer than 2^n completed passes, every visited coordinate is stationary.
The order may have duplicates and may omit clamped bits. -/
theorem free_fixed_point (s : Fin n → Bool) (order : List (Fin n)) :
    ∃ t < 2 ^ n, ∀ i ∈ order,
      updateCoord W (passes W s order t) i = passes W s order t := by
  have hcard : Fintype.card (Fin n → Bool) < Fintype.card (Fin (2 ^ n + 1)) := by
    simp
  obtain ⟨a, b, hab, heq⟩ := Fintype.exists_ne_map_eq_of_card_lt
    (fun (k : Fin (2 ^ n + 1)) => passes W s order k.val) hcard
  have repeatStep (u v : Fin (2 ^ n + 1)) (hlt : u < v)
      (rep : passes W s order u.val = passes W s order v.val) :
      ∃ t < 2 ^ n, ∀ i ∈ order,
        updateCoord W (passes W s order t) i = passes W s order t := by
    have bound : u.val + 1 ≤ v.val := hlt
    refine ⟨u.val, by omega, stationary_sweep W hsym hdiag _ order ?_⟩
    have back := passes_progress W hsym hdiag s order bound
    rw [← rep, passes] at back
    exact progress_antisymm W back (sweep_progress W hsym hdiag _ order)
  rcases lt_or_gt_of_ne hab with h | h
  · exact repeatStep a b h heq
  · exact repeatStep b a h heq.symm

/-- When the order covers all coordinates, the state is a full fixed point. -/
theorem fixed_point_of_cover (s : Fin n → Bool) (order : List (Fin n))
    (covers : ∀ i : Fin n, i ∈ order) :
    ∃ t < 2 ^ n, isFixedPoint W (passes W s order t) := by
  obtain ⟨t, bound, fixed⟩ := free_fixed_point W hsym hdiag s order
  exact ⟨t, bound, fun i => fixed i (covers i)⟩

end
end MagicBrainFormal
