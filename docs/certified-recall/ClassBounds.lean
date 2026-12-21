import Std

/-!
Exact integer bounds for the class mean of 2^(-Hamming distance).
Check with `lean +leanprover/lean4:v4.28.0 docs/certified-recall/ClassBounds.lean`.

Multiplying each term by the common scale 2^w gives a natural number.
For a nonempty class the denominator is its row count times this scale.
The proof starts from counts for one admissible completion and flip set.
It does not require different rows to attain their extrema simultaneously.
Consequently a strict separation certifies a win, but overlap is inconclusive.
-/

namespace MagicBrain.ClassBounds

/-- Relative to one prototype, flips either fix visible mismatches or break
visible matches. Hidden positions contribute additional mismatches. -/
structure Row where
  visible : Nat
  fixed : Nat
  broken : Nat
  hidden : Nat

def valid (w u e : Nat) (r : Row) : Prop :=
  r.visible + u ≤ w ∧ r.fixed ≤ r.visible ∧
  r.broken ≤ w - (r.visible + u) ∧ r.fixed + r.broken ≤ e ∧ r.hidden ≤ u

def distance (r : Row) : Nat := r.visible - r.fixed + r.broken + r.hidden

theorem distance_bounds {w u e : Nat} {r : Row} (h : valid w u e r) :
    r.visible - e ≤ distance r ∧ distance r ≤ min w (r.visible + u + e) := by
  unfold valid at h
  unfold distance
  omega

def weight (w d : Nat) : Nat := 2 ^ (w - d)

def lower (w u e : Nat) (r : Row) := weight w (min w (r.visible + u + e))
def actual (w : Nat) (r : Row) := weight w (distance r)
def upper (w e : Nat) (r : Row) := weight w (r.visible - e)

theorem weight_antitone {w d₁ d₂ : Nat} (h : d₁ ≤ d₂) :
    weight w d₂ ≤ weight w d₁ := by
  exact Nat.pow_le_pow_right (by decide) (Nat.sub_le_sub_left h w)

theorem row_bounds {w u e : Nat} {r : Row} (h : valid w u e r) :
    lower w u e r ≤ actual w r ∧ actual w r ≤ upper w e r :=
  ⟨weight_antitone (distance_bounds h).2, weight_antitone (distance_bounds h).1⟩

def total (f : Row → Nat) (rows : List Row) := (rows.map f).sum

theorem total_bounds {w u e : Nat} {rows : List Row}
    (h : ∀ r ∈ rows, valid w u e r) :
    total (lower w u e) rows ≤ total (actual w) rows ∧
    total (actual w) rows ≤ total (upper w e) rows := by
  induction rows with
  | nil => exact ⟨Nat.le_refl _, Nat.le_refl _⟩
  | cons r rows ih =>
    obtain ⟨lo, hi⟩ := row_bounds (h r (by simp))
    obtain ⟨los, his⟩ := ih (fun t ht => h t (List.mem_cons_of_mem _ ht))
    simp only [total, List.map_cons, List.sum_cons] at *
    exact ⟨Nat.add_le_add lo los, Nat.add_le_add hi his⟩

/-- Cross multiplication compares means even for classes of unequal size.
The strict premise itself excludes an empty class on either side. -/
theorem strict_mean {w u e : Nat} {a b : List Row}
    (ha : ∀ r ∈ a, valid w u e r) (hb : ∀ r ∈ b, valid w u e r)
    (sep : total (lower w u e) a * b.length > total (upper w e) b * a.length) :
    total (actual w) a * b.length > total (actual w) b * a.length := by
  have left := Nat.mul_le_mul_right b.length (total_bounds ha).1
  have right := Nat.mul_le_mul_right a.length (total_bounds hb).2
  exact Nat.lt_of_le_of_lt right (Nat.lt_of_lt_of_le sep left)

theorem exact_complete {w : Nat} {rows : List Row}
    (h : ∀ r ∈ rows, valid w 0 0 r) :
    total (lower w 0 0) rows = total (actual w) rows ∧
    total (actual w) rows = total (upper w 0) rows := by
  induction rows with
  | nil => exact ⟨rfl, rfl⟩
  | cons r rows ih =>
    obtain ⟨los, his⟩ := ih (fun t ht => h t (List.mem_cons_of_mem _ ht))
    have hr := h r (by simp)
    have hv : r.visible ≤ w := by
      unfold valid at hr
      omega
    have hd : distance r = r.visible := by
      have := distance_bounds hr
      omega
    have lo : lower w 0 0 r = actual w r := by
      simp [lower, actual, hd, Nat.min_eq_right hv]
    have hi : actual w r = upper w 0 r := by simp [actual, upper, hd]
    simp only [total, List.map_cons, List.sum_cons] at los his ⊢
    exact ⟨by rw [lo, los], by rw [hi, his]⟩

#print axioms distance_bounds
#print axioms weight_antitone
#print axioms row_bounds
#print axioms total_bounds
#print axioms strict_mean
#print axioms exact_complete

end MagicBrain.ClassBounds
