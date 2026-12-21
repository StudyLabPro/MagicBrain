import Std

/-!
Check with `lean +leanprover/lean4:v4.28.0 -DwarningAsError=true docs/certified-recall/ScreenBounds.lean`.

For the current observation fix one anchor of minimum visible cost best.
On the h differences between the anchor and a row, s votes favor the anchor,
t favor the row. At most u differences are hidden. This screen rules out
strict separation by two interval tests. It says nothing about whether
another test could determine a winner, or what a later observation will show.
-/

namespace MagicBrain.ScreenBounds

structure Row where
  cost : Nat
  h : Nat
  s : Nat
  t : Nat

def valid (w u best : Nat) (r : Row) : Prop :=
  best ≤ r.cost ∧ r.cost + u ≤ w ∧ r.h ≤ w ∧
  r.cost + r.t = best + r.s ∧ r.s + r.t ≤ r.h ∧ r.h ≤ r.s + r.t + u

def relLo (w e : Nat) (r : Row) : Nat := 2 ^ (w - r.h + 2 * (r.t - e))
def relHi (w e : Nat) (r : Row) : Nat := 2 ^ (w + r.h - 2 * (r.s - e))
def absLo (w u e : Nat) (r : Row) : Nat := 2 ^ (w - min w (r.cost + u + e))
def absHi (w e : Nat) (r : Row) : Nat := 2 ^ (w - (r.cost - e))

/-- Written with addition so a negative difference is never clipped to zero. -/
theorem slack {w u best : Nat} {r : Row} (v : valid w u best r) :
    r.t ≤ r.s ∧ r.h + r.cost ≤ 2 * r.s + u + best := by
  unfold valid at v
  omega

/-- Same exponent as the relative certificate written in terms of remaining votes. -/
theorem relative_upper_form {w u best : Nat} {r : Row} (v : valid w u best r) (e : Nat) :
    relHi w e r = 2 ^ (w - r.h + 2 * (r.h - (r.s - e))) := by
  unfold valid at v
  unfold relHi
  congr 1
  omega

theorem lower_caps {w u best : Nat} {r : Row} (v : valid w u best r) (e : Nat) :
    relLo w e r ≤ 2 ^ w ∧ absLo w u e r ≤ 2 ^ (w - u - best) := by
  have := slack v
  unfold valid at v
  unfold relLo absLo
  constructor <;> apply Nat.pow_le_pow_right (by decide) <;> omega

theorem gain {n k x y : Nat} (size : n ≤ 2 ^ k) (enough : k + x ≤ y) :
    n * 2 ^ x ≤ 2 ^ y := by
  have h := Nat.mul_le_mul_right (2 ^ x) size
  rw [← Nat.pow_add] at h
  exact Nat.le_trans h (Nat.pow_le_pow_right (by decide) enough)

theorem upper_witness {w u best n k : Nat} {r : Row} (v : valid w u best r)
    (size : n ≤ 2 ^ k) (margin : 2 * r.s + k ≤ r.h) (e : Nat) :
    n * 2 ^ w ≤ relHi w e r ∧ n * 2 ^ (w - u - best) ≤ absHi w e r := by
  have := slack v
  unfold valid at v
  unfold relHi absHi
  constructor <;> apply gain size <;> omega

def total (f : Row → Nat) (rows : List Row) := (rows.map f).sum

theorem sum_cap {rows : List Row} {f : Row → Nat} {cap : Nat}
    (h : ∀ r ∈ rows, f r ≤ cap) : total f rows ≤ rows.length * cap := by
  induction rows with
  | nil => simp [total]
  | cons r rows ih =>
    have head := h r (by simp)
    have tail := ih (fun t ht => h t (List.mem_cons_of_mem _ ht))
    simp only [total, List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul] at tail ⊢
    omega

theorem member_le_total {rows : List Row} {r : Row} (hr : r ∈ rows) (f : Row → Nat) :
    f r ≤ total f rows := by
  induction rows with
  | nil => simp at hr
  | cons t rows ih =>
    simp only [total, List.map_cons, List.sum_cons] at ih ⊢
    rcases List.mem_cons.mp hr with h | h
    · rw [h]
      omega
    · have := ih h
      omega

/-- The exponent k may be chosen separately for each class. -/
def screened (rows : List Row) : Prop :=
  ∃ r ∈ rows, ∃ k : Nat, rows.length ≤ 2 ^ k ∧ 2 * r.s + k ≤ r.h

theorem class_floors {w u best : Nat} {rows : List Row}
    (v : ∀ r ∈ rows, valid w u best r) (h : screened rows) (e : Nat) :
    rows.length * 2 ^ w ≤ total (relHi w e) rows ∧
    rows.length * 2 ^ (w - u - best) ≤ total (absHi w e) rows := by
  obtain ⟨r, hr, k, size, margin⟩ := h
  obtain ⟨rel, abs⟩ := upper_witness (v r hr) size margin e
  exact ⟨Nat.le_trans rel (member_le_total hr _), Nat.le_trans abs (member_le_total hr _)⟩

variable {C : Type}

def separated (rows : C → List Row) (lo hi : Row → Nat) : Prop :=
  ∃ i, ∀ j, i ≠ j → total lo (rows i) * (rows j).length >
    total hi (rows j) * (rows i).length

theorem no_separation {rows : C → List Row} {lo hi : Row → Nat} {cap : Nat}
    {a b : C} (diff : a ≠ b) (sa : screened (rows a)) (sb : screened (rows b))
    (low : ∀ i, ∀ r ∈ rows i, lo r ≤ cap)
    (high : ∀ j, screened (rows j) → (rows j).length * cap ≤ total hi (rows j)) :
    ¬separated rows lo hi := by
  rintro ⟨i, win⟩
  have rival : ∃ j, i ≠ j ∧ screened (rows j) := by
    by_cases h : i = a
    · exact ⟨b, h ▸ diff, sb⟩
    · exact ⟨a, h, sa⟩
  obtain ⟨j, ne, sj⟩ := rival
  have left := Nat.mul_le_mul_right (rows j).length (sum_cap (low i))
  have right := Nat.mul_le_mul_right (rows i).length (high j sj)
  rw [Nat.mul_right_comm, Nat.mul_comm (rows i).length (rows j).length,
    Nat.mul_right_comm] at left
  exact Nat.not_lt_of_le (Nat.le_trans left right) (win j ne)

theorem both_fail {w u best : Nat} {rows : C → List Row} {a b : C}
    (v : ∀ i, ∀ r ∈ rows i, valid w u best r)
    (diff : a ≠ b) (sa : screened (rows a)) (sb : screened (rows b)) (e : Nat) :
    ¬separated rows (relLo w e) (relHi w e) ∧
    ¬separated rows (absLo w u e) (absHi w e) := by
  constructor
  · exact no_separation diff sa sb (fun i r h => (lower_caps (v i r h) e).1)
      (fun j h => (class_floors (v j) h e).1)
  · exact no_separation diff sa sb (fun i r h => (lower_caps (v i r h) e).2)
      (fun j h => (class_floors (v j) h e).2)

#print axioms slack
#print axioms relative_upper_form
#print axioms lower_caps
#print axioms gain
#print axioms upper_witness
#print axioms sum_cap
#print axioms member_le_total
#print axioms class_floors
#print axioms no_separation
#print axioms both_fail

end MagicBrain.ScreenBounds
