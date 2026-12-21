import Std

/-!
Check with `lean +leanprover/lean4:v4.28.0 -DwarningAsError=true docs/certified-recall/RelativeBounds.lean`.

For one completed world compare each row b to the same anchor a. Among h
differences, s observed signs favor a, t favor b. Flips lose or gain votes
for a. The hidden differences contribute the remaining votes. Common errors
count mismatches on positions where a and b agree. These counts can vary
by row, but the completed distance to a must stay fixed across all classes.
-/

namespace MagicBrain.RelativeBounds

structure Row where
  h : Nat
  s : Nat
  t : Nat
  lost : Nat
  gained : Nat
  hiddenVotes : Nat
  common : Nat

def valid (w e : Nat) (r : Row) : Prop :=
  r.common + r.h ≤ w ∧ r.s + r.t ≤ r.h ∧
  r.lost ≤ r.s ∧ r.gained ≤ r.t ∧ r.lost + r.gained ≤ e ∧
  r.hiddenVotes ≤ r.h - (r.s + r.t)

def z (r : Row) := r.s - r.lost + r.gained + r.hiddenVotes
def da (r : Row) := r.common + (r.h - z r)
def db (r : Row) := r.common + z r

/-- Natural subtraction clips the visible support at zero. -/
theorem vote_bounds {w e : Nat} {r : Row} (v : valid w e r) :
    r.s - e ≤ z r ∧ z r ≤ r.h - (r.t - e) := by
  unfold valid at v
  unfold z
  omega

def original (w : Nat) (r : Row) : Nat := 2 ^ (w - db r)
def relative (w : Nat) (r : Row) : Nat := 2 ^ (w + da r - db r)
def lower (w e : Nat) (r : Row) : Nat := 2 ^ (w - r.h + 2 * (r.t - e))
def upper (w e : Nat) (r : Row) : Nat := 2 ^ (w - r.h + 2 * (r.h - (r.s - e)))

theorem cancel_common {w e : Nat} {r : Row} (v : valid w e r) :
    relative w r = 2 ^ (w - r.h + 2 * (r.h - z r)) := by
  have := vote_bounds v
  unfold valid at v
  unfold relative da db
  congr 1
  omega

theorem scale {w e : Nat} {r : Row} (v : valid w e r) :
    relative w r = 2 ^ da r * original w r := by
  have := vote_bounds v
  unfold valid at v
  unfold relative original db
  rw [← Nat.pow_add]
  congr 1
  omega

theorem row_bounds {w e : Nat} {r : Row} (v : valid w e r) :
    lower w e r ≤ relative w r ∧ relative w r ≤ upper w e r := by
  rw [cancel_common v]
  have := vote_bounds v
  unfold valid at v
  unfold lower upper
  constructor <;> apply Nat.pow_le_pow_right (by decide) <;> omega

/-- Hidden agreeing coordinates do not affect the relative weight. -/
theorem exact_differences {w : Nat} {r : Row} (v : valid w 0 r)
    (full : r.s + r.t = r.h) :
    lower w 0 r = relative w r ∧ relative w r = upper w 0 r := by
  have := vote_bounds v
  rw [cancel_common v]
  unfold lower upper
  constructor <;> congr 1 <;> omega

def total (f : Row → Nat) (rows : List Row) := (rows.map f).sum

/-- One common factor for all terms of a class in this world. -/
theorem total_bounds {w e anchor : Nat} {rows : List Row}
    (h : ∀ r ∈ rows, valid w e r ∧ da r = anchor) :
    total (lower w e) rows ≤ 2 ^ anchor * total (original w) rows ∧
    2 ^ anchor * total (original w) rows ≤ total (upper w e) rows := by
  induction rows with
  | nil => simp [total]
  | cons r rows ih =>
    obtain ⟨v, ha⟩ := h r (by simp)
    have rb := row_bounds v
    rw [scale v, ha] at rb
    obtain ⟨los, his⟩ := ih (fun t ht => h t (List.mem_cons_of_mem _ ht))
    simp only [total, List.map_cons, List.sum_cons, Nat.mul_add] at los his ⊢
    exact ⟨Nat.add_le_add rb.1 los, Nat.add_le_add rb.2 his⟩

theorem exact_total {w anchor : Nat} {rows : List Row}
    (h : ∀ r ∈ rows, valid w 0 r ∧ da r = anchor)
    (full : ∀ r ∈ rows, r.s + r.t = r.h) :
    total (lower w 0) rows = 2 ^ anchor * total (original w) rows ∧
    2 ^ anchor * total (original w) rows = total (upper w 0) rows := by
  have eq : rows.map (lower w 0) = rows.map (upper w 0) := by
    apply List.map_congr_left
    intro r hr
    obtain ⟨lo, hi⟩ := exact_differences (h r hr).1 (full r hr)
    exact lo.trans hi
  have bounds := total_bounds h
  unfold total at bounds ⊢
  rw [eq] at bounds ⊢
  exact ⟨Nat.le_antisymm bounds.1 bounds.2, Nat.le_antisymm bounds.2 bounds.1⟩

/-- Strict separation certifies the ordering of the original class means.
Overlap can be inconclusive because extrema need not occur simultaneously. -/
theorem strict_mean {w e anchor : Nat} {a b : List Row}
    (ha : ∀ r ∈ a, valid w e r ∧ da r = anchor)
    (hb : ∀ r ∈ b, valid w e r ∧ da r = anchor)
    (sep : total (lower w e) a * b.length > total (upper w e) b * a.length) :
    total (original w) a * b.length > total (original w) b * a.length := by
  have left := Nat.mul_le_mul_right b.length (total_bounds ha).1
  have right := Nat.mul_le_mul_right a.length (total_bounds hb).2
  have win := Nat.lt_of_le_of_lt right (Nat.lt_of_lt_of_le sep left)
  rw [Nat.mul_assoc, Nat.mul_assoc] at win
  exact (Nat.mul_lt_mul_left (Nat.pow_pos (a := 2) (n := anchor) (by decide))).mp win

#print axioms vote_bounds
#print axioms cancel_common
#print axioms scale
#print axioms row_bounds
#print axioms exact_differences
#print axioms total_bounds
#print axioms exact_total
#print axioms strict_mean

end MagicBrain.RelativeBounds
