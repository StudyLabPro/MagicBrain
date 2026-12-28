import Std

/-!
Arithmetic of the decision-only Hamming certificate. Check from the repo root
with `lean +leanprover/lean4:v4.28.0 docs/certified-recall/DecisionBounds.lean`.

For each rival, s counts visible signs supporting the leader where the rows
differ, d counts all differences, e is one global flip budget. A suffix of
r bits adds a support and b differences, with a ≤ b ≤ r. Zero padding only
enlarges the suffix bound. These proofs assume the counters are correct.
-/

namespace MagicBrain.Decision

def wins (s d e : Nat) : Prop := s > d / 2 + e

def gap (s d : Nat) : Int := (s : Int) - ((d : Int) - s)

theorem strict_threshold (s d e : Nat) :
    wins s d e ↔ gap s d > 2 * (e : Int) := by
  unfold wins gap
  omega

theorem suffix_bounds {s d a b r : Nat} (hab : a ≤ b) (hbr : b ≤ r) :
    gap s d - r ≤ gap (s + a) (d + b) ∧
    gap (s + a) (d + b) ≤ gap s d + r := by
  unfold gap
  omega

/-- Even an all-support suffix cannot make this pair a strict win. -/
theorem early_reject {s d e a b r : Nat} (hab : a ≤ b) (hbr : b ≤ r)
    (h : gap s d + r ≤ 2 * (e : Int)) : ¬wins (s + a) (d + b) e := by
  rw [strict_threshold]
  have := (suffix_bounds (s := s) (d := d) hab hbr).2
  omega

/-- Even a suffix entirely against the leader cannot spoil this pair. -/
theorem early_win {s d e a b r : Nat} (hab : a ≤ b) (hbr : b ≤ r)
    (h : gap s d - r > 2 * (e : Int)) : wins (s + a) (d + b) e := by
  rw [strict_threshold]
  have := (suffix_bounds (s := s) (d := d) hab hbr).1
  omega

/-- Inside the undecided interval, both outcomes occur among abstract tails. -/
theorem boundary_sharp {s d e r : Nat}
    (lo : gap s d - r ≤ 2 * (e : Int)) (hi : 2 * (e : Int) < gap s d + r) :
    ¬wins s (d + r) e ∧ wins (s + r) (d + r) e := by
  unfold gap at lo hi
  unfold wins
  omega

theorem skip_cost {cost best : Nat} (h : cost > best) (rest : Nat) :
    cost + rest > best := by omega

/-- Shared errors cancel. On differing positions the rival incurs s errors,
the leader incurs t, and u positions are hidden. Apply only to a final tie. -/
theorem visible_tie {common s t : Nat} (h : common + s = common + t) (u e : Nat) :
    ¬wins s (s + t + u) e := by
  unfold wins
  omega

/-- For an odd width the cutoff is ceil(width / 2). Requires a rival. -/
theorem budget_cutoff {s d width e : Nat} (hs : s ≤ d) (hd : d ≤ width)
    (he : width ≤ 2 * e) : ¬wins s d e := by
  unfold wins
  omega

/-- Bounds for signed intermediates if the padded bit capacity fits and
the large-budget case has already been handled. -/
theorem signed_range {s d r width e : Nat} (hs : s ≤ d) (hd : d + r ≤ width)
    (he : 2 * e < width) :
    -(width : Int) ≤ gap s d - r ∧ gap s d + r ≤ width ∧ 2 * (e : Int) < width := by
  unfold gap
  omega

#print axioms strict_threshold
#print axioms suffix_bounds
#print axioms early_reject
#print axioms early_win
#print axioms boundary_sharp
#print axioms skip_cost
#print axioms visible_tie
#print axioms budget_cutoff
#print axioms signed_range

end MagicBrain.Decision
