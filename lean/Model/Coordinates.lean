/-!
Source checked during annotation-workflow hardening (unborn main). Transcribes
src/senti_lens/model.py:105–107 (_bounds), 110–114 (_source_span) and 323–324
(loss's flat gold index). Nat models Python's arbitrary-precision integer
arithmetic on valid, nonempty source-local half-open spans. Divisors are
positive on this domain. The corresponding score tensor must fit in memory
and its dimensions and flat index must fit PyTorch's signed 64-bit indexing.
Ranking, whitespace masks and learned predictions are outside this model.
-/

namespace Coordinates

/-- src/senti_lens/model.py:105–107 translates source-local offsets. -/
def bounds (query : Nat) (inAnswer : Bool) (start stop : Nat) : Nat × Nat :=
  let offset := if inAnswer then query else 0
  (offset + start, offset + stop)

/-- src/senti_lens/model.py:323–324 uses an inclusive column in the flat matrix. -/
def flatIndex (query answer : Nat) (inAnswer : Bool) (start stop : Nat) : Nat :=
  let (first, finish) := bounds query inAnswer start stop
  first * (query + answer) + finish - 1

/-- src/senti_lens/model.py:110–114 decodes the row and inclusive column. -/
def proposal (query answer index : Nat) : Bool × Nat × Nat :=
  let row := index / (query + answer)
  let last := index % (query + answer)
  if row < query then (false, row, last + 1)
  else (true, row - query, last + 1 - query)

def valid (query answer : Nat) (inAnswer : Bool) (start stop : Nat) : Prop :=
  start < stop ∧ stop ≤ (if inAnswer then answer else query)

instance (q a : Nat) (src : Bool) (s e : Nat) : Decidable (valid q a src s e) := by
  unfold valid
  infer_instance

private theorem cell_in_range {row stop n : Nat} (hrow : row < n)
    (hstop : 0 < stop) (hend : stop ≤ n) : row * n + stop - 1 < n * n := by
  have h := Nat.mul_le_mul_right n hrow
  rw [Nat.succ_mul] at h
  omega

private theorem divmod_cell {row stop n : Nat} (hstop : 0 < stop) (hend : stop ≤ n) :
    (row * n + stop - 1) / n = row ∧ (row * n + stop - 1) % n + 1 = stop := by
  have remainder : stop - 1 < n := by omega
  have hpos : 0 < n := by omega
  rw [Nat.add_sub_assoc hstop]
  constructor
  · rw [Nat.mul_comm row n, Nat.mul_add_div hpos, Nat.div_eq_of_lt remainder, Nat.add_zero]
  · rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt remainder]
    omega

theorem index_within_matrix (q a : Nat) (src : Bool) (s e : Nat) (h : valid q a src s e) :
    flatIndex q a src s e < (q + a) * (q + a) := by
  cases src <;> simp only [valid, Bool.false_eq_true, ite_false, ite_true] at h <;>
    simp [flatIndex, bounds] <;> apply cell_in_range <;> omega

theorem recovers_source_span (q a : Nat) (src : Bool) (s e : Nat) (h : valid q a src s e) :
    proposal q a (flatIndex q a src s e) = (src, s, e) := by
  cases src with
  | false =>
    simp [valid] at h
    have decoded := divmod_cell (row := s) (stop := e) (n := q + a) (by omega) (by omega)
    simp [proposal, flatIndex, bounds, decoded.1, decoded.2, show s < q by omega]
  | true =>
    simp [valid] at h
    have decoded := divmod_cell (row := q + s) (stop := q + e) (n := q + a) (by omega) (by omega)
    simp [proposal, flatIndex, bounds, decoded.1, decoded.2, show ¬ q + s < q by omega]

private theorem index_within_matrix.witness : ∃ q a src s e, valid q a src s e :=
  ⟨3, 2, false, 0, 3, by decide⟩

private theorem recovers_source_span.witness : ∃ q a src s e, valid q a src s e :=
  ⟨3, 2, true, 1, 2, by decide⟩

private def casesUpTo (limit : Nat) : List (Nat × Nat × Bool × Nat × Nat) :=
  let ns := List.range (limit + 1)
  ns.flatMap fun q => ns.flatMap fun a => [false, true].flatMap fun src =>
    ns.flatMap fun s => ns.filterMap fun e =>
      if valid q a src s e then some (q, a, src, s, e) else none

private def badCases (limit : Nat) := (casesUpTo limit).filter fun (q, a, src, s, e) =>
  let i := flatIndex q a src s e
  !(i < (q + a) * (q + a) && proposal q a i == (src, s, e))

#eval badCases 4
#guard (badCases 4).isEmpty
#guard (casesUpTo 4).contains (4, 0, false, 0, 4) && (casesUpTo 4).contains (0, 4, true, 3, 4)
#guard (casesUpTo 4).contains (4, 4, true, 0, 4) && (casesUpTo 4).contains (4, 4, false, 3, 4)

private def vectors := casesUpTo 4 ++
  [(128, 256, false, 127, 128), (128, 256, true, 0, 256), (128, 256, true, 255, 256)]

#eval do
  for (q, a, src, s, e) in vectors do
    let i := flatIndex q a src s e
    let (outSrc, first, finish) := proposal q a i
    IO.println s!"VECTOR {q} {a} {src} {s} {e} {i} {outSrc} {first} {finish}"

end Coordinates
