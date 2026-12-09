/-!
Transcription of examples/compare_queries.py:29-34,40-46, cardiff_predictor's position
capacity and predict's full-question length guard. Source read at initial implementation
(unborn main). Positions and limits use unbounded Python integers. Token counts are
nonnegative and include all special tokens. The unpadded XLM-R encoder assigns non-pad
positions starting at pad + 1. A literal pad token can reduce the largest position, so
the raw length check bounds the worst possible position for this count. The proof
assumes the supplied configuration describes the export and models only the length guard.
-/

namespace CardiffTokenLimit

def fullQuestionFits (positions pad : Int) (savedLimit : Option Nat) (tokens : Nat) : Bool :=
  let modelLimit := positions - pad - 1
  let limit := match savedLimit with
    | none => modelLimit
    | some k => min modelLimit (k : Int)
  decide ((tokens : Int) ≤ limit)

/-- The largest possible token position fits the table and the tokenizer accepts every token. -/
def withinBounds (positions pad : Int) (savedLimit : Option Nat) (tokens : Nat) : Bool :=
  decide (pad + (tokens : Int) < positions) &&
    savedLimit.all (fun k => decide (tokens ≤ k))

theorem accepted_iff_within_bounds (positions pad : Int) (savedLimit : Option Nat) (tokens : Nat) :
    fullQuestionFits positions pad savedLimit tokens = withinBounds positions pad savedLimit tokens := by
  apply Bool.eq_iff_iff.mpr
  cases savedLimit <;> simp [fullQuestionFits, withinBounds] <;> omega

private def configurations : List (Int × Int × Option Nat) :=
  [(7, 1, none), (7, 1, some 4), (514, 1, none), (9, 2, some 8)]

#guard configurations.all fun (positions, pad, limit) => (List.range 517).all fun n =>
  fullQuestionFits positions pad limit n == withinBounds positions pad limit n

#guard fullQuestionFits 514 1 none 512 && !(fullQuestionFits 514 1 none 513) &&
  fullQuestionFits 7 1 (some 4) 4 && !(fullQuestionFits 7 1 (some 4) 5)

#eval do
  for ((positions, pad, limit), boundary) in configurations.zip ([5, 4, 512, 6] : List Nat) do
    for n in [boundary, boundary + 1] do
      IO.println s!"VECTOR {positions} {pad} {repr limit} {n} {fullQuestionFits positions pad limit n}"

end CardiffTokenLimit
