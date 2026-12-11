/-!
Source read at a1cb06b with the local v4 changes in src/senti_lens/evaluation.py,
_VerdictScores.add and report. Each reviewed gold-labelled reply is either correct,
incorrect, or unlabelled by the predictor (deferred or failed). Counts are arbitrary
nonnegative integers. Reviews with no reference polarity are outside this partition.
This checks denominators before division, not rounded floating-point scores.
-/
namespace DecisionCoverage

def decided (labelled deferred : Nat) : Int :=
  (labelled : Int) - deferred

theorem partition (correct wrong deferred : Nat) :
    let labelled := correct + wrong + deferred
    decided labelled deferred = (correct : Int) + wrong ∧
    (correct : Int) ≤ decided labelled deferred ∧ decided labelled deferred ≤ labelled := by
  simp [decided]
  omega

#guard (List.range 5).all fun c => (List.range 5).all fun w => (List.range 5).all fun d =>
  decided (c+w+d) d == (c+w : Nat)

#eval do
  for c in List.range 5 do
    for w in List.range 5 do
      for d in List.range 5 do
        IO.println s!"COVERAGE {c} {w} {d} {decided (c+w+d) d}"

end DecisionCoverage
