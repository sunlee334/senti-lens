/-!
Transcription of src/senti_lens/data.py:42-44, valid_bounds, called by validate_span at lines 72-87.
Source checked during annotation-workflow hardening (unborn main). Callers supply integer code-point
offsets and a nonnegative Python string length. Type checks, text extraction and learned
predictions are outside this arithmetic model. Python integers have arbitrary precision.
-/

namespace SpanBounds

def validBounds (start stop : Int) (length : Nat) : Bool :=
  decide (0 ≤ start ∧ start < stop ∧ stop ≤ (length : Int))

/-- There is a positive number of code points to take, and all fit after start. -/
def fits (start stop : Int) (length : Nat) : Prop :=
  0 ≤ start ∧ 0 < stop - start ∧ stop - start ≤ (length : Int) - start

instance (start stop : Int) (length : Nat) : Decidable (fits start stop length) := by
  unfold fits
  infer_instance

theorem bounds_iff_fits (start stop : Int) (length : Nat) :
    validBounds start stop length = true ↔ fits start stop length := by
  simp [validBounds, fits] <;> omega

private def offsets : List Int := [-2, -1, 0, 1, 2, 3, 4, 5]

#guard (List.range 5).all fun n => offsets.all fun s => offsets.all fun e =>
  validBounds s e n == decide (fits s e n)

#guard validBounds 0 4 4 && !(validBounds 0 0 0) && !(validBounds (-1) 1 4)

#eval do
  for n in List.range 5 do
    for s in offsets do
      for e in offsets do
        IO.println s!"VECTOR {s} {e} {n} {validBounds s e n}"

end SpanBounds
