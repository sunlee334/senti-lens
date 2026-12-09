/-!
Source checked during annotation-workflow hardening (unborn main). In
src/senti_lens/analyzer.py:72–78, Analyzer._encode pairs the character id at
each source position with the three features for that original code point.
In src/senti_lens/model.py:175–184, Network._encode adds those features along
each row and supplies that row to the GRU as one time step.

The source is a list of code points. Both mappings can return arbitrary
nonnegative ids, including zero. A triple models the fixed-width feature
columns. Rows, offsets and lengths use Nat, matching Python's nonnegative
integers on tensors that fit in memory and signed 64-bit PyTorch dimensions.
The PyTorch embedding, feature sum and GRU are assumed to preserve their
documented sequence dimension. Unicode decomposition and numerical outputs
are outside this proof.
-/

namespace JamoPositions

abbrev Features := Nat × Nat × Nat
abbrev Row := Nat × Features

/-- Analyzer._encode constructs ids from text, then zips each with its code point's features. -/
def encode (charId : Nat → Nat) (features : Nat → Features) (text : List Nat) : List Row :=
  (text.map charId).zip (text.map features)

/-- A nonnegative half-open original-text slice, with ordinary clipping. -/
def slice (xs : List α) (start stop : Nat) := (xs.drop start).take (stop - start)

theorem one_row_per_codepoint (charId : Nat → Nat) (features : Nat → Features)
    (text : List Nat) : (encode charId features text).length = text.length := by
  simp [encode]

theorem preserves_original_slice (charId : Nat → Nat) (features : Nat → Features)
    (text : List Nat) (start stop : Nat) :
    slice (encode charId features text) start stop =
      (slice text start stop).map (fun ch => (charId ch, features ch)) := by
  simp [encode, List.zip_map', slice]

private def testId (ch : Nat) :=
  if ch == 32 || ch == 9 then 1 else if ch == 0xAC00 then 2 else 0

private def testFeatures (ch : Nat) : Features :=
  if ch == 0xAC00 then (1, 20, 0) else if ch == 0xAC01 then (1, 20, 41)
  else if ch == 0xD7A3 then (19, 40, 67) else (0, 0, 0)

private def texts : Nat → List (List Nat)
  | 0 => [[]]
  | n + 1 => [] :: (texts n).flatMap (fun tail => [32, 0xAC00, 0xAC01].map (· :: tail))

private def good (text : List Nat) (start stop : Nat) : Bool :=
  let rows := encode testId testFeatures text
  rows.length == text.length && slice rows start stop ==
    (slice text start stop).map (fun ch => (testId ch, testFeatures ch))

private def badCases (bound : Nat) := (texts bound).filter fun text =>
  let offsets := List.range (text.length + 2)
  !(offsets.all fun start => offsets.all fun stop => good text start stop)

#eval (badCases 5).take 3
#guard (badCases 5).isEmpty
#guard (texts 5).contains [] && (texts 5).contains [32, 0xAC00, 0xAC01, 32, 0xAC01]

private def vectors : List (List Nat × Nat × Nat) := [
  ([], 0, 0), ([32], 0, 1), ([0xAC00], 0, 1), ([0xAC01], 0, 1),
  ([32, 0xAC00, 0xAC01, 0x1F600, 0x1100, 0x1161, 0x0301, 9], 0, 8),
  ([32, 0xAC00, 0xAC01, 0x1F600, 0x1100, 0x1161, 0x0301, 9], 2, 5),
  ([0xD7A3, 0xAC00], 1, 2), ([0xD7A3, 0xD7A3], 0, 1),
  ([0xAC01, 32], 2, 2), ([0xAC01, 32], 2, 1), ([0xAC01, 32], 1, 4)]

#eval do
  for (text, start, stop) in vectors do
    let rows := encode testId testFeatures text
    let selected := (slice rows start stop).map fun (r : Row) =>
      [r.1, r.2.1, r.2.2.1, r.2.2.2]
    IO.println s!"VECTOR {text}|{start}|{stop}|{rows.length}|{selected}"

end JamoPositions
