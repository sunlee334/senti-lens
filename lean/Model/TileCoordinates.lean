/-!
Source checked during annotation-workflow hardening (unborn main). Models the row-major index calculation
in src/senti_lens/model.py:41–43 (_tile_flat_index) and its upper-triangular block traversal
in Network._inference_proposals. Nat represents the nonnegative indices.
Each tile reports its actual width and height, including a shorter final tile.
Python integers are unbounded; PyTorch indices and intermediate products must fit
signed 64-bit integers. Candidate masks, score ranking and predictions are outside scope.
-/
namespace TileCoordinates

/-- src/senti_lens/model.py:41–43, _tile_flat_index: convert one flattened tile index. -/
def tileFlatIndex (i width rowStart colStart length : Nat) : Nat :=
  (rowStart + i / width) * length + colStart + i % width

def validTileIndex (i width height rowStart colStart length : Nat) : Prop :=
  0 < width ∧ i < height * width ∧ rowStart + height ≤ length ∧ colStart + width ≤ length

instance (i w h r c n : Nat) : Decidable (validTileIndex i w h r c n) := by
  unfold validTileIndex
  infer_instance

private theorem row_major_bound {row col h w : Nat} (hr : row < h) (hc : col < w) :
    row * w + col < h * w := by
  have hi := Nat.mul_le_mul_right w hr
  rw [Nat.succ_mul] at hi
  omega

private theorem decode {row col w : Nat} (hc : col < w) :
    (row * w + col) / w = row ∧ (row * w + col) % w = col := by
  constructor
  · rw [Nat.mul_comm row w, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hc, Nat.add_zero]
  · rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hc]

theorem bounded_and_recovers_cell (i w h r c n : Nat) (hv : validTileIndex i w h r c n) :
    let idx := tileFlatIndex i w r c n
    idx < n * n ∧ idx / n = r + i / w ∧ idx % n = c + i % w := by
  obtain ⟨hw, hi, hr, hc⟩ := hv
  have hrow := (Nat.div_lt_iff_lt_mul hw).2 hi
  have hcol := Nat.mod_lt i hw
  have hc' : c + i % w < n := by omega
  have decoded := decode (row := r + i / w) hc'
  simp only [tileFlatIndex, Nat.add_assoc]
  exact ⟨row_major_bound (by omega) hc', decoded⟩

/-- For each global cell, use its containing block and the width of the final column tile. -/
theorem covers_matrix_cell (row col n block : Nat) (hr : row < n) (hc : col < n)
    (hb : 0 < block) :
    let r := row / block * block
    let c := col / block * block
    let w := min block (n - c)
    let h := min block (n - r)
    let i := row % block * w + col % block
    i < h * w ∧ tileFlatIndex i w r c n = row * n + col := by
  let r := row / block * block
  let c := col / block * block
  let w := min block (n - c)
  let h := min block (n - r)
  have rr : r + row % block = row := by
    simpa [r, Nat.mul_comm] using Nat.div_add_mod row block
  have cc : c + col % block = col := by
    simpa [c, Nat.mul_comm] using Nat.div_add_mod col block
  have hrow : row % block < h :=
    Nat.lt_min.mpr ⟨Nat.mod_lt _ hb, by omega⟩
  have hcol : col % block < w :=
    Nat.lt_min.mpr ⟨Nat.mod_lt _ hb, by omega⟩
  have decoded := decode (row := row % block) hcol
  change row % block * w + col % block < h * w ∧
    tileFlatIndex (row % block * w + col % block) w r c n = row * n + col
  constructor
  · exact row_major_bound hrow hcol
  · rw [tileFlatIndex, decoded.1, decoded.2, rr, Nat.add_assoc, cc]

private theorem bounded_and_recovers_cell.witness :
    ∃ i w h r c n, validTileIndex i w h r c n :=
  ⟨3, 2, 2, 3, 5, 7, by decide⟩

private theorem covers_matrix_cell.witness :
    ∃ row col n block : Nat, row < n ∧ col < n ∧ 0 < block :=
  ⟨3, 6, 7, 5, by decide⟩

/-- Membership conditions for range(0, length, block) and range(rowStart, length, block). -/
def visited (r c n block : Nat) : Bool :=
  decide (r < n ∧ r % block = 0 ∧ r ≤ c ∧ c < n ∧ (c - r) % block = 0)

theorem visits_valid_span (row col n block : Nat) (hpair : row ≤ col) (hc : col < n)
    (hb : 0 < block) :
    visited (row / block * block) (col / block * block) n block = true := by
  have hr := Nat.div_mul_le_self row block
  have hcol := Nat.div_mul_le_self col block
  have order := Nat.mul_le_mul_right block (Nat.div_le_div_right (c := block) hpair)
  simp only [visited, decide_eq_true_eq]
  refine ⟨by omega, Nat.mul_mod_left _ _, order, by omega, ?_⟩
  rw [← Nat.sub_mul, Nat.mul_mod_left]

private theorem visits_valid_span.witness :
    ∃ row col n block : Nat, row ≤ col ∧ col < n ∧ 0 < block :=
  ⟨3, 6, 7, 5, by decide⟩

/-- Exhaustively check small square matrices and separately exercise production-sized edges. -/
private def cells (n b : Nat) (points : List Nat) : List (Nat × Nat × Nat × Nat × Nat × Nat) :=
  points.flatMap fun row => points.map fun col =>
    let r := row / b * b
    let c := col / b * b
    let w := min b (n - c)
    (row % b * w + col % b, w, r, c, n, row * n + col)

private def cases := (List.range 8).flatMap fun n =>
  (List.range 10).flatMap fun b => cells n (b + 1) (List.range n)

private def edges := cells 1 1 [0] ++ cells 385 256 [0, 255, 256, 384] ++
  cells 769 384 [0, 383, 384, 767, 768] ++
  cells 70001 256 [0, 69887, 69888, 70000]

private def badCases := (cases ++ edges).filter fun (i, w, r, c, n, expected) =>
  tileFlatIndex i w r c n != expected

private def missingSpan (n block : Nat) : Bool := (List.range n).any fun row =>
  (List.range n).any fun col =>
    row ≤ col && !(visited (row / block * block) (col / block * block) n block)

#guard (List.range 8).all fun n => (List.range 10).all fun b => !(missingSpan n (b + 1))
#guard visited 768 768 769 384 && visited 384 768 769 384

#eval badCases
#guard badCases.isEmpty
#guard cases.contains (1, 1, 2, 4, 5, 19)
#guard edges.contains (0, 1, 768, 768, 769, 591360)

#eval do
  for (i, w, r, c, n, _) in edges do
    IO.println s!"VECTOR {i} {w} {r} {c} {n} {tileFlatIndex i w r c n}"

end TileCoordinates
