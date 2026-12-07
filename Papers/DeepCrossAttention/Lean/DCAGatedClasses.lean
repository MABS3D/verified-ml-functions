import Papers.DeepCrossAttention.Lean.DCAClasses
import Mathlib.LinearAlgebra.FiniteDimensional.Defs
namespace Recurrent.DCA
noncomputable section
open scoped BigOperators

/-- Finite-rank decomposition; no singular-value gap or invertible minor is assumed. -/
theorem rangeRankOneList {d} (M : Sq d) : ∃ xs : List (Sq d),
    xs.length = M.rank ∧ xs.sum = M ∧ ∀ x ∈ xs, x.rank ≤ 1 ∧ x.mulVecLin.range ≤ M.mulVecLin.range := by
  classical
  let V := M.mulVecLin.range
  let b := Module.finBasis ℝ V
  let col (j : Fin d) : V := ⟨M.col j, by
    change M.col j ∈ LinearMap.range M.mulVecLin
    refine ⟨Pi.single j 1, ?_⟩
    simp⟩
  let term (k : Fin M.rank) : Sq d := Matrix.vecMulVec (b k : Vec d) (fun j => b.repr (col j) k)
  refine ⟨List.ofFn term, by simp, ?_, ?_⟩
  · rw [List.sum_ofFn]
    ext i j
    let ev : V →ₗ[ℝ] ℝ := (LinearMap.proj i).comp V.subtype
    have h := congrArg ev (b.sum_repr (col j))
    simp only [map_sum, map_smul, smul_eq_mul] at h
    rw [Matrix.sum_apply]
    change (∑ k, (b k : Vec d) i * b.repr (col j) k) = M i j
    exact (Finset.sum_congr rfl fun k _ => mul_comm _ _).trans h
  · intro x hx
    obtain ⟨i,rfl⟩ := List.mem_ofFn.mp hx
    refine ⟨Matrix.rank_vecMulVec_le .., ?_⟩
    rintro y ⟨z,rfl⟩
    change (Matrix.vecMulVec (b i : Vec d) (fun j => b.repr (col j) i)).mulVec z ∈ V
    have he (m : ℝ) (u : Vec d) : MulOpposite.op m • u = m • u := by
      funext j; exact mul_comm _ _
    rw [Matrix.vecMulVec_mulVec,he]
    exact V.smul_mem _ (b i).property

theorem rankOneList {d} (M : Sq d) : ∃ xs : List (Sq d),
    xs.length = M.rank ∧ xs.sum = M ∧ ∀ x ∈ xs, x.rank ≤ 1 := by
  obtain ⟨xs,hl,hs,h⟩ := rangeRankOneList M
  exact ⟨xs,hl,hs,fun A hA => (h A hA).1⟩

def readBank {d} (weights : Set (Sq d)) : List (Sq d) → Set (Sq d)
  | [] => weights
  | h::hs => {y | ∃ D ∈ weights, ∃ t ∈ readBank weights hs, y = D*h+t}

/-- The output of each linear sublayer is computed from its own weighted read;
all prior raw sublayer outputs and the initial identity remain addressable. -/
inductive Gates {d} (W : Set (Sq d)) : List ℕ → List (Sq d) → Prop where
  | nil : Gates W [] []
  | step {rs history r A R} (h : Gates W rs history) (ha : Matrix.rank A ≤ r)
      (hr : R ∈ readBank W history) : Gates W (r::rs) ((A*R)::history)

private theorem rank_plus {d} (A B : Sq d) : (A+B).rank ≤ A.rank+B.rank := by
  unfold Matrix.rank
  rw [Matrix.mulVecLin_add]
  exact (Submodule.finrank_mono (LinearMap.range_add_le _ _)).trans
    (Submodule.finrank_add_le_finrank_add_finrank _ _)

theorem sum_rank_one {d} (xs : List (Sq d)) (h : ∀ x ∈ xs, x.rank ≤ 1) :
    xs.sum.rank ≤ xs.length := by
  induction xs with
  | nil => simp
  | cons a xs ih =>
    rw [List.sum_cons,List.length_cons]
    have h1 := h a (by simp)
    have h2 := ih (fun x hx => h _ (List.mem_cons_of_mem _ hx))
    exact (rank_plus ..).trans (by omega)

theorem readBank_skip {d} (W : Set (Sq d)) (h0 : 0 ∈ W) (xs : List (Sq d)) {D} (hd : D ∈ W) :
    D ∈ readBank W xs := by
  induction xs with
  | nil => exact hd
  | cons a xs ih => exact ⟨0,h0,D,ih,by simp⟩

theorem gated_upper {d} {W : Set (Sq d)} {rs hs} (h : Gates W rs hs) {Y : Sq d}
    (hy : Y ∈ readBank W hs) : Y ∈ linearClass rs.sum W := by
  induction h generalizing Y with
  | nil =>
    exact ⟨Y,hy,by simp⟩
  | @step rs hs r A R _ ha _ ih =>
    rcases hy with ⟨D,_,t,ht,rfl⟩
    rcases ih ht with ⟨w,hw,hb⟩
    refine ⟨w,hw,?_⟩
    rw [add_sub_assoc]
    have hr := (Matrix.rank_mul_le_right D (A*R)).trans ((Matrix.rank_mul_le_left A R).trans ha)
    exact (rank_plus ..).trans (Nat.add_le_add hr hb)

/-- For the reverse inclusion, choose the embedding as input in each sublayer.
Group rank-one terms to respect each separate layer budget. -/
theorem gated_construct {d} (W : Set (Sq d)) (h0 : 0 ∈ W) (h1 : 1 ∈ W)
    (rs : List ℕ) (xs : List (Sq d)) (hx : ∀ x ∈ xs, x.rank ≤ 1) (hlen : xs.length ≤ rs.sum)
    (D : Sq d) (hD : D ∈ W) :
    ∃ hs, Gates W rs hs ∧ D+xs.sum ∈ readBank W hs := by
  induction rs generalizing xs with
  | nil =>
    have : xs = [] := List.length_eq_zero_iff.mp (by simpa using hlen)
    subst xs
    exact ⟨[],Gates.nil,by simpa [readBank] using hD⟩
  | cons r rs ih =>
    have hd : (xs.drop r).length ≤ rs.sum := by
      simp only [List.length_drop, List.sum_cons] at *; omega
    obtain ⟨hs,hg,hr⟩ := ih (xs.drop r) (fun x hx' => hx x (List.mem_of_mem_drop hx')) hd
    let A := (xs.take r).sum
    have ha : A.rank ≤ r := (sum_rank_one _ (fun x hx' => hx x (List.mem_of_mem_take hx'))).trans
      (by simp [List.length_take])
    have hh := Gates.step hg ha (readBank_skip W h0 hs h1)
    rw [mul_one] at hh
    refine ⟨A::hs,hh,1,h1,D+(xs.drop r).sum,hr,?_⟩
    have hadd := congrArg List.sum (List.take_append_drop r xs)
    simp only [List.sum_append] at hadd
    rw [← hadd,one_mul]; change D+((xs.take r).sum+(xs.drop r).sum) = (xs.take r).sum+(D+(xs.drop r).sum)
    abel

theorem gatedClass_exact {d} (W : Set (Sq d)) (h0 : 0 ∈ W) (h1 : 1 ∈ W) (rs : List ℕ) :
    {Y | ∃ hs, Gates W rs hs ∧ Y ∈ readBank W hs} = linearClass rs.sum W := by
  ext Y
  constructor
  · rintro ⟨hs,hg,hy⟩; exact gated_upper hg hy
  · rintro ⟨D,hD,hY⟩
    obtain ⟨xs,hl,hs,hx⟩ := rankOneList (Y-D)
    obtain ⟨bank,hm,hr⟩ := gated_construct W h0 h1 rs xs hx (hl.le.trans hY) D hD
    rw [hs,add_sub_cancel] at hr
    exact ⟨bank,hm,hr⟩
abbrev scalarWeights (d : ℕ) := Set.range (fun a : ℝ => a • (1 : Sq d))
abbrev diagonalWeights (d : ℕ) := Set.range (@Matrix.diagonal (Fin d) ℝ _ _)

theorem grn1Class_exact (d : ℕ) (rs : List ℕ) :
    {Y | ∃ hs, Gates (scalarWeights d) rs hs ∧ Y ∈ readBank (scalarWeights d) hs} =
    scalarClass d rs.sum :=
  gatedClass_exact (scalarWeights d) ⟨0,by simp⟩ ⟨1,by simp⟩ rs

theorem grn2Class_exact (d : ℕ) (rs : List ℕ) :
    {Y | ∃ hs, Gates (diagonalWeights d) rs hs ∧ Y ∈ readBank (diagonalWeights d) hs} =
    diagClass d rs.sum :=
  gatedClass_exact (diagonalWeights d) ⟨0,by simp⟩ ⟨1,by simp⟩ rs
end
end Recurrent.DCA
