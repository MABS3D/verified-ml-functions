import Papers.MultiEpochSGD.Lean.MultiEpochMatrixProduct
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix Finset
open scoped BigOperators
variable {d : ℕ}

def blockProd (n : ℕ) (A : Fin n→Sq d) := epochProd id n A

theorem block_contractive (n : ℕ) (A : Fin n→Sq d) (con : ∀ i,Contractive (A i)) :
    Contractive (blockProd n A) := by
  induction n with
  | zero=>exact one_contractive _
  | succ n ih=>exact mul_contractive (ih (fun i=>A i.succ) (fun i=>con _)) (con 0)

theorem frob_combine {c : ℝ} (U V : Sq d) :
    c*frob2 (U+V) ≤ c*(c+1)*frob2 U+(c+1)*frob2 V := by
  simp only [frob2,venergy,Matrix.add_apply,Finset.mul_sum,←Finset.sum_add_distrib]
  apply sum_le_sum;intro j _;apply sum_le_sum;intro i _
  nlinarith only [sq_nonneg (c*U i j-V i j)]

/-- A deterministic telescoping bound for chronologically ordered blocks.
The block lengths may differ. No stochastic-independence assumption is present. -/
theorem blocks_sq (n : ℕ) (A B : Fin n→Sq d) (ha : ∀ i,Contractive (A i)) (hb : ∀ i,Contractive (B i).transpose) :
    frob2 (blockProd n A-blockProd n B) ≤ n*∑ i,frob2 (A i-B i) := by
  induction n with
  | zero=>simp [blockProd,epochProd,frob2,venergy]
  | succ n ih=>
    cases n with
    | zero=>simp [blockProd,epochProd]
    | succ k=>
      let n:=k+1
      let Q:=blockProd n (fun i=>A i.succ)
      let M:=blockProd n (fun i=>B i.succ)
      let U:=Q*(A 0-B 0)
      let V:=(Q-M)*B 0
      have pos:0<(n:ℝ):=by dsimp [n];positivity
      have eq:Q*A 0-M*B 0=U+V:=by dsimp only [U,V];noncomm_ring
      have H:=ih (fun i=>A i.succ) (fun i=>B i.succ) (fun i=>ha _) (fun i=>hb _)
      change frob2 (Q-M) ≤ (n:ℝ)*∑ i : Fin n,frob2 (A i.succ-B i.succ) at H
      have C:=frob_combine (c:=(n:ℝ)) U V
      have u:frob2 U ≤ frob2 (A 0-B 0):=frob_contract_left (block_contractive n _ (fun i=>ha i.succ)) _
      have v:frob2 V ≤ frob2 (Q-M):=frob_contract_right (hb 0) _
      have I:=add_le_add (mul_le_mul_of_nonneg_left u (show 0 ≤ (n:ℝ)*(n+1) by positivity))
        (mul_le_mul_of_nonneg_left (v.trans H) (show 0 ≤ (n:ℝ)+1 by positivity))
      change frob2 (Q*A 0-M*B 0) ≤ ((n+1:ℕ):ℝ)*_
      rw [eq,Fin.sum_univ_succ,Nat.cast_succ]
      apply le_of_mul_le_mul_left (a:=(n:ℝ)) _ pos
      exact (C.trans I).trans_eq (by ring)

/-- Reuse may correlate all blocks arbitrarily. Marginal bounds suffice. -/
theorem dependent_blocks {S : Type*} [Fintype S] (p : S→ℝ) (hp : ∀ z,0 ≤ p z)
    (n : ℕ) (A : S→Fin n→Sq d) (B : Fin n→Sq d) (ha : ∀ z i,Contractive (A z i)) (hb : ∀ i,Contractive (B i).transpose)
    (b : Fin n→ℝ) (err : ∀ i,(∑ z,p z*frob2 (A z i-B i)) ≤ b i) :
    (∑ z,p z*frob2 (blockProd n (A z)-blockProd n B)) ≤ n*∑ i,b i := by
  have H:=sum_le_sum (s:=univ) (fun z _=>mul_le_mul_of_nonneg_left (blocks_sq n (A z) B (ha z) hb) (hp z))
  refine H.trans ?_
  simp_rw [mul_left_comm (p _) (n:ℝ),←mul_sum]
  apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg _)
  simp_rw [mul_sum];rw [sum_comm];exact sum_le_sum (fun i _=>err i)
end
end Recurrent.MultiEpoch
