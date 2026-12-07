import Papers.DeepCrossAttention.Lean.DCAClasses
import Mathlib.LinearAlgebra.Dual.Lemmas
namespace Recurrent.DCA.Residual
noncomputable section
open Submodule Module
abbrev E (d : ℕ) := Module.End ℝ (Vec d)
def dev {d} (f : E d) := Module.finrank ℝ (f-1).range
def fixed {d} (f : E d) := (f-1).ker
theorem in_fixed {d} (f : E d) (x : Vec d) : x ∈ fixed f ↔ f x = x := by simp [fixed,sub_eq_zero]

private theorem improved {d} {f g : E d} (inc : fixed f ≤ fixed g)
    {p : Vec d} (hold : p ∉ fixed f) (hnew : p ∈ fixed g) : dev g < dev f := by
  have hs : fixed f < fixed g := lt_of_le_of_ne inc (fun eq => hold (eq ▸ hnew))
  have hk := Submodule.finrank_lt_finrank_of_lt hs
  have hf := (f-1).finrank_range_add_finrank_ker
  have hg := (g-1).finrank_range_add_finrank_ker
  unfold fixed at hk
  unfold dev
  omega

private theorem cov_one {d} (F : Submodule ℝ (Vec d)) {x : Vec d} (hx : x ∉ F) :
    ∃ l : Vec d →ₗ[ℝ] ℝ, (∀y∈F,l y=0) ∧ l x=1 := by
  obtain ⟨l,h⟩ := Projective.exists_dual_eq_one ℝ (x:=F.mkQ x) (by simpa using hx)
  refine ⟨l.comp F.mkQ,?_,h⟩
  intro y hy
  change l (Submodule.Quotient.mk y)=0
  rw [(Submodule.Quotient.mk_eq_zero F).2 hy,map_zero]

private theorem cov_two {d} (F : Submodule ℝ (Vec d)) {x y : Vec d} (hx : x ∉ F) (hy : y ∉ F) :
    ∃ l : Vec d →ₗ[ℝ] ℝ, (∀z∈F,l z=0) ∧ l x=1 ∧ l y≠0 := by
  obtain ⟨l,hl,hx1⟩ := cov_one F hx
  by_cases hn : l y = 0
  · obtain ⟨k,hk,hy1⟩ := cov_one F hy
    by_cases hz : k x = 0
    · exact ⟨l+k,fun z h => by simp [hl z h,hk z h],by simp [hz,hx1],by simp [hn,hy1]⟩
    · exact ⟨(k x)⁻¹ • k,fun z h => by simp [hk z h],by simp [hz],by simp [hy1,hz]⟩
  · exact ⟨l,hl,hx1,hn⟩

private theorem update_rank {d} (l : Vec d →ₗ[ℝ] ℝ) (x : Vec d) :
    dev (1+l.smulRight x) ≤ 1 := by
  unfold dev
  rw [add_sub_cancel_left]
  refine (Submodule.finrank_mono (show (l.smulRight x).range ≤ ℝ ∙ x by
    rintro y ⟨v,rfl⟩
    exact Submodule.mem_span_singleton.mpr ⟨l v,rfl⟩)).trans ?_
  classical
  simpa using (finrank_span_le_card (R:=ℝ) ({x} : Set (Vec d)))

/-- Peel one rank-one residual update and gain a fixed direction, whether or
not f or any proposed A.1 pivot is invertible. -/
theorem peel {d} (f : E d) (hf : f ≠ 1) :
    ∃ g t : E d, g*t=f ∧ dev t ≤ 1 ∧ dev g < dev f := by
  classical
  by_cases hp : ∀z, f z ∈ fixed f
  · obtain ⟨p,hp'⟩ : ∃ p, f p ≠ p := by
      by_contra! h
      exact hf (LinearMap.ext h)
    let x := p-f p
    have hz : x≠0 := sub_ne_zero.mpr (Ne.symm hp')
    have hfx : f x = 0 := by simp [x,(in_fixed f _).mp (hp p)]
    have hx : x ∉ fixed f := by rw [in_fixed,hfx]; exact Ne.symm hz
    obtain ⟨l,hl,hlx⟩ := cov_one (fixed f) hx
    let t : E d := 1+l.smulRight (-x)
    let g : E d := f+l.smulRight x
    refine ⟨g,t,?_,update_rank _ _,improved (p:=x) ?_ hx ?_⟩
    · apply LinearMap.ext
      intro z
      simp [g,t,Module.End.mul_apply,hlx,hfx]
    · intro z hz
      rw [in_fixed]
      simp [g,hl z hz,(in_fixed f z).mp hz]
    · rw [in_fixed]
      simp [g,hfx,hlx]
  · push Not at hp
    obtain ⟨x,hy⟩ := hp
    have hx : x ∉ fixed f := by
      intro hh
      apply hy
      rwa [(in_fixed f _).mp hh]
    obtain ⟨l,hl,hlx,hly⟩ := cov_two (fixed f) hx hy
    let t : E d := 1+l.smulRight (f x-x)
    let u := f (f x)-f x
    let g : E d := f-l.smulRight ((l (f x))⁻¹ • u)
    refine ⟨g,t,?_,update_rank _ _,improved (p:=f x) ?_ hy ?_⟩
    · apply LinearMap.ext
      intro z
      have hh : l (z+l z • (f x-x))=l z*l (f x) := by
        simp [hlx]; ring
      change f (z + l z • (f x-x)) - l (z+l z • (f x-x)) • ((l (f x))⁻¹ • u) = _
      rw [hh,map_add,map_smul,map_sub,smul_smul,mul_assoc,mul_inv_cancel₀ hly,mul_one]
      abel
    · intro z hz
      rw [in_fixed]
      simp [g,hl z hz,(in_fixed f z).mp hz]
    · rw [in_fixed]
      simp [g,u,smul_smul,hly]
theorem dev_matrix {d} (M : Sq d) : dev (Matrix.toLin' M) = (M-1).rank := by
  unfold dev Matrix.rank
  rw [← Matrix.toLin'_apply',map_sub,Matrix.toLin'_one]
  rfl

theorem peel_matrix {d} (P : Sq d) (hp : P ≠ 1) :
    ∃ G T : Sq d, G*T=P ∧ (T-1).rank ≤ 1 ∧ (G-1).rank < (P-1).rank := by
  have hn : Matrix.toLin' P ≠ 1 := by
    intro he
    apply hp
    apply Matrix.toLin'.injective
    rwa [Matrix.toLin'_one]
  obtain ⟨g,t,hg,ht,hr⟩ := peel _ hn
  refine ⟨LinearMap.toMatrix' g,LinearMap.toMatrix' t,?_,?_,?_⟩
  · apply Matrix.toLin'.injective
    rw [Matrix.toLin'_mul,Matrix.toLin'_toMatrix',Matrix.toLin'_toMatrix']
    exact hg
  · rwa [← dev_matrix,Matrix.toLin'_toMatrix']
  · rwa [← dev_matrix, ← dev_matrix,Matrix.toLin'_toMatrix']

theorem rank_one_factors {d} (P : Sq d) : ∃ xs : List (Sq d),
    xs.prod=P ∧ xs.length ≤ (P-1).rank ∧ ∀ x∈xs, (x-1).rank ≤ 1 := by
  by_cases hp : P=1
  · exact ⟨[],by simp [hp],by simp,by simp⟩
  obtain ⟨G,T,hm,ht,hr⟩ := peel_matrix P hp
  obtain ⟨xs,he,hlen,hx⟩ := rank_one_factors G
  refine ⟨xs++[T],by simp [he,hm],by simp; omega,?_⟩
  intro x hh
  rcases List.mem_append.mp hh with hl|hs
  · exact hx _ hl
  · simpa only [List.mem_singleton.mp hs] using ht
termination_by (P-1).rank

theorem product_bound {d} (P Q : Sq d) :
    (P*Q-1).rank ≤ (P-1).rank+(Q-1).rank := by
  simpa using rank_product_perturbation (1 : Sq d) (P-1) Q 1

private theorem product_rank_ones {d} (xs : List (Sq d)) (h : ∀x ∈ xs, (x-1).rank ≤ 1) :
    (xs.prod-1).rank ≤ xs.length := by
  induction xs with
  | nil => simp
  | cons a xs ih =>
    rw [List.prod_cons,List.length_cons]
    have ha := h a (by simp)
    have ht := ih (fun x hx => h _ (List.mem_cons_of_mem _ hx))
    exact (product_bound ..).trans (by omega)

inductive Chain {d} : List ℕ → Sq d → Prop where
  | nil : Chain [] 1
  | cons {r rs A P} (hr : Matrix.rank (A-1) ≤ r) (ht : Chain rs P) : Chain (r::rs) (A*P)

private theorem grouped {d} (rs : List ℕ) (xs : List (Sq d)) (hx : ∀x∈xs,(x-1).rank ≤ 1)
    (hlen : xs.length ≤ rs.sum) : Chain rs xs.prod := by
  induction rs generalizing xs with
  | nil =>
    have : xs=[] := List.length_eq_zero_iff.mp (by simpa using hlen)
    subst xs
    exact Chain.nil
  | cons r rs ih =>
    have hd : (xs.drop r).length ≤ rs.sum := by
      simp only [List.length_drop, List.sum_cons] at *; omega
    have hc := ih (xs.drop r) (fun x h => hx x (List.mem_of_mem_drop h)) hd
    have ht : ((xs.take r).prod-1).rank ≤ r := (product_rank_ones _ (fun x h => hx x (List.mem_of_mem_take h))).trans
      (by simp [List.length_take])
    have hh := Chain.cons ht hc
    rwa [← List.prod_append, List.take_append_drop] at hh

/-- Both directions of the residual-model equality in Theorem 4.1.
No invertibility hypothesis, including on intermediate pivots. -/
theorem residualClass_exact {d} (rs : List ℕ) (P : Sq d) :
    Chain rs P ↔ (P-1).rank ≤ rs.sum := by
  constructor
  · intro h
    induction h with
    | nil => simp
    | cons h _ ih => exact (product_bound ..).trans (Nat.add_le_add h ih)
  · intro hr
    obtain ⟨xs,he,hl,hx⟩ := rank_one_factors P
    rw [← he]
    exact grouped rs xs hx (hl.trans hr)
end
end Recurrent.DCA.Residual
