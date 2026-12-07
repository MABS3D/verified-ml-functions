import Papers.DeepCrossAttention.Lean.DCABudgets
import Papers.DeepCrossAttention.Lean.DCAGaussianRisk
namespace Recurrent.DCA
open scoped BigOperators Matrix
open Real
noncomputable section
/-- Spectral coordinates of a real symmetric target A-I. -/
def spectral {d} (U : Sq d) (v : Vec d) : Sq d := U * Matrix.diagonal v * U.transpose
def col {d} (U : Sq d) (i : Fin d) : Vec d := fun j => U j i
theorem frob_trace {d} (A : Sq d) : frob2 A = (A*A.transpose).trace := by
  simp [frob2, Matrix.trace, Matrix.diag, Matrix.mul_apply, sq]
theorem frob_rotate {d} (U V A : Sq d) (hu : U.transpose*U=1) (hv : V.transpose*V=1) :
    frob2 (U*A*V.transpose)=frob2 A := by
  rw [frob_trace,frob_trace,Matrix.transpose_mul,Matrix.transpose_mul,Matrix.transpose_transpose]
  rw [show (U*A*V.transpose)*(V*(A.transpose*U.transpose)) =
    U*(A*(V.transpose*V)*A.transpose)*U.transpose by noncomm_ring,
    hv,Matrix.mul_one,Matrix.trace_mul_cycle,hu,Matrix.one_mul]
theorem frob_spectral {d} (U : Sq d) (v : Vec d) (h : U.transpose*U=1) :
    frob2 (spectral U v) = ∑ i,(v i)^2 := by
  rw [spectral,frob_rotate U U _ h h]
  simp [frob2,Matrix.diagonal_apply]
theorem trace_spectral {d} (U : Sq d) (v : Vec d) (h : U.transpose*U=1) :
    (spectral U v).trace=∑ i,v i := by
  rw [spectral,Matrix.trace_mul_cycle,h,Matrix.one_mul,Matrix.trace_diagonal]
theorem col_unit {d} (U : Sq d) (i : Fin d) (hu : U.transpose*U=1) :
    dot (col U i) (col U i)=1 := by
  simpa [dot,col,Matrix.mul_apply] using congrArg (fun A : Sq d => A i i) hu
theorem col_coordinates {d} (U : Sq d) (v x : Vec d) (i : Fin d) (hu : U.transpose*U=1) :
    dot (col U i) (mv (spectral U v) x) = v i * (U.transpose.mulVec x) i := by
  change (U.transpose.mulVec ((spectral U v).mulVec x)) i = _
  rw [Matrix.mulVec_mulVec,show U.transpose*spectral U v=Matrix.diagonal v*U.transpose by
    unfold spectral;rw [← Matrix.mul_assoc,← Matrix.mul_assoc,hu,Matrix.one_mul],
    ← Matrix.mulVec_mulVec,Matrix.mulVec_diagonal]
theorem spectral_supported_rank {d} (U : Sq d) (v : Vec d) (head : Finset (Fin d)) (h : ∀ i∉head,v i=0) :
    (spectral U v).rank ≤ head.card := by
  classical
  refine (Matrix.rank_mul_le_left ..).trans ((Matrix.rank_mul_le_right ..).trans ?_)
  rw [Matrix.rank_diagonal]
  let f : {i // v i ≠ 0} → ↥head := fun i=>⟨i.val,by by_contra hn; exact i.property (h i.val hn)⟩
  have inj : Function.Injective f := by intro x y he;exact Subtype.ext (congrArg (fun z : ↥head => (z : Fin d)) he)
  simpa using Fintype.card_le_of_injective f inj
theorem spectral_scalar {d} (U : Sq d) (a : ℝ) (h : U*U.transpose=1) :
    spectral U (fun _=>a) = a • (1 : Sq d) := by
  have hh : Matrix.diagonal (fun _ : Fin d=>a) = a • (1 : Sq d) := by ext i j;simp [Matrix.diagonal_apply,Matrix.one_apply]
  rw [spectral,hh,Matrix.mul_smul,Matrix.mul_one,Matrix.smul_mul,h]
theorem spectral_add {d} (U : Sq d) (a b : Vec d) :
    spectral U (a+b)=spectral U a+spectral U b := by
  have hd : Matrix.diagonal (a+b)=Matrix.diagonal a+Matrix.diagonal b := by
    ext i j;by_cases h : i=j <;> simp [h]
  simp only [spectral,hd,Matrix.mul_add,Matrix.add_mul]
def headPart {d} (s : Finset (Fin d)) (e : Vec d) (a : ℝ) := fun i => if i∈s then e i-a else 0
def tailPart {d} (s : Finset (Fin d)) (e : Vec d) (a : ℝ) := fun i => if i∈s then 0 else e i-a
def tailAverage {d} (s : Finset (Fin d)) (e : Vec d) := (∑ i∈sᶜ,e i)/(sᶜ.card:ℝ)
theorem tail_centered {d} (s : Finset (Fin d)) (e : Vec d) (hn : 0<sᶜ.card) :
    (∑ i, tailPart s e (tailAverage s e) i) = 0 := by
  classical
  have H (i) : tailPart s e (tailAverage s e) i = if i∈sᶜ then e i-tailAverage s e else 0 := by
    by_cases h : i∈s <;> simp [tailPart,h]
  simp_rw [H]
  rw [Finset.sum_ite_mem, Finset.univ_inter,Finset.sum_sub_distrib]
  simp [tailAverage]
  field_simp [show (sᶜ.card:ℝ)≠0 by exact_mod_cast hn.ne']
  ring
/-- SVD witness of Appendix C, valid also in a rotated eigenbasis. The discarded
eigenvector j is invisible to every retained low-rank source of the constructed GRN. -/
theorem psd_construction {d} (U : Sq d) (hu : U.transpose*U=1) (hu' : U*U.transpose=1)
    (e : Vec d) (s : Finset (Fin d)) (rs : List ℕ) (hr : s.card≤rs.sum)
    (j : Fin d) (hj : j∉s) (hn : 0<sᶜ.card) (hmax : tailAverage s e ≤ e j) :
    let a := tailAverage s e
    let B := spectral U (tailPart s e a)
    let M := spectral U (headPart s e a)
    let u := col U j
    let w := fun i=> bestRadius (d+2) (e j-a)*u i
    (1+spectral U e : Sq d) - ((1+a) • (1 : Sq d)) - M = B ∧
    (∃ ys : List (Sq d), List.Forall₂ (fun r (A : Sq d) => A.rank≤r) rs ys ∧
       ∀ x, grn3 (Fin.cons (fun _=>1+a) (fun _ _=>1))
         (Fin.cons x (fun i : Fin ys.length => (ys.get i).mulVecLin x)) w =
         reluWitness (Matrix.diagonal (fun _=>1+a)) M w x) ∧
    gaussianObjective B w (d+2) = (∑ i∈sᶜ,(e i-a)^2)-(e j-a)^2/(π*((d:ℝ)+2)) := by
  dsimp only
  let a:=tailAverage s e
  let v:=headPart s e a
  let b:=tailPart s e a
  have hsum : e=(fun _=>a)+v+b := by funext i;by_cases h : i∈s <;> simp [v,b,headPart,tailPart,h]
  have hv : (spectral U v).rank≤rs.sum := (spectral_supported_rank U v s (fun i hi=>by simp [v,headPart,hi])).trans hr
  have zero : ∀ z∈(spectral U v).mulVecLin.range,dot (fun i=>bestRadius (d+2) (e j-a)*col U j i) z=0 := by
    rintro z ⟨x,rfl⟩
    change (∑ i,bestRadius (d+2) (e j-a)*col U j i*mv (spectral U v) x i)=0
    simp_rw [mul_assoc, ← Finset.mul_sum]
    change bestRadius _ _ * dot (col U j) (mv (spectral U v) x)=0
    rw [col_coordinates U _ _ _ hu]
    simp [v,headPart,hj]
  have ray : dot (col U j) (mv (spectral U b) (col U j))=e j-a := by
    rw [col_coordinates U _ _ _ hu]
    change b j * dot (col U j) (col U j)=_
    simp [col_unit U j hu,b,tailPart,hj]
  refine ⟨?_,reachable_witness _ _ _ _ hv zero,?_⟩
  · change 1+spectral U e - (1+a) • (1 : Sq d) - spectral U v=spectral U b
    rw [show spectral U e=spectral U (fun _=>a)+spectral U v+spectral U b by
      conv_lhs => rw [hsum];rw [spectral_add,spectral_add],spectral_scalar U a hu',add_smul,one_smul]
    abel
  · rw [gaussianObjective_on_ray _ _ (col_unit U j hu) _ (bestRadius_nonneg (by positivity) _)]
    change rayRisk (frob2 (spectral U b)) _ ((spectral U b).trace+dot (col U j) (mv (spectral U b) (col U j))) _=_
    rw [ray,trace_spectral U b hu,tail_centered s e hn,zero_add,rayRisk_at_best (by positivity),rayMinimum,max_eq_left (sub_nonneg.mpr hmax),frob_spectral U b hu]
    have eq (i) : (b i)^2 = if i∈sᶜ then (e i-a)^2 else 0 := by
      by_cases h : i∈s <;> simp [b,tailPart,h]
    simp only [eq, Finset.sum_ite_mem, Finset.univ_inter, a]
end
end Recurrent.DCA
