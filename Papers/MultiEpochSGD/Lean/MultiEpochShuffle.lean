import Papers.MultiEpochSGD.Lean.MultiEpochSpectral
import Mathlib.Algebra.Field.GeomSum
import Mathlib.GroupTheory.Perm.Fin
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset
open scoped BigOperators
def avgPerm {n : ℕ} (f : Equiv.Perm (Fin n)→ℝ) := (∑ perm,f perm)/(Fintype.card (Equiv.Perm (Fin n)):ℝ)
theorem perm_marginal {n : ℕ} (i : Fin n) (f : Fin n→ℝ) :
    avgPerm (fun perm=>f (perm i))=(∑ j,f j)/(n:ℝ) := by
  have exchange (j : Fin n) : (∑ perm : Equiv.Perm (Fin n),f (perm i))=∑ perm : Equiv.Perm (Fin n),f (perm j) := by
    let h:=Equiv.mulRight (Equiv.swap i j)
    have H:=Equiv.sum_comp h (fun perm : Equiv.Perm (Fin n)=>f (perm j))
    simpa [h,Equiv.Perm.mul_apply] using H
  have H : (n:ℝ)*(∑ perm : Equiv.Perm (Fin n),f (perm i))=
      (Fintype.card (Equiv.Perm (Fin n)):ℝ)*(∑ j,f j) := calc
    _ = ∑ _j : Fin n, ∑ perm : Equiv.Perm (Fin n),f (perm i) := by simp
    _ = ∑ j : Fin n, ∑ perm : Equiv.Perm (Fin n),f (perm j) := sum_congr rfl (fun j _=>exchange j)
    _ = _ := by rw [sum_comm];simp [Equiv.sum_comp]
  unfold avgPerm
  exact (div_eq_div_iff (by exact_mod_cast Fintype.card_ne_zero : (Fintype.card (Equiv.Perm (Fin n)):ℝ)≠0)
    (by exact_mod_cast (Fin.pos i).ne' : (n:ℝ)≠0)).mpr (by linarith only [H])
theorem independent_collision {n : ℕ} (i j : Fin n) :
    avgPerm (fun perm=>avgPerm (fun σ=>if perm i=σ j then (1:ℝ) else 0))=1/(n:ℝ) := by
  have eq (perm : Equiv.Perm (Fin n)) :
      avgPerm (fun σ=>if perm i=σ j then (1:ℝ) else 0)=1/(n:ℝ) := by
    rw [perm_marginal j (fun z=>if perm i=z then (1:ℝ) else 0)];simp
  simp_rw [eq]
  unfold avgPerm;simp [Fintype.card_ne_zero]
theorem same_collision {n : ℕ} (i j : Fin n) (perm : Equiv.Perm (Fin n)) :
    (if perm i=perm j then (1:ℝ) else 0)=(if i=j then 1 else 0) := by simp

/-- For reused centered independent labels, covariance is σ² on the same row.
Averaging two slots from different independent shuffles gives σ²/n. -/
def collision (n : ℕ) (e f i j : ℕ) : ℝ := if e=f then (if i=j then 1 else 0) else 1/(n:ℝ)
def shuffleVariance (g h : ℕ→ℝ) (k n : ℕ) :=
  ∑ e∈range k,∑ f∈range k,g e*g f*(∑ i∈range n,∑ j∈range n,h i*h j*collision n e f i j)

theorem shuffle_gram (g h : ℕ→ℝ) (k n : ℕ) :
    shuffleVariance g h k n =
    (∑ e∈range k,(g e)^2)*(∑ i∈range n,(h i)^2)+
    ((∑ e∈range k,g e)^2-(∑ e∈range k,(g e)^2))*(∑ i∈range n,h i)^2/(n:ℝ) := by
  let G:=(∑ i∈range k,g i)
  let H:=(∑ i∈range n,h i)^2/(n:ℝ)
  let D:=(∑ i∈range n,(h i)^2)
  have hits (e f) : (∑ i∈range n,∑ j∈range n,h i*h j*collision n e f i j)=
      if f=e then D else H := by
    by_cases he : f=e
    · subst f;simp [collision,D,mul_ite,sq];apply sum_congr rfl;intro i hi;simp [mem_range.mp hi]
    · simp only [collision,if_neg (Ne.symm he),if_neg he,mul_one_div,←sum_div,←mul_sum,←sum_mul,H,sq]
  have terms (e f) : g e*g f*(if f=e then D else H)=g e*g f*H+
      (if f=e then (g e)^2*(D-H) else 0) := by
    split_ifs with eqf
    · subst f;ring
    · ring
  unfold shuffleVariance;simp_rw [hits,terms,sum_add_distrib]
  simp only [Finset.sum_ite_eq',Finset.sum_ite_mem,Finset.inter_self]
  simp only [←sum_mul,←mul_sum]
  dsimp only [D,H]
  ring

theorem scalar_geometric {q : ℝ} (h0 : 0 ≤ q) (h1 : q<1) (k n : ℕ) (hn : 0<n) :
    let a:=q^n
    let z:=q^(k*n)
    shuffleVariance (fun e=>(q^n)^e) (fun i=>q^i) k n =
     (1-z^2)/(1-q^2) + (2*(1-z)*(a-z)/(1+a))/((n:ℝ)*(1-q)^2) := by
  let a:=q^n
  let z:=q^(k*n)
  have hA : 0 ≤ a := pow_nonneg h0 n
  have lA : a<1 := pow_lt_one₀ h0 h1 (Nat.ne_of_gt hn)
  have hs : q^2<1 := (sq_lt_one_iff₀ h0).mpr h1
  have has : a^2<1 := (sq_lt_one_iff₀ hA).mpr lA
  have eq (x : ℝ) (hh : x<1) (r : ℕ) : (∑ i∈range r,x^i)=(1-x^r)/(1-x) := by
    rw [geom_sum_eq hh.ne];exact (neg_div_neg_eq _ _).symm.trans (by simp)
  have E (x : ℝ) (r : ℕ) : (∑ i∈range r,(x^i)^2)=∑ i∈range r,(x^2)^i := by
    apply sum_congr rfl;intro i _;rw [←pow_mul,←pow_mul,Nat.mul_comm]
  have H1 : a^k=z := by dsimp [a,z];rw [←pow_mul,Nat.mul_comm]
  have H2 : (a^2)^k=z^2 := by calc
    (a^2)^k = a^(2*k) := (pow_mul a 2 k).symm
    _ = a^(k*2) := by rw [Nat.mul_comm]
    _ = (a^k)^2 := pow_mul a k 2
    _=z^2 := by rw [H1]
  have H3 : (q^2)^n=a^2 := by dsimp [a];rw [←pow_mul,←pow_mul,Nat.mul_comm]
  dsimp only;change shuffleVariance (fun e=>a^e) (fun i=>q^i) k n=_
  rw [shuffle_gram,E,E,eq _ has,eq _ hs,eq _ lA,eq _ h1,H1,H2,H3]
  change ((1-z^2)/(1-a^2))*((1-a^2)/(1-q^2))+
    (((1-z)/(1-a))^2-(1-z^2)/(1-a^2))*((1-a)/(1-q))^2/(n:ℝ)=_
  have N : (n:ℝ)≠0 := by exact_mod_cast hn.ne'
  field_simp [N,show 1-a^2≠0 by linarith,show 1-q^2≠0 by linarith,show 1-a≠0 by linarith,show 1-q≠0 by linarith,show 1+a≠0 by linarith]
  ring

end
end Recurrent.MultiEpoch
