import Papers.DeepCrossAttention.Lean.DCARisk
import Papers.DeepCrossAttention.Lean.DCAReachable
import Papers.DataFiltering.Lean.FilteringTheory

namespace Recurrent.DCA
noncomputable section
open scoped BigOperators
open Real

/-- Lemma C.1, C.3 and C.4. Use s=d for the scalar gates and s=1 for the diagonal gates. -/
theorem budget_v12 {s r m t : ℝ} (hs : 0<s) (ht : 1≤t) (hm : t≤m)
    (eq : 4*s*(r-m)=t*(t-1)) : 0≤r-m ∧ r-m≤(√(s+r)-√s)^2 := by
  have loss : 0≤r-m := by nlinarith [mul_nonneg (by linarith : 0≤t) (by linarith : 0≤t-1)]
  have hr : 0≤r := by linarith
  have v : t*(t-1)≤m^2 := by nlinarith [mul_nonneg (sub_nonneg.mpr hm) (by linarith : 0≤m+t)]
  have ha := Real.sq_sqrt (by linarith : 0≤s+r)
  have hb := Real.sq_sqrt hs.le
  have sq : (2*√(s+r)*√s)^2 ≤ (m+2*s)^2 := by
    calc _ = 4*(s+r)*s := by rw [mul_pow,mul_pow,ha,hb];ring
         _ ≤ _ := by nlinarith
  have hl : 2*√(s+r)*√s ≤ m+2*s := le_of_pow_le_pow_left₀ (by decide : (2:ℕ)≠0) (by linarith) sq
  exact ⟨loss, by nlinarith⟩

/-- C.5 with C.13 as the budget equation. It does not require the v3 class inclusion. -/
theorem budget_v3 {r m t : ℝ} (ht : 1≤t) (hm : t≤m) (eq : 4*(r-m)=t*(t+1)) :
    0≤r-m ∧ r-m≤(√(8/5+r)-1)^2 := by
  have loss : 0≤r-m := by nlinarith [mul_nonneg (by linarith : 0≤t) (by linarith : 0≤t+1)]
  have hr : 0≤r := by linarith
  have h := Real.sq_sqrt (by linarith : 0≤8/5+r)
  have sq : (2*√(8/5+r))^2 ≤ (m+13/5)^2 := by
    nlinarith [mul_nonneg (sub_nonneg.mpr hm) (by linarith : 0≤m+t)]
  have hl : 2*√(8/5+r) ≤ m+13/5 := le_of_pow_le_pow_left₀ (by decide : (2:ℕ)≠0) (by linarith) sq
  exact ⟨loss,by nlinarith⟩

/-- Scalar offset on the spectral tail. The discarded rank-J part is counted exactly. -/
theorem spectral_gain {ι : Type*} [DecidableEq ι] (tail drop : Finset ι) (eig : ι → ℝ)
    (sub : drop ⊆ tail) (hn : 0<tail.card) {lo hi : ℝ} (hlo : 0≤lo)
    (hmin : ∀ i∈tail,lo≤eig i) (hmax : ∀ i∈drop,eig i≤hi) :
    let n : ℝ := tail.card
    let j : ℝ := drop.card
    let avg := (∑ i∈tail,eig i)/n
    n*lo^2-j*hi^2 ≤ (∑ i∈tail\drop,(eig i)^2) - ∑ i∈tail,(eig i-avg)^2 := by
  dsimp only
  let n : ℝ := tail.card
  let a := (∑ i∈tail,eig i)/n
  have np : 0<n := by dsimp [n]; exact_mod_cast hn
  have sum : ∑ i∈tail,eig i = n*a := by dsimp [a];field_simp
  have bound : n*lo≤∑ i∈tail,eig i := by
    simpa [n] using (Finset.sum_le_sum (s:=tail) hmin)
  have low : lo≤a := by rw [sum] at bound;exact le_of_mul_le_mul_left bound np
  have high : ∑ i∈drop,(eig i)^2 ≤ (drop.card:ℝ)*hi^2 := by
    simpa using Finset.sum_le_sum (s:=drop) (fun i h=>sq_le_sq' (by linarith [hmin i (sub h),hmax i h]) (hmax i h))
  have split := Finset.sum_sdiff sub (f:=fun i=>(eig i)^2)
  have center : (∑ i∈tail,(eig i-a)^2) = (∑ i∈tail,(eig i)^2)-n*a^2 := by
    simp_rw [show ∀ z : ℝ,(z-a)^2=z^2-2*a*z+a^2 by intro z;ring]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib,← Finset.mul_sum,sum]
    simp [n];ring
  change n*lo^2-_ ≤ _-∑ i∈tail,(eig i-a)^2
  rw [center]
  linarith [mul_le_mul_of_nonneg_left (sq_le_sq' (by linarith) low) np.le]

/-- At fixed original rank, a loss of at most L units of rank gives Theorem 4.3(ii)
for v1/v2 and its weak version on the boundary. -/
theorem gain_budget {d r m lo hi loss g : ℝ} (hlo : 0≤lo) (hlh : lo≤hi)
    (hc : r-m≤loss) (hg : (d-m)*lo^2-(r-m)*hi^2≤g) :
    (d-r)*lo^2-loss*(hi^2-lo^2)≤g := by
  have h := mul_nonneg (sub_nonneg.mpr hc) (sub_nonneg.mpr (sq_le_sq' (by linarith) hlh))
  nlinarith

/-- Solving the budget condition with q = sqrt(s+r) - sqrt(s).
For s=d this gives (4.1), and for s=1 it gives (4.2). -/
theorem threshold_quad {κ d s q : ℝ} (hk : 0≤κ) (hd : 0≤d) (hs : 0≤s) (hq : 0≤q) :
    q^2+2*κ^2*√s*q≤d*κ^2 ↔ q≤κ*(√(d+κ^2*s)-κ*√s) := by
  have hsq : (κ*√(d+κ^2*s))^2 = κ^2*(d+κ^2*s) := by rw [mul_pow,Real.sq_sqrt (by positivity)]
  have hs2 := Real.sq_sqrt hs
  have hA : 0≤q+κ^2*√s := by positivity
  have hB : 0≤κ*√(d+κ^2*s) := by positivity
  have hmul : (κ^2*√s)^2=κ^4*s := by rw [mul_pow,hs2];ring
  constructor
  · intro h
    have H : (q+κ^2*√s)^2 ≤ (κ*√(d+κ^2*s))^2 := by nlinarith only [h,hmul,hsq]
    have := le_of_pow_le_pow_left₀ (by decide : (2:ℕ)≠0) hB H
    linarith
  · intro h
    have he : q+κ^2*√s≤κ*√(d+κ^2*s) := by linarith
    have H := sq_le_sq' (by linarith : -(κ*√(d+κ^2*s))≤q+κ^2*√s) he
    nlinarith only [H,hmul,hsq]

theorem rank_threshold {κ r d m : ℝ} (hk : 0<κ) (h1 : κ<1) :
    (r-d*κ^2)/(1-κ^2) ≤ m ↔ r-m≤(d-m)*κ^2 := by
  rw [div_le_iff₀ (by nlinarith [mul_pos (sub_pos.mpr h1) (by linarith : 0<1+κ)] : 0<1-κ^2)]
  constructor <;> intro H <;> linarith

/-- Corrected nonlinear improvement. In the PSD tail w can be chosen in the
top remaining eigenvector, orthogonal to the range of the retained update.
The normalized mean t is at least 1/n because the largest tail value is included. -/
theorem normalized_v3_gain {κ t ξ : ℝ} (hκ : 0≤κ) (ht : κ≤t) (hξ : 0≤ξ)
    (hn : 2*ξ≤t) : κ^2+ξ*(1-κ)^2 ≤ t^2+ξ*(1-t)^2 := by
  have h : 0≤(t+κ)*(1+ξ)-2*ξ := by nlinarith [mul_nonneg (by linarith : 0≤t+κ) hξ]
  nlinarith [mul_nonneg (sub_nonneg.mpr ht) h]
theorem v3_eta_sufficient {κ t ξ ξ0 j n : ℝ} (hκ : 0≤κ) (ht : κ≤t)
    (hξ : 0≤ξ0) (hξ0 : ξ0≤ξ) (hn : 0<n) (hx : 2*ξ≤t)
    (h : j/n≤κ^2+ξ0*(1-κ)^2) :
    j≤n*t^2+n*ξ*(1-t)^2 := by
  have q := normalized_v3_gain hκ ht (hξ.trans hξ0) hx
  have p := mul_le_mul_of_nonneg_right hξ0 (sq_nonneg (1-κ))
  have a : j/n ≤ t^2+ξ*(1-t)^2 := by linarith
  have := (div_le_iff₀ hn).mp a
  linarith
/-- Corrected counterpart to 4.3(ii), v3. n=d-m, j=r-m, c=1/(π(d+2)).
The sign of j-c/2 is required when replacing the top tail eigenvalue by
the global maximum. For positive integral rank loss it holds automatically. -/
theorem v3_gain_bound {n j c lo hi a σ cost gain : ℝ} (hc : 0≤c) (hn : c≤n)
    (hj : c/2≤j) (hl : 0≤lo) (ha : lo≤a) (hs : 0≤σ) (hh : σ≤hi)
    (hcost : cost≤j*σ^2) (hg : n*a^2+c*(σ-a)^2-cost≤gain) :
    (n-c)*lo^2-(j-c/2)*hi^2≤gain := by
  have H := mul_nonneg hc (sq_nonneg (σ-2*a))
  have L := mul_le_mul_of_nonneg_left (sq_le_sq' (by linarith) ha) (sub_nonneg.mpr hn)
  have R := mul_le_mul_of_nonneg_left (sq_le_sq' (by linarith) hh) (sub_nonneg.mpr hj)
  nlinarith only [H,L,R,hcost,hg]

theorem v3_gain_budget {d r m c lo hi loss gain : ℝ} (hl : 0≤lo) (hh : lo≤hi)
    (hj : r-m≤loss) (hg : (d-m-c)*lo^2-(r-m-c/2)*hi^2≤gain) :
    (d-r-c)*lo^2+c/2*hi^2-loss*(hi^2-lo^2)≤gain := by
  have H := mul_nonneg (sub_nonneg.mpr hj) (sub_nonneg.mpr (sq_le_sq' (by linarith) hh))
  nlinarith only [H,hg]

/-- Recover the rank/size test from q. For v3 shift=3/5 and s=1;
using d in place of d+shift gives a conservative sufficient threshold. -/
theorem size_sufficient {κ d s shift q r m : ℝ} (hk : 0≤κ) (h1 : κ≤1)
    (hd : 0≤d) (hs : 0≤s) (hz : 0≤shift) (hq : 0≤q)
    (hr : r=q^2+2*√s*q-shift) (hm : r-m≤q^2)
    (h : q≤κ*(√(d+κ^2*s)-κ*√s)) : r-m≤(d-m)*κ^2 := by
  have H := (threshold_quad hk hd hs hq).mpr h
  have L := mul_nonneg (sub_nonneg.mpr hm) (by nlinarith [mul_nonneg (sub_nonneg.mpr h1) (by linarith : 0≤1+κ)] : 0≤1-κ^2)
  have S := mul_nonneg hz (sq_nonneg κ)
  nlinarith only [H,L,S,congrArg (fun u : ℝ=>u*κ^2) hr]
end
end Recurrent.DCA
