import Papers.MultiEpochSGD.Lean.MultiEpochActualLimit
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology
variable {d : ℕ}

theorem cayley_subadd {a b : ℝ} (a0 : 0 ≤ a) (a1 : a ≤ 1) (b0 : 0 ≤ b) (b1 : b ≤ 1) :
    (1-a*b)/(1+a*b) ≤ (1-a)/(1+a)+(1-b)/(1+b) := by
  have E:(1-a)/(1+a)+(1-b)/(1+b)-(1-a*b)/(1+a*b)=
      (1-a)*(1-b)*(1-a*b)/((1+a)*(1+b)*(1+a*b)):=by
    field_simp [show 1+a≠0 by positivity,show 1+b≠0 by positivity,show 1+a*b≠0 by positivity];ring
  have p1:=sub_nonneg.mpr a1;have p2:=sub_nonneg.mpr b1
  have p3:=sub_nonneg.mpr (mul_le_one₀ a1 b0 b1)
  exact sub_nonneg.mp (E.symm ▸ (by positivity : 0 ≤ (1-a)*(1-b)*(1-a*b)/((1+a)*(1+b)*(1+a*b))))

theorem cayley_pow {q : ℝ} (q0 : 0 ≤ q) (q1 : q ≤ 1) (n : ℕ) :
    (1-q^n)/(1+q^n) ≤ n*((1-q)/(1+q)) := by
  induction n with
  | zero=>simp
  | succ n ih=>
    rw [pow_succ];apply (cayley_subadd (pow_nonneg q0 n) (pow_le_one₀ q0 q1) q0 q1).trans
    push_cast;linarith only [ih]

theorem variance_floor_each {l η v : ℝ} (hl : 0 ≤ l) (he : 0 ≤ η) (hv : 0 ≤ v) (stable : η*l ≤ 1)
    (k n : ℕ) (hn : 0<n) :
    v/(2*n)*(1-(1-η*l)^(k*n))^2 ≤ crossEach l v η k n+withinEach l v η k n := by
  let q:=1-η*l
  let a:=q^n;let b:=q^(k*n)
  have q0:0 ≤ q:=sub_nonneg.mpr stable
  have q1:q ≤ 1:=sub_le_self _ (mul_nonneg he hl)
  have a0:0 ≤ a:=pow_nonneg q0 _
  have b0:0 ≤ b:=pow_nonneg q0 _
  have b1:b ≤ 1:=pow_le_one₀ q0 q1
  have np:0<(n:ℝ):=by exact_mod_cast hn
  have E:crossEach l v η k n+withinEach l v η k n-v/(2*n)*(1-b)^2=
    v/(2*n)*(1-b)*(1+b)*(n*((1-q)/(1+q))-(1-a)/(1+a)):=by
    unfold crossEach withinEach
    rw [show 2*k*n=(k*n)*2 by ring,pow_mul]
    change v/n*(1-b)*(a-b)/(1+a)+η*v/2*l*(1-b^2)/(2-η*l)-v/(2*n)*(1-b)^2=_
    rw [show 2-η*l=1+q by dsimp only [q];ring,show 1-q=η*l by dsimp only [q];ring]
    field_simp [np.ne',show 1+q≠0 by positivity,show 1+a≠0 by positivity];ring
  have d0:0 ≤ (n:ℝ)*((1-q)/(1+q))-(1-a)/(1+a):=sub_nonneg.mpr (cayley_pow q0 q1 n)
  have e0:0 ≤ 1-b:=sub_nonneg.mpr b1
  apply sub_nonneg.mp;rw [show (1-η*l)^(k*n)=b by rfl,E];positivity

theorem variance_floor (lam : Vec d) {η v : ℝ} (hl : ∀ i,0 ≤ lam i) (he : 0 ≤ η) (hv : 0 ≤ v)
    (stable : ∀ i,η*lam i ≤ 1) (k n : ℕ) (hn : 0<n) :
    v/(2*n)*(∑ i,(1-(1-η*lam i)^(k*n))^2) ≤ paperVariance lam η v k n := by
  rw [mul_sum];exact sum_le_sum (fun i _=>variance_floor_each (hl i) he hv (stable i) k n hn)

theorem variance_trace_floor (lam : Vec d) (μ η v : ℝ) (hm : 0 ≤ μ) (hl : ∀ i,μ ≤ lam i) (he : 0 ≤ η)
    (hv : 0 ≤ v) (stable : ∀ i,η*lam i ≤ 1) (k n : ℕ) (hk : 0<k) :
    η*v/4*(∑ i,lam i)*(1-exp (-2*μ*η*(k*n:ℕ))) ≤ paperVariance lam η v k n := by
  let t:=1-exp (-2*μ*η*(k*n:ℕ))
  have ev (i) : (1-η*lam i)^(2*k*n) ≤ exp (-2*μ*η*(k*n:ℕ)):=by
    apply (step_exp (stable i) (2*k*n)).trans;apply exp_le_exp.mpr
    push_cast;nlinarith only [mul_le_mul_of_nonneg_right (hl i) (show 0 ≤ η*k*n by positivity)]
  have tp:0 ≤ t:=sub_nonneg.mpr (exp_le_one_iff.mpr (by nlinarith only [mul_nonneg (mul_nonneg hm he) (Nat.cast_nonneg (k*n) (α:=ℝ))]))
  have each (i) : η*v/4*lam i*t ≤ crossEach (lam i) v η k n+withinEach (lam i) v η k n:=by
    have li:=hm.trans (hl i)
    apply le_trans _ (le_add_of_nonneg_left (cross_pos li he hv (stable i) k n hk))
    have den:0<2-η*lam i:=by linarith [stable i]
    unfold withinEach;rw [le_div_iff₀ den]
    have X:=mul_le_mul_of_nonneg_left (sub_le_sub_left (ev i) 1) (show 0 ≤ η*v/2*lam i by positivity)
    dsimp only [t] at X ⊢
    nlinarith only [X,mul_nonneg (show 0 ≤ η*v/4*lam i*t by positivity) (mul_nonneg he li)]
  have H:=sum_le_sum (s:=univ) (fun i _=>each i)
  change η*v/4*(∑ i,lam i)*t ≤ ∑ i,(crossEach (lam i) v η k n+withinEach (lam i) v η k n)
  simpa only [←sum_mul,←mul_sum] using H
end
end Recurrent.MultiEpoch
