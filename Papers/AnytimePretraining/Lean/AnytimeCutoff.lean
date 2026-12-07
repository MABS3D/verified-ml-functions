import Papers.AnytimePretraining.Lean.AnytimeCovarianceUpdate
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
namespace Recurrent.Anytime
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

/-- N-based boundary in Theorem 1 at gamma=1/4, expressed as the product of initial step and eigenvalue. -/
def cutScale (n : ℕ) := log n / (n:ℝ)^(3/4:ℝ)

theorem one_sub_lower {u : ℝ} (h : 0 ≤ u) (hh : u ≤ 1/2) : exp (-2*u) ≤ 1-u := by
  have p : 0<1-u:=by linarith
  have L:=one_sub_inv_le_log_of_pos p
  have g : -2*u ≤ 1-(1-u)⁻¹ := by
    rw [←one_div,le_sub_iff_add_le',←le_sub_iff_add_le,div_le_iff₀ p]
    nlinarith only [mul_nonneg h (show 0 ≤ 1-2*u by linarith)]
  exact (exp_le_exp.mpr (g.trans L)).trans_eq (exp_log p)

theorem impulse_lower (u : ℕ→ℝ) (h : ∀ i,0 ≤ u i ∧ u i ≤ 1/2) (t : ℕ) :
    exp (-2*∑ i∈range t,u i) ≤ impulse (fun i=>1-u i) 0 t := by
  induction t with
  | zero => simp [impulse]
  | succ t ih =>
    rw [sum_range_succ,mul_add,exp_add,impulse_step,if_neg (by omega : 0≠t+1),add_zero]
    exact mul_le_mul ih (one_sub_lower (h t).1 (h t).2) (exp_nonneg _) ((exp_pos _).le.trans ih)

theorem cutoff_mean_lower {s : ℕ} (hs : 0<s) (hsmall : cutScale (32*s) ≤ 1/2) :
    ((32*s:ℕ):ℝ)^(-(1/3):ℝ)/32 ≤
      massMean (decay (cutScale (32*s)) (powerRate 1 (1/4))) s (32*s) 0 := by
  let n:=32*s
  let z:=cutScale n
  let u:=fun j=>z*powerRate 1 (1/4) j
  let a:=decay z (powerRate 1 (1/4))
  have sp : (0:ℝ)<s:=by exact_mod_cast hs
  have nl : 1<n:=by dsimp [n];omega
  have np:(0:ℝ)<n:=by exact_mod_cast (show 0<n by omega)
  have lg:=log_pos (by exact_mod_cast nl : (1:ℝ)<n)
  have zp:0 ≤ z:=div_nonneg lg.le (rpow_nonneg np.le _)
  have ub (j):0 ≤ u j ∧ u j ≤ 1/2:=by
    have H:=rate_anti (τ:=1) zero_le_one (by norm_num : (0:ℝ) ≤ 1/4) (Nat.zero_le j)
    have H' : powerRate 1 (1/4) j ≤ 1:=by simpa [powerRate] using H
    exact ⟨mul_nonneg zp (by unfold powerRate;positivity),(mul_le_mul_of_nonneg_left H' zp).trans (by simpa [z,n] using hsmall)⟩
  have h16 : (16:ℝ)^(3/4:ℝ)=8 := by
    rw [show (16:ℝ)=(2:ℝ)^(4:ℝ) by norm_num,←rpow_mul (by norm_num),show (4:ℝ)*(3/4)=3 by norm_num];norm_num
  have pn : (n:ℝ)^(3/4:ℝ)=8*((2*s:ℕ):ℝ)^(3/4:ℝ) := by
    rw [show (n:ℝ)=16*((2*s:ℕ):ℝ) by dsimp [n];push_cast;ring,mul_rpow (by norm_num) (by positivity),h16]
  have area (t) (ht : t ≤ 2*s) : (∑ j∈range t,u j) ≤ log n / 6 := by
    have sum:=power_sum (q:=1/4) (by norm_num) (by norm_num) (show 0<2*s by omega)
    norm_num [powerConst] at sum
    have sum' : (∑ j∈range (2*s),((j+1:ℕ):ℝ)^(-(1/4):ℝ)) ≤ 4/3*((2*s:ℕ):ℝ)^(3/4:ℝ) := by
      simpa only [Nat.cast_add,Nat.cast_mul,Nat.cast_one,Nat.cast_ofNat] using sum
    have major:=sum_le_sum_of_subset_of_nonneg (f:=fun j=>((j+1:ℕ):ℝ)^(-(1/4):ℝ)) (range_mono ht)
      (fun j _ _=>rpow_nonneg (Nat.cast_nonneg _) _)
    change (∑ j∈range t,z*powerRate 1 (1/4) j) ≤ _
    simp only [powerRate,one_mul,←mul_sum]
    refine (mul_le_mul_of_nonneg_left (major.trans sum') zp).trans ?_
    dsimp only [z,cutScale];rw [pn]
    have pp:=rpow_pos_of_pos (show (0:ℝ)<((2*s:ℕ):ℝ) by positivity) (3/4:ℝ)
    apply le_of_eq;field_simp [pp.ne'];ring
  have lo (t) (ht : t∈Ico s (2*s)) : (n:ℝ)^(-(1/3):ℝ) ≤ impulse a 0 t := by
    have H:=impulse_lower u ub t
    change _ ≤ impulse (fun j=>1-u j) 0 t
    refine le_trans ?_ H
    rw [rpow_def_of_pos np,exp_le_exp]
    linarith [area t (mem_Ico.mp ht).2.le]
  have part:=sum_le_sum (s:=Ico s (2*s)) (fun t ht=>lo t ht)
  have whole:=sum_le_sum_of_subset_of_nonneg (s:=Ico s (2*s)) (t:=Ico s (s+n)) (f:=fun t=>impulse a 0 t)
    (fun t ht=>mem_Ico.mpr ⟨(mem_Ico.mp ht).1,by have z':=(mem_Ico.mp ht).2;dsimp [n];omega⟩)
    (fun t _ _=>(impulse_bounds a (fun j=>⟨by change 0 ≤ 1-u j;linarith [(ub j).2],by change 1-u j ≤ 1;linarith [(ub j).1]⟩) 0 t).1)
  simp only [sum_const,Nat.card_Ico,nsmul_eq_mul,show 2*s-s=s by omega] at part
  change _ ≤ windowMass a s n 0/(n:ℝ)
  rw [le_div_iff₀ np]
  have val:=part.trans whole
  calc _ = (s:ℝ)*(n:ℝ)^(-(1/3):ℝ) := by dsimp [n];push_cast;ring
       _ ≤ _ := val

/-- With s=N/32, no constant multiplying 1/N controls even the squared deterministic mean
response uniformly in the covariance at the head boundary of the printed theorem. -/
theorem no_uniform_head_bias (C : ℝ) :
    ∀ᶠ s : ℕ in atTop, let n:=32*s
      headTest (cutScale n) 1 (1/4) n ∧ cutScale n ≤ 1/2 ∧
      C/(n:ℝ) < (massMean (decay (cutScale n) (powerRate 1 (1/4))) s n 0)^2 := by
  have tend : Tendsto (fun s : ℕ=>((32*s:ℕ):ℝ)) atTop atTop :=
    tendsto_natCast_atTop_atTop.comp (tendsto_atTop_mono (fun i=>(show i ≤ 32*i by omega)) tendsto_id)
  have sm:=((isLittleO_log_rpow_atTop (by norm_num : (0:ℝ)<3/4)).tendsto_div_nhds_zero.comp tend)
  have big: Tendsto (fun s : ℕ=>((32*s:ℕ):ℝ)^(1/3:ℝ)) atTop atTop := (tendsto_rpow_atTop (by norm_num)).comp tend
  filter_upwards [eventually_gt_atTop 0,sm.eventually_lt_const (by norm_num : (0:ℝ)<1/2),big.eventually_gt_atTop (1024*C)] with s hs hsmall hbig
  let n:=32*s
  have np:(0:ℝ)<n:=by dsimp [n];positivity
  have small : cutScale n ≤ 1/2:=hsmall.le
  have head : headTest (cutScale n) 1 (1/4) n:=by
    unfold headTest cutScale;norm_num;rw [div_mul_cancel₀ _ (rpow_pos_of_pos np _).ne']
  refine ⟨head,small,?_⟩
  have L:=cutoff_mean_lower hs small
  have pos : 0 ≤ (n:ℝ)^(-(1/3):ℝ)/32:=by positivity
  have sq:=sq_le_sq' (by linarith : -massMean (decay (cutScale n) (powerRate 1 (1/4))) s n 0 ≤ (n:ℝ)^(-(1/3):ℝ)/32) L
  refine lt_of_lt_of_le ?_ sq
  apply (div_lt_iff₀ np).mpr
  have eq : ((n:ℝ)^(-(1/3):ℝ)/32)^2*(n:ℝ)=(n:ℝ)^(1/3:ℝ)/1024 := by
    have e: (n:ℝ)^(1/3:ℝ)=(n:ℝ)^(-(1/3:ℝ)*(2:ℕ))*(n:ℝ) := by
      rw [show (1/3:ℝ)=-(1/3:ℝ)*(2:ℕ)+1 by norm_num,rpow_add np,rpow_one];norm_num
    rw [div_pow,←rpow_mul_natCast np.le,e];ring
  rw [eq];change 1024*C < (n:ℝ)^(1/3:ℝ) at hbig;linarith
end
end Recurrent.Anytime
