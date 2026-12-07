import Papers.MultiEpochSGD.Lean.MultiEpochCompactProduct
import Papers.MultiEpochSGD.Lean.MultiEpochHarmonicRisk
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory ProbabilityTheory Set Finset Filter
open scoped BigOperators Topology ENNReal
variable {d : ℕ}

def signLaw:=bernoulliMeasure (1:ℝ) (-1) ⟨1/2,by constructor <;> norm_num⟩
instance : IsProbabilityMeasure signLaw:=by unfold signLaw;infer_instance
theorem sign_moments : (∫ z,clipped 1 z ∂signLaw)=0 ∧ (∫ z,(clipped 1 z)^2 ∂signLaw)=1:=by
  simp only [signLaw,integral_bernoulliMeasure,smul_eq_mul,clipped];norm_num
theorem clip_observable {r : ℝ} (rp : 0<r) : BVar (clipped r):=
  ⟨by unfold clipped;fun_prop,⟨r,clipped_abs rp⟩⟩
def compactFresh (r : Vec d) (rp : ∀ i,0<r i) (ball : ∑ i,(r i)^2 ≤ 1) : FreshDesign ((Vec d)×ℝ) d where
  P:=(productDesign r).prod signLaw
  probability:=by letI:=product_probability rp;infer_instance
  x o:=clipRow r o.1
  z o:=clipped 1 o.2
  eig i:=(r i)^2/5
  D:=1
  hx i:=(clip_observable (rp i)).comp ((measurable_pi_apply i).comp measurable_fst)
  hz:=(clip_observable zero_lt_one).comp measurable_snd
  bound o:=by
    simp only [one_pow];apply le_trans _ ball
    exact sum_le_sum fun i _=>by simpa only [sq_abs,clipRow] using pow_le_pow_left₀ (abs_nonneg _) (clipped_abs (rp i) (o.1 i)) 2
  noise o:=clipped_abs zero_lt_one _
  cov i j:=by
    letI:=product_probability rp
    have H:=integral_fun_fst (μ:=productDesign r) (ν:=signLaw) (fun x=>clipRow r x i*clipRow r x j)
    simpa only [probReal_univ,one_smul,clip_cov rp] using H
  centered i:=by
    haveI:=product_probability rp
    rw [integral_prod_mul (f:=fun x=>clipRow r x i) (g:=clipped 1),sign_moments.1,mul_zero]

theorem compact_law {r : Vec d} (rp : ∀ i,0<r i) (ball : ∑ i,(r i)^2 ≤ 1) :
    let p:=compactFresh r rp ball
    p.P.map p.x=volume.withDensity (fun x=>ENNReal.ofReal (productDensity r x)) ∧
    (∫ o,p.z o ∂p.P)=0 ∧ (∫ o,(p.z o)^2 ∂p.P)=1 :=by
  letI:=product_probability rp
  have E:MeasurePreserving Prod.fst ((productDesign r).prod signLaw) (productDesign r):=measurePreserving_fst ..
  have H:(fun o : Vec d×ℝ=>clipRow r o.1)=ᵐ[(productDesign r).prod signLaw] Prod.fst:=E.quasiMeasurePreserving.ae (clip_ae rp)
  constructor
  · exact (Measure.map_congr H).trans E.map_eq
  · constructor
    · change (∫ o,clipped 1 o.2 ∂(productDesign r).prod signLaw)=0
      rw [integral_fun_snd (clipped 1),probReal_univ,one_smul,sign_moments.1]
    · change (∫ o,(clipped 1 o.2)^2 ∂(productDesign r).prod signLaw)=1
      rw [integral_fun_snd (fun z=>(clipped 1 z)^2),probReal_univ,one_smul,sign_moments.2]

theorem compact_independent {r : Vec d} (rp : ∀ i,0<r i) (ball : ∑ i,(r i)^2 ≤ 1) :
    let p:=compactFresh r rp ball
    IndepFun p.x p.z p.P :=by
  letI:=product_probability rp
  exact indepFun_prod (measurable_pi_lambda _ fun i=>(clip_observable (rp i)).meas.comp (measurable_pi_apply i))
    (clip_observable zero_lt_one).meas

def slowEig (m : ℕ) := 1/(10*(m+1:ℝ))
def exampleEig (m : ℕ) (i : Fin (m+1)) := if i=0 then (m+1:ℝ)*slowEig m else slowEig m
def exampleRadii (m : ℕ) (i : Fin (m+1)) := sqrt (5*exampleEig m i)
theorem slowEig_pos (m : ℕ) : 0<slowEig m:=by unfold slowEig;positivity
theorem example_pos (m : ℕ) (i : Fin (m+1)) : 0<exampleEig m i:=by unfold exampleEig;split_ifs <;> positivity [slowEig_pos m]
theorem example_radii_pos (m : ℕ) (i : Fin (m+1)) : 0<exampleRadii m i:=sqrt_pos.mpr (mul_pos (by norm_num) (example_pos m i))
theorem example_ball (m : ℕ) : ∑ i,(exampleRadii m i)^2 ≤ 1:=by
  have E (i) : exampleEig m i=slowEig m+(if i=0 then (m:ℝ)*slowEig m else 0):=by unfold exampleEig;split_ifs <;> ring
  simp_rw [exampleRadii,fun i=>sq_sqrt (mul_nonneg (by norm_num : (0:ℝ) ≤ 5) (example_pos m i).le),←mul_sum,E,sum_add_distrib]
  simp
  unfold slowEig
  have P:0<(m:ℝ)+1:=by positivity
  field_simp [P.ne'];linarith
def harmonicExample (m : ℕ) := compactFresh (exampleRadii m) (example_radii_pos m) (example_ball m)
theorem example_eig (m : ℕ) (i : Fin (m+1)) : (harmonicExample m).eig i=exampleEig m i:=by
  change (sqrt (5*exampleEig m i))^2/5=_
  rw [sq_sqrt (mul_nonneg (by norm_num) (example_pos m i).le)];ring

theorem example_extremes {m : ℕ} (hm : 0<m) :
    IsLeast (Set.range (harmonicExample m).eig) (slowEig m) ∧
    IsGreatest (Set.range (harmonicExample m).eig) ((m+1:ℝ)*slowEig m) ∧
    (m+1:ℝ)*slowEig m/slowEig m=(m+1:ℝ) :=by
  let j:Fin (m+1):=⟨1,by omega⟩
  have ne:j≠0:=by intro h;have q:=congrArg Fin.val h;change 1=0 at q;omega
  have L:slowEig m ≤ (m+1:ℝ)*slowEig m:=by nlinarith only [mul_nonneg (Nat.cast_nonneg m (α:=ℝ)) (slowEig_pos m).le]
  refine ⟨⟨⟨j,by rw [example_eig,exampleEig,if_neg ne]⟩,?_⟩,⟨⟨0,by rw [example_eig,exampleEig,if_pos rfl]⟩,?_⟩,?_⟩
  · rintro _ ⟨i,rfl⟩;rw [example_eig,exampleEig];split_ifs <;> first | exact L | exact le_rfl
  · rintro _ ⟨i,rfl⟩;rw [example_eig,exampleEig];split_ifs <;> first | exact L | exact le_rfl
  · exact mul_div_cancel_right₀ _ (slowEig_pos m).ne'

/-- Each fixed example uses a single harmonic schedule for every horizon.
Here d=κ=m+1, the design has a bounded continuous density on the unit ball,
and the independent label noise takes ±1 with equal probability. -/
theorem no_uniform_polynomial_lower (C : ℝ) (cp : 0<C) :
    ∃ m : ℕ,0<m ∧ ∀ᶠ t : ℕ in atTop,
      (t:ℝ)*(harmonicExample m).finalRisk 0 (FreshDesign.harmonic (slowEig m) (1/slowEig m)) t <
        C*(m+1:ℝ)*(m+1:ℝ) :=by
  obtain ⟨m,hm⟩:=exists_nat_gt (max (7/C) 1)
  have mp:0<m:=by exact_mod_cast (zero_lt_one.trans ((le_max_right ..).trans_lt hm) : (0:ℝ)<m)
  have cm:7<C*(m:ℝ):=by have H:7/C<(m:ℝ):=(le_max_left ..).trans_lt hm;rw [div_lt_iff₀ cp] at H;linarith
  let p:=harmonicExample m
  have E (i) : p.eig i=if i=0 then (m+1:ℝ)*slowEig m else slowEig m:=example_eig m i
  have A:=FreshDesign.dimension_obstruction m mp 0 p (slowEig m) (slowEig_pos m) (by change 0<(1:ℝ)^2;norm_num) E
  refine ⟨m,mp,?_⟩;filter_upwards [A] with t H
  change (t:ℝ)*p.finalRisk 0 (FreshDesign.harmonic (slowEig m) (1/slowEig m)) t<_
  change (t:ℝ)*p.finalRisk 0 (FreshDesign.harmonic (slowEig m) ((1:ℝ)^2/slowEig m)) t ≤ _ at H;rw [one_pow] at H
  apply H.trans_lt
  nlinarith only [cm,mul_lt_mul_of_pos_right cm (show 0<(m:ℝ)+1 by positivity),cp,Nat.cast_nonneg m (α:=ℝ)]

end
end Recurrent.MultiEpoch
