import Papers.MultiEpochSGD.Lean.MultiEpochSpectralRiskBounds
import Papers.MultiEpochSGD.Lean.MultiEpochBiasOnePass
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix MeasureTheory Finset Filter
open scoped BigOperators Topology
variable {Ω : Type*} [MeasurableSpace Ω] {d : ℕ}

def freshGrad (x u : Vec d) (z : ℝ) (i : Fin d) := x i*((x ⬝ᵥ u)-z)
def freshUpdate (x u : Vec d) (z η : ℝ) : Vec d:=fun i=>u i-η*freshGrad x u z i
theorem fresh_same (x u : Vec d) (z η : ℝ) : freshUpdate x u z η=act (sampleStep x z η) u:=by
  ext i;unfold act sampleStep
  rw [sub_mulVec,one_mulVec,smul_mulVec,outer_action]
  change u i-η*(x i*((x ⬝ᵥ u)-z))=u i-η*((x ⬝ᵥ u)*x i)+η*z*x i;ring

theorem grad_observable {x u : Ω→Vec d} {z : Ω→ℝ} (hx : ∀ i,BVar (fun o=>x o i))
    (hu : ∀ i,BVar (fun o=>u o i)) (hz : BVar z) (i) : BVar (fun o=>freshGrad (x o) (u o) (z o) i):=
  (hx i).mul ((BVar.sum fun j=>(hx j).mul (hu j)).sub hz)

structure FreshDesign (Ω : Type*) [MeasurableSpace Ω] (d : ℕ) where
  P : Measure Ω
  probability : IsProbabilityMeasure P
  x : Ω→Vec d
  z : Ω→ℝ
  eig : Vec d
  D : ℝ
  hx : ∀ i,BVar (fun o=>x o i)
  hz : BVar z
  bound : ∀ o,venergy (x o) ≤ D^2
  noise : ∀ o,|z o| ≤ 1
  cov : ∀ i j,(∫ o,x o i*x o j ∂P)=if i=j then eig i else 0
  centered : ∀ i,(∫ o,x o i*z o ∂P)=0

attribute [instance] FreshDesign.probability
namespace FreshDesign
variable (p : FreshDesign Ω d)
theorem grad_mean (u : Vec d) (i) : (∫ o,freshGrad (p.x o) u (p.z o) i ∂p.P)=p.eig i*u i :=by
  let f:=fun j o=>p.x o i*p.x o j*u j
  have B (j) : BVar (f j):=((p.hx i).mul (p.hx j)).mul (BVar.constant (u j))
  have E (o) : freshGrad (p.x o) u (p.z o) i=(∑ j,f j o)-p.x o i*p.z o:=by dsimp only [freshGrad,dotProduct,f];rw [mul_sub,mul_sum];simp only [mul_assoc]
  simp_rw [E];rw [integral_sub ((BVar.sum B).int _) (((p.hx i).mul p.hz).int _),p.centered,sub_zero,integral_finsetSum _ (fun j _=>(B j).int _)]
  simp only [f,integral_mul_const,p.cov,ite_mul,zero_mul,Finset.sum_ite_eq,mem_univ,if_true]
theorem grad_second (u : Vec d) (i) :
    (∫ o,(freshGrad (p.x o) u (p.z o) i)^2 ∂p.P) ≤ 2*p.D^4*venergy u+2*p.eig i :=by
  have B:=grad_observable p.hx (fun j=>BVar.constant (u j)) p.hz i
  have X:(∫ o,(p.x o i)^2 ∂p.P)=p.eig i:=by simpa [sq] using p.cov i i
  let c:=2*p.D^4*venergy u
  have F (o) : (freshGrad (p.x o) u (p.z o) i)^2 ≤ c+2*(p.x o i)^2:=by
    let x:=p.x o;let z:=p.z o
    have I:(x i)^2 ≤ p.D^2:=(single_le_sum (s:=univ) (f:=fun i=>(x i)^2) (fun j _=>sq_nonneg _) (mem_univ i)).trans (p.bound o)
    have D:=pow_le_pow_left₀ (abs_nonneg _) (dot_bound x u) 2
    rw [sq_abs,mul_pow,show vsize x^2=venergy x from sq_sqrt (vpos _),show vsize u^2=venergy u from sq_sqrt (vpos _)] at D
    have Q:(x ⬝ᵥ u)^2 ≤ p.D^2*venergy u:=D.trans (mul_le_mul_of_nonneg_right (p.bound _) (vpos u))
    have Z:z^2 ≤ 1:=by simpa only [sq_abs,one_pow] using pow_le_pow_left₀ (abs_nonneg _) (p.noise o) 2
    have V:=mul_le_mul I Q (sq_nonneg _) (sq_nonneg _)
    have W:=mul_le_mul_of_nonneg_left (show ((x ⬝ᵥ u)-z)^2 ≤ 2*(x ⬝ᵥ u)^2+2*z^2 by nlinarith only [sq_nonneg ((x ⬝ᵥ u)+z)]) (sq_nonneg (x i))
    change (x i*((x ⬝ᵥ u)-z))^2 ≤ 2*p.D^4*venergy u+2*(x i)^2
    nlinarith only [V,W,mul_le_mul_of_nonneg_left Z (sq_nonneg (x i))]
  have H:=integral_mono (B.square.int p.P) (((BVar.constant c).add ((BVar.constant 2).mul (p.hx i).square)).int p.P) F
  rw [integral_add (integrable_const _) (((p.hx i).square.int p.P).const_mul 2),integral_const,probReal_univ,one_smul,integral_const_mul,X] at H;exact H

theorem step_bound (u : Vec d) (η : ℝ) (i) :
    (∫ o,(freshUpdate (p.x o) u (p.z o) η i)^2 ∂p.P) ≤
    (1-2*η*p.eig i)*(u i)^2+η^2*(2*p.D^4*venergy u+2*p.eig i) :=by
  let g:=fun o=>freshGrad (p.x o) u (p.z o) i
  have G:BVar g:=grad_observable p.hx (fun j=>BVar.constant (u j)) p.hz i
  have E o : (freshUpdate (p.x o) u (p.z o) η i)^2=(u i)^2-(2*η*u i)*g o+η^2*(g o)^2:=by dsimp only [freshUpdate,g];ring
  have A:Integrable (fun o=>(u i)^2-(2*η*u i)*g o) p.P:=((BVar.constant ((u i)^2)).sub ((BVar.constant (2*η*u i)).mul G)).int p.P
  simp_rw [E];rw [integral_add A ((G.square.int p.P).const_mul (η^2)),
    integral_sub (integrable_const _) ((G.int p.P).const_mul _),integral_const,probReal_univ,one_smul,integral_const_mul,integral_const_mul]
  change _-(2*η*u i)*(∫ o,freshGrad (p.x o) u (p.z o) i ∂p.P)+η^2*_ ≤ _
  rw [p.grad_mean];linarith only [mul_le_mul_of_nonneg_left (p.grad_second u i) (sq_nonneg η)]

/-- The head is the most recently drawn independent example; this convention lets
Fubini condition on the complete parameter history before that example. -/
def run (u : Vec d) (η : ℕ→ℝ) : (n : ℕ)→(Fin n→Ω)→Vec d
  | 0,_=>u
  | t+1,o=>freshUpdate (p.x (o 0)) (run u η t (fun j=>o j.succ)) (p.z (o 0)) (η t)
def moment (u : Vec d) (η : ℕ→ℝ) (t : ℕ) (i : Fin d) := ∫ o,(p.run u η t o i)^2 ∂batchLaw p.P t
theorem run_obs (u : Vec d) (η : ℕ→ℝ) (t : ℕ) : ∀ i,BVar (fun o=>p.run u η t o i):=by
  induction t with
  | zero=>exact fun i=>BVar.constant (u i)
  | succ t ih=>
    have tail:Measurable (fun o : Fin (t+1)→Ω=>fun i : Fin t=>o i.succ):=measurable_pi_lambda _ (fun i=>measurable_pi_apply i.succ)
    have U:=fun i=>(ih i).comp tail
    exact fun i=>(U i).sub ((BVar.constant (η t)).mul (grad_observable (x:=fun o : Fin (t+1)→Ω=>p.x (o 0)) (fun j=>(p.hx j).comp (measurable_pi_apply 0)) U (p.hz.comp (measurable_pi_apply 0)) i))
theorem moment_step (u : Vec d) (η : ℕ→ℝ) (t : ℕ) (i) :
    p.moment u η (t+1) i ≤ (1-2*η t*p.eig i)*p.moment u η t i+
    (η t)^2*(2*p.D^4*(∑ j,p.moment u η t j)+2*p.eig i) :=by
  let w:=p.run u η t
  let law:=batchLaw p.P t
  let f:=fun o=>(p.run u η (t+1) o i)^2
  obtain ⟨intg,E⟩:=integrate_first p.P t (p.run_obs u η (t+1) i).square
  change (∫ o,f o ∂_) ≤ _;rw [E]
  have V (y : Fin t→Ω) : (∫ o,f (Fin.cons o y) ∂p.P) ≤
      (1-2*η t*p.eig i)*(w y i)^2+(η t)^2*(2*p.D^4*venergy (w y)+2*p.eig i):=by
    simpa only [f,run,Fin.cons_zero,Fin.cons_succ] using p.step_bound (w y) (η t) i
  have rv (j):BVar (fun o=>(w o j)^2):=(p.run_obs u η t j).square
  have en:BVar (fun o=>venergy (w o)):=BVar.sum rv
  have A:=(BVar.constant (1-2*η t*p.eig i)).mul (rv i)
  have B:=((BVar.constant (2*p.D^4)).mul en).add (BVar.constant (2*p.eig i))
  have I:=integral_mono intg ((A.add ((BVar.constant ((η t)^2)).mul B)).int law) V
  apply I.trans_eq
  rw [integral_add (A.int law) ((B.int law).const_mul _),integral_const_mul,integral_const_mul,
    integral_add ((en.int law).const_mul _) (integrable_const _),integral_const_mul,integral_const,probReal_univ,one_smul]
  unfold venergy;rw [integral_finsetSum _ (fun j _=>(rv j).int law)];rfl
end FreshDesign
end
end Recurrent.MultiEpoch
