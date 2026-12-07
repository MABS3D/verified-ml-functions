import Papers.MultiEpochSGD.Lean.MultiEpochSpectralRiskBounds
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

theorem harmonic_barrier {h a b B : ℝ} (hp : 0<h) (bp : 0 ≤ B) (budget : b ≤ (a-1)*B) :
    (1-a/h)*(B/h)+b/h^2 ≤ B/(h+1) :=by
  calc _ ≤ (1-a/h)*(B/h)+((a-1)*B)/h^2 :=add_le_add le_rfl (div_le_div_of_nonneg_right budget (sq_nonneg h))
       _ = B/h-B/h^2 :=by ring
       _ ≤ B/(h+1) :=by
         have H:0<h+1:=by linarith
         field_simp [hp.ne',H.ne'];nlinarith only [bp]
theorem harmonic_transient {h a C : ℝ} (hp : 0<h) (a2 : 2 ≤ a) (cp : 0 ≤ C) :
    (1-a/h)*(C/h^2) ≤ C/(h+1)^2 :=by
  have H:0<h+1:=by linarith
  calc _ ≤ (1-2/h)*(C/h^2) :=mul_le_mul_of_nonneg_right (sub_le_sub_left (div_le_div_of_nonneg_right a2 hp.le) 1) (div_nonneg cp (sq_nonneg _))
       _ ≤ _ :=by field_simp [hp.ne',H.ne'];nlinarith only [cp,mul_nonneg cp hp.le]

/-- Diagonal second moments of the true fresh SGD recursion after normalizing the
smallest eigenvalue to one. The fourth-moment remainder only needs a norm bound. -/
structure HarmonicMoments (d : ℕ) where
  m : ℕ→Fin d→ℝ
  eig : Fin d→ℝ
  offset : ℝ
  fourth : ℝ
  v : ℝ
  pos : ∀ t i,0 ≤ m t i
  hp : 0<offset
  fp : 0 ≤ fourth
  vp : 0<v
  lower : ∀ i,1 ≤ eig i
  step : ∀ t i,m (t+1) i ≤ (1-2*eig i/(t+offset))*m t i+
    (fourth*(∑ j,m t j)+v*eig i)/(t+offset)^2

namespace HarmonicMoments
variable {d : ℕ} (p : HarmonicMoments d)
def S (t : ℕ) := ∑ i,p.m t i
def tr := ∑ i,p.eig i
def h (t : ℕ) := (t:ℝ)+p.offset
theorem hpos (t) : 0<p.h t:=add_pos_of_nonneg_of_pos (Nat.cast_nonneg _) p.hp
theorem hsucc (t) : p.h (t+1)=p.h t+1:=by unfold h;push_cast;ring
theorem Spos (t) : 0 ≤ p.S t:=sum_nonneg (fun i _=>p.pos t i)
theorem trpos : 0 ≤ p.tr:=sum_nonneg (fun i _=>zero_le_one.trans (p.lower i))
theorem htop : Tendsto p.h atTop atTop:=tendsto_atTop_add_const_right atTop p.offset tendsto_natCast_atTop_atTop
theorem energy_step (t : ℕ) (cap : 2*(d:ℝ)*p.fourth ≤ p.h t) :
    p.S (t+1) ≤ (1-(3/2:ℝ)/p.h t)*p.S t+p.v*p.tr/(p.h t)^2:=by
  let h:=p.h t;have hp:=p.hpos t
  have R:=sum_le_sum (s:=univ) (fun i _=>p.step t i)
  have L (i) : (1-2*p.eig i/h)*p.m t i ≤ (1-2/h)*p.m t i:=by
    apply mul_le_mul_of_nonneg_right (sub_le_sub_left (div_le_div_of_nonneg_right (by linarith only [p.lower i]) hp.le) 1) (p.pos _ _)
  have V:=sum_le_sum (s:=univ) (fun i _=>L i)
  change p.S (t+1) ≤ ∑ i,((1-2*p.eig i/h)*p.m t i+(p.fourth*p.S t+p.v*p.eig i)/h^2) at R
  rw [sum_add_distrib,←sum_div,sum_add_distrib,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,←mul_sum] at R
  rw [←mul_sum] at V
  change _ ≤ (1-2/h)*p.S t at V
  apply R.trans;apply le_trans (add_le_add V le_rfl)
  change _+((d:ℝ)*(p.fourth*p.S t)+p.v*p.tr)/h^2 ≤ (1-3/2/h)*p.S t+p.v*p.tr/h^2
  have X:=mul_le_mul_of_nonneg_right cap (p.Spos t)
  change 0<h at hp;change 2*(d:ℝ)*p.fourth*p.S t ≤ h*p.S t at X
  field_simp [hp.ne'];nlinarith only [X,mul_le_mul_of_nonneg_right X hp.le]

theorem energy_zero : Tendsto p.S atTop (𝓝 0) :=by
  obtain ⟨t0,H⟩:=eventually_atTop.mp ((p.htop.eventually_ge_atTop (2*d*p.fourth)).and (p.htop.eventually_ge_atTop 2))
  let B:=2*(p.v*p.tr)+p.S t0*p.h t0
  have Bp:0 ≤ B:=by dsimp only [B];positivity [p.trpos,p.vp,p.Spos t0,p.hpos t0]
  have budget:p.v*p.tr ≤ (3/2-1)*B:=by dsimp only [B];nlinarith only [mul_nonneg (p.Spos t0) (p.hpos t0).le]
  have bound (t) (ht:t0 ≤ t) : p.S t ≤ B/p.h t:=by
    induction t,ht using Nat.le_induction with
    | base=>rw [le_div_iff₀ (p.hpos t0)];dsimp only [B];linarith only [mul_nonneg p.vp.le p.trpos]
    | succ t ht ih=>
      have h:=p.hpos t;obtain ⟨c,m⟩:=H t ht
      have g:0 ≤ 1-3/2/p.h t:=sub_nonneg.mpr ((div_le_one h).mpr (by linarith))
      rw [p.hsucc]
      apply (p.energy_step t c).trans
      exact (add_le_add (mul_le_mul_of_nonneg_left ih g) le_rfl).trans (harmonic_barrier h Bp budget)
  have E:Tendsto (fun t=>B/p.h t) atTop (𝓝 0):=by
    simpa only [Function.comp_apply,div_eq_mul_inv,mul_zero] using (tendsto_inv_atTop_zero.comp p.htop).const_mul B
  exact squeeze_zero' (Eventually.of_forall p.Spos) ((eventually_ge_atTop t0).mono (fun n h=>bound n h)) E

theorem individual_cap (i : Fin d) : ∀ᶠ t : ℕ in atTop,(t:ℝ)*p.m t i ≤ 3*p.v :=by
  have h0:=p.hpos
  have rm:Tendsto (fun t=>p.fourth*p.S t) atTop (𝓝 0):=by simpa only [mul_zero] using p.energy_zero.const_mul p.fourth
  obtain ⟨t0,H⟩:=eventually_atTop.mp ((rm.eventually_le_const p.vp).and (p.htop.eventually_ge_atTop (2*p.eig i)))
  let B:=2*p.v
  let C:=p.m t0 i*(p.h t0)^2
  have Cp:0 ≤ C:=mul_nonneg (p.pos _ _) (sq_nonneg _)
  have Bp:0 ≤ B:=by dsimp only [B];positivity [p.vp]
  have eb:1 ≤ p.eig i:=p.lower i
  have budget:2*p.v*p.eig i ≤ (2*p.eig i-1)*B:=by dsimp only [B];nlinarith only [mul_le_mul_of_nonneg_left eb p.vp.le]
  have bnd (t) (ht:t0 ≤ t) : p.m t i ≤ B/p.h t+C/(p.h t)^2:=by
    induction t,ht using Nat.le_induction with
    | base=>
      have eq:C/(p.h t0)^2=p.m t0 i:=mul_div_cancel_right₀ _ (sq_pos_of_pos (h0 t0)).ne'
      rw [eq];exact le_add_of_nonneg_left (div_nonneg Bp (h0 _).le)
    | succ t ht ih=>
      obtain ⟨rem,top⟩:=H t ht;have hp:=h0 t
      have g:0 ≤ 1-2*p.eig i/p.h t:=sub_nonneg.mpr ((div_le_one hp).mpr top)
      have V:=add_le_add (mul_le_mul_of_nonneg_left ih g)
        (div_le_div_of_nonneg_right (show p.fourth*p.S t+p.v*p.eig i ≤ 2*p.v*p.eig i by
          nlinarith only [rem,mul_le_mul_of_nonneg_left eb p.vp.le]) (sq_nonneg (p.h t)))
      rw [p.hsucc];apply (p.step t i).trans (V.trans ?_)
      have A:=harmonic_barrier hp Bp budget
      have F:=harmonic_transient hp (show 2 ≤ 2*p.eig i by linarith) Cp
      linarith only [A,F]
  have E:Tendsto (fun t=>C/p.h t) atTop (𝓝 0):=by
    simpa only [Function.comp_apply,div_eq_mul_inv,mul_zero] using (tendsto_inv_atTop_zero.comp p.htop).const_mul C
  filter_upwards [eventually_ge_atTop t0,E.eventually_le_const p.vp] with t ht small
  have hp:=h0 t
  have V:=mul_le_mul_of_nonneg_left (bnd t ht) hp.le
  have tH:(t:ℝ) ≤ p.h t:=le_add_of_nonneg_right p.hp.le
  apply (mul_le_mul_of_nonneg_right tH (p.pos _ _)).trans (V.trans ?_)
  rw [show p.h t*(B/p.h t+C/(p.h t)^2)=B+C/p.h t by field_simp]
  dsimp only [B];linarith only [small]

theorem risk_bound : ∀ᶠ t : ℕ in atTop,(t:ℝ)*((1/2:ℝ)*∑ i,p.eig i*p.m t i) ≤ (3/2:ℝ)*p.v*p.tr :=by
  have H:∀ᶠ t : ℕ in atTop,∀ i,(t:ℝ)*p.m t i ≤ 3*p.v:=eventually_all.mpr p.individual_cap
  filter_upwards [H] with t h
  have V:=sum_le_sum (s:=univ) (fun i _=>mul_le_mul_of_nonneg_left (h i) (zero_le_one.trans (p.lower i)))
  simp_rw [mul_left_comm (p.eig _) (t:ℝ)] at V
  rw [←mul_sum,←sum_mul] at V
  change _ ≤ p.tr*(3*p.v) at V;linarith only [V]
end HarmonicMoments
end
end Recurrent.MultiEpoch
