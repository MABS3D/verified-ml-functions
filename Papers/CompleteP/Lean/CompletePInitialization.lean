import Papers.CompleteP.Lean.CompletePWidthLaws
/-! Width convergence in probability for the literal Gaussian-matrix network
of Eq. (8), and the ordered width/depth limits of Eqs. (9)–(11). -/
namespace Recurrent.CompleteP.Width
noncomputable section
open Real MeasureTheory ProbabilityTheory Filter
open scoped InnerProductSpace BigOperators NNReal Topology

abbrev State (n : ℕ) := Fin n→ℝ
abbrev Input (n : ℕ) := State n × (Fin n→E n)
abbrev inputLaw (n : ℕ) := (iid n).prod (rows n)
def rawUpdate {n} (φ : ℝ→ℝ) (s c : ℝ) : ℕ→State n→Input n→State n
  | 0,_,u=>fun i=>s*u.1 i
  | _+1,h,u=>matrixStep φ c h u.2
def collapsedUpdate {n} (φ : ℝ→ℝ) (s c : ℝ) : ℕ→State n→State n→State n
  | 0,_,u=>fun i=>s*u i
  | _+1,h,u=>noiseStep φ c h u

theorem rawUpdate_meas {n} {φ : ℝ→ℝ} (mf : Measurable φ) (s c : ℝ) (j : ℕ) :
    Measurable (Function.uncurry (rawUpdate (n:=n) φ s c j)) := by
  cases j with
  | zero=>change Measurable (fun p : State n × Input n=>fun i=>s*p.2.1 i);fun_prop
  | succ k=>
    change Measurable (fun p : State n × Input n=>fun i=>p.1 i+(c/√(n:ℝ))*⟪direction φ p.1,p.2.2 i⟫_ℝ)
    unfold direction
    fun_prop
theorem collapsedUpdate_meas {n} {φ : ℝ→ℝ} (mf : Measurable φ) (s c : ℝ) (j : ℕ) :
    Measurable (Function.uncurry (collapsedUpdate (n:=n) φ s c j)) := by
  cases j with
  | zero=>change Measurable (fun p : State n × State n=>fun i=>s*p.2 i);fun_prop
  | succ k=>
    change Measurable (fun p : State n × State n=>fun i=>p.1 i+c*scalarRms φ p.1*p.2 i)
    unfold scalarRms
    fun_prop

theorem initialization_transition {n} (φ : ℝ→ℝ) (s c : ℝ) (j : ℕ) (h : State n) :
    (inputLaw n).map (rawUpdate φ s c j h)=(iid n).map (collapsedUpdate φ s c j h) := by
  cases j with
  | zero=>
    change (inputLaw n).map ((fun (z : State n) i=>s*z i) ∘ Prod.fst)=_
    rw [←Measure.map_map (by fun_prop) measurable_fst,Measure.map_fst_prod,measure_univ,one_smul]
    rfl
  | succ k=>
    have m : Measurable (matrixStep φ c h):=by unfold matrixStep;fun_prop
    change (inputLaw n).map ((matrixStep φ c h) ∘ Prod.snd)=_
    rw [←Measure.map_map m measurable_snd,Measure.map_snd_prod,measure_univ,one_smul]
    exact conditional_transition φ c h

def rawLaw (n : ℕ) (φ : ℝ→ℝ) (s c : ℝ) (k : ℕ) :=
  terminal (inputLaw n) (rawUpdate φ s c) 0 (k+1)
def columns {q} (n t : ℕ) (z : ℕ→E q) (j : Fin t) (i : Fin n) := coord j.val (z i)
theorem columns_meas {q} (n t : ℕ) : Measurable (columns (q:=q) n t) := by
  apply measurable_pi_lambda;intro j
  apply measurable_pi_lambda;intro i
  unfold columns coord
  split <;> fun_prop
theorem columns_push {q t} (n : ℕ) (ht : t≤q) :
    (streams q).map (columns n t)=draws (iid n) t := by
  let I:=fun j : Fin t=>(⟨j.val,j.isLt.trans_le ht⟩ : Fin q)
  have he : Function.Injective I:=fun _ _ h=>Fin.ext (congrArg (fun x : Fin q=>x.val) h)
  have eq : columns (q:=q) n t=fun z (j : Fin t) (i : Fin n)=>z i (I j):=by
    funext z j i
    simp [columns,coord,j.isLt.trans_le ht,I]
  rw [eq];exact column_law n I he

theorem hidden_walk {q} (φ : ℝ→ℝ) (s c : ℝ) (z : ℕ→E q) (n k : ℕ) :
    walk (collapsedUpdate φ s c) 0 (k+1) (columns n (k+1) z)=hidden φ s c z n k := by
  induction k with
  | zero=>funext i;exact (hidden_zero ..).symm
  | succ k ih=>
    change noiseStep φ c (walk (collapsedUpdate φ s c) 0 (k+1) (columns n (k+1) z)) _=_
    rw [ih,hidden_succ]
    rfl

theorem hidden_meas {q} {φ : ℝ→ℝ} (mf : Measurable φ) (s c : ℝ) (n k : ℕ) :
    Measurable (fun z : ℕ→E q=>hidden φ s c z n k) := by
  have H:=(walk_meas (collapsedUpdate_meas (n:=n) mf s c) 0 (k+1)).comp (columns_meas (q:=q) n (k+1))
  simpa only [Function.comp_def,hidden_walk] using H

/-- Finite-width equality of the actual matrix recursion and the coupled state.
There is one fresh independent matrix at each residual layer and one shared
initial state. Only the unused part of each product input is discarded. -/
theorem hidden_law {q} {φ : ℝ→ℝ} (mf : Measurable φ) (s c : ℝ) (n k : ℕ) (hk : k<q) :
    (streams q).map (fun z=>hidden φ s c z n k)=rawLaw n φ s c k := by
  have H:=terminal_congr (rawUpdate_meas (n:=n) mf s c) (collapsedUpdate_meas mf s c)
    (inputLaw n) (iid n) (initialization_transition φ s c) 0 (k+1)
  rw [rawLaw,H,terminal,←columns_push (q:=q) n hk,Measure.map_map
    (walk_meas (collapsedUpdate_meas mf s c) 0 (k+1)) (columns_meas ..)]
  simp only [Function.comp_def,hidden_walk]

def energy {n} (h : State n) := (∑ i,h i^2)/n
theorem matrix_width_limit {q K} {φ : ℝ→ℝ} (lp : LipschitzWith K φ) (s c : ℝ) {k : ℕ} (hk : k<q)
    (ε : ℝ) (ep : 0<ε) :
    Tendsto (fun n=>rawLaw n φ s c k {h | ε≤|energy h-‖ideal (q:=q) φ s c k‖^2|}) atTop (𝓝 0) := by
  let V:=‖ideal (q:=q) φ s c k‖^2
  have hm (n) : Measurable (fun z : ℕ→E q=>energy (hidden φ s c z n k)) :=
    (by unfold energy;fun_prop : Measurable (energy (n:=n))).comp (hidden_meas lp.continuous.measurable s c n k)
  have prob:=tendstoInMeasure_of_tendsto_ae (fun n=>(hm n).aestronglyMeasurable) (hidden_norm_limit (q:=q) lp s c k)
  have T:=tendstoInMeasure_iff_norm.mp prob ε ep
  apply T.congr
  intro n
  have mU : MeasurableSet {h : State n | ε≤|energy h-V|}:=by unfold energy;measurability
  rw [←hidden_law lp.continuous.measurable s c n k hk,Measure.map_apply (hidden_meas lp.continuous.measurable s c n k) mU]
  rfl

/-- At each finite depth the width limit for Eq. (8) equals Eq. (10).
The three large-depth limits apply to these constants by CompletePVariance. -/
theorem matrix_relu_limit (l k : ℕ) (hk : k≤l) (s σ α ε : ℝ) (ep : 0<ε) :
    Tendsto (fun n=>rawLaw n (fun x=>max x 0) s ((l:ℝ)^(-α)*σ) k
      {h | ε≤|energy h-reluVariance (s^2) σ l α k|}) atTop (𝓝 0) := by
  have H:=matrix_width_limit (q:=l+1) (LipschitzWith.id.max_const (0:ℝ)) s ((l:ℝ)^(-α)*σ) (k:=k) (by omega) ε ep
  have hs : ((l:ℝ)^(-α)*σ)^2=σ^2*(l:ℝ)^(-2*α):=by
    rw [mul_pow,mul_comm,←Real.rpow_mul_natCast (Nat.cast_nonneg l)]
    congr 2
    push_cast
    ring
  simpa only [id_eq,relu_closed (show k<l+1 by omega),hs,reluVariance] using H
end
end Recurrent.CompleteP.Width
