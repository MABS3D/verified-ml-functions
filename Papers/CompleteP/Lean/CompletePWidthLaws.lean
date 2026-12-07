import Papers.CompleteP.Lean.CompletePWidth
/-! Product-measure identities for finite arrays and equality of the laws of
two recursions with pointwise identical transition probabilities. -/
namespace Recurrent.CompleteP.Width
noncomputable section
open Real MeasureTheory ProbabilityTheory Filter WithLp
open scoped InnerProductSpace BigOperators NNReal Topology

theorem scalar_row_map (q : ℕ) :
    (stdGaussian (E q)).map (ofLp : E q→Fin q→ℝ)=Measure.infinitePi (fun _ : Fin q=>G) := by
  rw [←map_pi_eq_stdGaussian,Measure.map_map (by fun_prop) (by fun_prop),Measure.infinitePi_eq_pi]
  exact Measure.map_id

/-- All innovations in any finite selection of layers and neurons are jointly independent. -/
theorem column_law {q t} (n : ℕ) (I : Fin t→Fin q) (inj : Function.Injective I) :
    (streams q).map (fun z (j : Fin t) (i : Fin n)=>z i (I j))=Measure.pi (fun _ : Fin t=>iid n) := by
  let f:=fun (z : ℕ→E q) (i : ℕ)=>ofLp (z i)
  let A:=MeasurableEquiv.curry ℕ (Fin q) ℝ
  let B:=MeasurableEquiv.curry (Fin t) (Fin n) ℝ
  let e:=fun (p : Fin t × Fin n)=>(p.2.val,I p.1)
  let T:=fun (v : ℕ × Fin q→ℝ) p=>v (e p)
  have he : Function.Injective e:=by
    rintro ⟨i,j⟩ ⟨k,l⟩ h
    exact Prod.ext (inj (congrArg Prod.snd h)) (Fin.ext (congrArg Prod.fst h))
  have hm : Measurable (ofLp : E q→Fin q→ℝ):=by fun_prop
  haveI : IsProbabilityMeasure ((stdGaussian (E q)).map (ofLp : E q→Fin q→ℝ)):=Measure.isProbabilityMeasure_map hm.aemeasurable
  have ef : (streams q).map f=Measure.infinitePi (fun _ : ℕ=>Measure.infinitePi (fun _ : Fin q=>G)):=by
    rw [show (streams q).map f=_ from Measure.infinitePi_map_pi (fun _ : ℕ=>stdGaussian (E q)) (fun _=>hm)]
    simp_rw [scalar_row_map]
  change (streams q).map (B ∘ (T ∘ (A.symm ∘ f)))=_
  have mf : Measurable f:=by dsimp [f];fun_prop
  have mt : Measurable T:=by dsimp [T];fun_prop
  rw [←Measure.map_map B.measurable (mt.comp (A.symm.measurable.comp mf)),
    ←Measure.map_map mt (A.symm.measurable.comp mf),←Measure.map_map A.symm.measurable mf,ef]
  rw [show (Measure.infinitePi (fun _ : ℕ=>Measure.infinitePi (fun _ : Fin q=>G))).map A.symm=_
    from Measure.infinitePi_map_curry_symm (fun (_ : ℕ) (_ : Fin q)=>G)]
  rw [show (Measure.infinitePi (fun _ : ℕ × Fin q=>G)).map T=_ from
    Measure.map_infinitePi_infinitePi_of_inj (P:=fun _ : ℕ × Fin q=>G) he]
  rw [show (Measure.infinitePi (fun _ : Fin t × Fin n=>G)).map B=_ from
    Measure.infinitePi_map_curry (fun (_ : Fin t) (_ : Fin n)=>G)]
  simp_rw [Measure.infinitePi_eq_pi]

section walk
variable {S A B : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace B]
def walk (step : ℕ→S→A→S) (s : S) : (k : ℕ)→(Fin k→A)→S
  | 0,_=>s
  | k+1,t=>step k (walk step s k (fun j=>t j.castSucc)) (t (Fin.last k))
abbrev draws (P : Measure A) (k : ℕ) := Measure.pi (fun _ : Fin k=>P)
def terminal (P : Measure A) (step : ℕ→S→A→S) (s : S) (k : ℕ) :=
  (draws P k).map (walk step s k)
theorem walk_meas {step : ℕ→S→A→S} (m : ∀ j,Measurable (Function.uncurry (step j))) (s : S) (k : ℕ) :
    Measurable (walk step s k) := by
  induction k with
  | zero=>exact measurable_const
  | succ k ih=>exact (m k).comp ((ih.comp (by fun_prop : Measurable (fun t : Fin (k+1)→A=>fun j : Fin k=>t j.castSucc))).prodMk (measurable_pi_apply _))

theorem terminal_succ {step : ℕ→S→A→S} (m : ∀ j,Measurable (Function.uncurry (step j)))
    (P : Measure A) [IsProbabilityMeasure P] (s : S) (k : ℕ) :
    terminal P step s (k+1)=((terminal P step s k).prod P).map (Function.uncurry (step k)) := by
  let split:=fun (t : Fin (k+1)→A)=>(fun j : Fin k=>t j.castSucc,t (Fin.last k))
  have a:=measurePreserving_piFinSuccAbove (fun _ : Fin (k+1)=>P) (Fin.last k)
  have mp : MeasurePreserving split (draws P (k+1)) ((draws P k).prod P):=by
    convert (Measure.measurePreserving_swap.comp a) using 1
    funext t
    change (fun j : Fin k=>t j.castSucc,t (Fin.last k))=(fun j=>t ((Fin.last k).succAbove j),_)
    simp
  let read:=Prod.map (walk step s k) (id : A→A)
  have mr : Measurable read:=(walk_meas m s k).prodMap measurable_id
  change (draws P (k+1)).map ((Function.uncurry (step k)) ∘ (read ∘ split))=_
  rw [←Measure.map_map (m k) (mr.comp mp.measurable),←Measure.map_map mr mp.measurable,mp.map_eq]
  rw [show ((draws P k).prod P).map read=((draws P k).map (walk step s k)).prod (P.map id)
      from (Measure.map_prod_map _ _ (walk_meas m s k) measurable_id).symm,Measure.map_id]
  rfl

theorem terminal_congr {f : ℕ→S→A→S} {g : ℕ→S→B→S}
    (mf : ∀ j,Measurable (Function.uncurry (f j))) (mg : ∀ j,Measurable (Function.uncurry (g j)))
    (P : Measure A) [IsProbabilityMeasure P] (Q : Measure B) [IsProbabilityMeasure Q]
    (heq : ∀ j h,P.map (f j h)=Q.map (g j h)) (s : S) (k : ℕ) :
    terminal P f s k=terminal Q g s k := by
  induction k with
  | zero=>simp [terminal,walk,Measure.map_const]
  | succ k ih=>
    rw [terminal_succ mf,terminal_succ mg,ih]
    let M:=terminal Q g s k
    haveI : IsProbabilityMeasure M:=Measure.isProbabilityMeasure_map (walk_meas mg s k).aemeasurable
    change (M.prod P).map (Function.uncurry (f k))=(M.prod Q).map (Function.uncurry (g k))
    ext U mU
    rw [Measure.map_apply (mf k) mU,Measure.map_apply (mg k) mU,Measure.prod_apply ((mf k) mU),Measure.prod_apply ((mg k) mU)]
    apply lintegral_congr
    intro h
    have eq:=congrArg (fun (R:Measure S)=>R U) (heq k h)
    have m1 : Measurable (f k h):=(mf k).comp (measurable_const.prodMk measurable_id)
    have m2 : Measurable (g k h):=(mg k).comp (measurable_const.prodMk measurable_id)
    change (P.map (f k h)) U=(Q.map (g k h)) U at eq
    rw [Measure.map_apply m1 mU,Measure.map_apply m2 mU] at eq
    exact eq
end walk
end
end Recurrent.CompleteP.Width
