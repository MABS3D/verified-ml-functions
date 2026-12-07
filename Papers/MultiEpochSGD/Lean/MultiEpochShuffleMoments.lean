import Papers.MultiEpochSGD.Lean.MultiEpochShuffleAge
import Papers.MultiEpochSGD.Lean.MultiEpochWord
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset
open scoped BigOperators
variable {I : Type*} [Fintype I]

def independentSum (g : ℕ→ℝ) (v : I→ℝ) : (n : ℕ)→(Fin n→I)→ℝ
  | 0,_=>0
  | n+1,z=>g n*v (z 0)+independentSum g v n (fun i=>z i.succ)
theorem word_scale (p : I→ℝ) (n : ℕ) (c : ℝ) (f : (Fin n→I)→ℝ) :
    wordAvg p n (fun z=>c*f z)=c*wordAvg p n f := by
  unfold wordAvg;rw [mul_sum];apply sum_congr rfl;intro z _;ring

theorem independent_moments (p : I→ℝ) (tot : ∑ i,p i=1) (g : ℕ→ℝ) (v : I→ℝ) (k : ℕ) :
    let m:=∑ i,p i*v i
    let u:=∑ i,p i*(v i)^2
    let G:=∑ i∈range k,g i
    let D:=∑ i∈range k,(g i)^2
    (wordAvg p k (independentSum g v k))=m*G ∧
    (wordAvg p k (fun z=>(independentSum g v k z)^2))=(u-m^2)*D+(m*G)^2 := by
  let m:=∑ i,p i*v i
  let u:=∑ i,p i*(v i)^2
  have one (a b : ℝ) : (∑ i,p i*(a*v i+b))=a*m+b := by
    simp only [mul_add,mul_left_comm (p _) a,Finset.sum_add_distrib,←mul_sum,←sum_mul,tot,one_mul,m]
  have two (a b : ℝ) : (∑ i,p i*(a*v i+b)^2)=a^2*u+2*a*m*b+b^2 := by
    have eq (i):p i*(a*v i+b)^2=a^2*(p i*(v i)^2)+(2*a*b)*(p i*v i)+p i*b^2:=by ring
    simp_rw [eq,sum_add_distrib,←mul_sum,←sum_mul,tot];dsimp only [m,u];ring
  induction k with
  | zero=>simp [independentSum,wordAvg,wordMass]
  | succ k ih=>
    obtain ⟨av,sq⟩:=ih
    let W:=independentSum g v k
    constructor
    · rw [word_cons];simp only [independentSum,Fin.cons_zero,Fin.cons_succ,one]
      rw [word_add p k (fun _=>g k*m) W,word_const p tot,av,sum_range_succ];ring
    · rw [word_cons];simp only [independentSum,Fin.cons_zero,Fin.cons_succ,two]
      rw [word_add p k (fun z=>g k^2*u+2*g k*m*W z) (fun z=>W z^2),
        word_add p k (fun _=>g k^2*u) (fun z=>2*g k*m*W z),word_const p tot,word_scale p k _ W,av,sq]
      simp only [sum_range_succ];dsimp only [u,m];ring

def shuffleMass (n : ℕ) (_ : Shuffle n) : ℝ := 1/(Fintype.card (Shuffle n):ℝ)
theorem shuffle_mass_one (n : ℕ) : (∑ p : Shuffle n,shuffleMass n p)=1 := by simp [shuffleMass,Fintype.card_ne_zero]

theorem uniform_pos {n : ℕ} (i : Fin n) (h : ℕ→ℝ) :
    (∑ p : Shuffle n,shuffleMass n p*h (posAge p i))=(∑ j∈range n,h j)/(n:ℝ) := by
  let inv:Shuffle n≃Shuffle n:=⟨Equiv.symm,Equiv.symm,fun _=>rfl,fun _=>rfl⟩
  let f:=fun p : Shuffle n=>h (p i).rev.val
  have eq:(∑ p : Shuffle n,h (posAge p i))=∑ p,f p:=Equiv.sum_comp inv f
  unfold shuffleMass;rw [←mul_sum,eq,one_div,←div_eq_inv_mul]
  change avgPerm f=_
  rw [perm_marginal i (fun j=>h j.rev.val),←Fin.sum_univ_eq_sum_range]
  exact congrArg (·/(n:ℝ)) (Equiv.sum_comp (Fin.revPerm (n:=n)) (fun j=>h j.val))

theorem weights_independent {n : ℕ} (q : ℝ) (i : Fin n) (k : ℕ) (t : Fin k→Shuffle n) :
    suffixWeights q (scheduleOf t) i=independentSum (fun e=>(q^n)^e) (fun p=>q^(posAge p i)) k t := by
  induction k with
  | zero=>rw [show scheduleOf t=[] by simp [scheduleOf]];simp [suffixWeights,independentSum]
  | succ k ih=>
    have h:t=Fin.cons (t 0) (fun i=>t i.succ):=by ext l;exact Fin.cases (by simp) (fun j=>by simp) l
    conv_lhs=>rw [h,weights_new_shuffle]
    rw [ih];rfl

/-- Average over actual independent permutations of the common dataset. Multiplying
the second moment for one fixed row by N recovers the full collision sum. -/
theorem shuffle_weight_gram {n : ℕ} (i : Fin n) (q : ℝ) (k : ℕ) :
    (n:ℝ)*wordAvg (shuffleMass n) k (fun t=>(suffixWeights q (scheduleOf t) i)^2)=
      shuffleVariance (fun e=>(q^n)^e) (fun j=>q^j) k n := by
  let g:=fun e : ℕ=>(q^n)^e
  let h:=fun p : Shuffle n=>q^(posAge p i)
  have moments:= (independent_moments (shuffleMass n) (shuffle_mass_one n) g h k).2
  have m:(∑ p,shuffleMass n p*h p)=(∑ j∈range n,q^j)/(n:ℝ):=uniform_pos i (fun j=>q^j)
  have u:(∑ p,shuffleMass n p*(h p)^2)=(∑ j∈range n,(q^j)^2)/(n:ℝ):=uniform_pos i (fun j=>(q^j)^2)
  simp_rw [weights_independent q i]
  change (n:ℝ)*wordAvg (shuffleMass n) k (fun z=>(independentSum g h k z)^2)=_
  rw [moments,m,u,shuffle_gram]
  dsimp only [g];have nz:(n:ℝ)≠0:=by exact_mod_cast (Fin.pos i).ne'
  field_simp [nz];ring
end
end Recurrent.MultiEpoch
