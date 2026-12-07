import Papers.MultiEpochSGD.Lean.MultiEpochMatrixContraction
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix Finset
open scoped BigOperators
variable {I : Type*} [Fintype I] {d : ℕ}

def wordMass (p : I→ℝ) {n : ℕ} (x : Fin n→I) := ∏ i,p (x i)
def wordAvg (p : I→ℝ) (n : ℕ) (f : (Fin n→I)→ℝ) := ∑ x,wordMass p x*f x

omit [Fintype I] in
theorem word_nonneg (p : I→ℝ) (hp : ∀ i,0 ≤ p i) {n : ℕ} (x : Fin n→I) : 0 ≤ wordMass p x :=
  prod_nonneg fun _ _=>hp _

theorem word_cons (p : I→ℝ) (n : ℕ) (f : (Fin (n+1)→I)→ℝ) :
    wordAvg p (n+1) f=wordAvg p n (fun t=>∑ j,p j*f (Fin.cons j t)) := by
  let e:=Fin.consEquiv (fun _ : Fin (n+1)=>I)
  have changevars:=Equiv.sum_comp e (fun x=>wordMass p x*f x)
  unfold wordAvg
  rw [←changevars,Fintype.sum_prod_type,Finset.sum_comm]
  apply sum_congr rfl;intro t _
  rw [mul_sum];apply sum_congr rfl;intro j _
  change wordMass p (Fin.cons j t)*f (Fin.cons j t)=_
  simp only [wordMass,Fin.prod_univ_succ,Fin.cons_zero,Fin.cons_succ];ring

theorem word_mass_one (p : I→ℝ) (tot : ∑ i,p i=1) (n : ℕ) : (∑ x : Fin n→I,wordMass p x)=1 := by
  suffices h : wordAvg p n (fun _=>1)=1 by simpa [wordAvg] using h
  induction n with
  | zero=>simp [wordAvg,wordMass]
  | succ n ih=>rw [word_cons];simpa only [mul_one,tot] using ih

theorem word_const (p : I→ℝ) (tot : ∑ i,p i=1) (n : ℕ) (c : ℝ) :
    wordAvg p n (fun _=>c)=c := by rw [wordAvg,←sum_mul,word_mass_one p tot,one_mul]

theorem word_add (p : I→ℝ) (n : ℕ) (f g : (Fin n→I)→ℝ) :
    wordAvg p n (fun x=>f x+g x)=wordAvg p n f+wordAvg p n g := by
  simp [wordAvg,mul_add,sum_add_distrib]

theorem word_mono (p : I→ℝ) (hp : ∀ i,0 ≤ p i) {n : ℕ} {f g : (Fin n→I)→ℝ}
    (h : ∀ x,f x ≤ g x) : wordAvg p n f ≤ wordAvg p n g :=
  sum_le_sum fun x _=>mul_le_mul_of_nonneg_left (h x) (word_nonneg p hp _)

/-- Reverse chronological matrix product for column-vector SGD. -/
def epochProd (A : I→Sq d) : (n : ℕ)→(Fin n→I)→Sq d
  | 0,_=>1
  | n+1,x=>epochProd A n (fun i=>x i.succ)*A (x 0)

omit [Fintype I] in
theorem epoch_contractive (A : I→Sq d) (con : ∀ i,Contractive (A i)) (n : ℕ) (x : Fin n→I) :
    Contractive (epochProd A n x) := by
  induction n with
  | zero=>exact one_contractive _
  | succ n ih=>exact mul_contractive (ih _) (con _)

theorem word_perm (p : I→ℝ) (n : ℕ) (perm : Equiv.Perm (Fin n)) (f : (Fin n→I)→ℝ) :
    wordAvg p n (fun x=>f (x ∘ perm))=wordAvg p n f := by
  let e:=Equiv.arrowCongr perm.symm (Equiv.refl I)
  have mass (x : Fin n→I) : wordMass p (x ∘ perm)=wordMass p x :=
    Equiv.prod_comp perm (fun i=>p (x i))
  refine Eq.trans ?_ (Equiv.sum_comp e (fun x=>wordMass p x*f x))
  apply sum_congr rfl;intro x _
  change wordMass p x*f (x ∘ perm)=wordMass p (x ∘ perm)*f (x ∘ perm)
  rw [mass]
end
end Recurrent.MultiEpoch
