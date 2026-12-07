import Papers.MultiEpochSGD.Lean.MultiEpochBlocks
namespace Recurrent.MultiEpoch
noncomputable section
open Real Matrix Finset
open scoped BigOperators
variable {I : Type*} [Fintype I] {d : ℕ}

theorem word_transport (p : I→ℝ) {m n : ℕ} (e : Fin m≃Fin n) (f : (Fin m→I)→ℝ) :
    wordAvg p n (fun x=>f (x ∘ e))=wordAvg p m f := by
  let g:=Equiv.arrowCongr e.symm (Equiv.refl I)
  have mass (x : Fin n→I) : wordMass p (x ∘ e)=wordMass p x:=Equiv.prod_comp e (fun i=>p (x i))
  refine Eq.trans ?_ (Equiv.sum_comp g (fun x=>wordMass p x*f x))
  apply sum_congr rfl;intro x _
  change wordMass p x*f (x ∘ e)=wordMass p (x ∘ e)*f (x ∘ e);rw [mass]

def splitWord (I : Type*) (a b : ℕ) : ((Fin a→I)×(Fin b→I))≃(Fin (a+b)→I) where
  toFun z:=Fin.append z.1 z.2
  invFun x:=(fun i=>x (Fin.castAdd b i),fun j=>x (Fin.natAdd a j))
  left_inv z:=by ext <;> simp
  right_inv _:=Fin.append_castAdd_natAdd

theorem word_suffix (p : I→ℝ) (tot : ∑ i,p i=1) (a b : ℕ) (f : (Fin b→I)→ℝ) :
    wordAvg p (a+b) (fun x=>f (fun i=>x (Fin.natAdd a i)))=wordAvg p b f := by
  let e:=splitWord I a b
  let g:=fun (x : Fin (a+b)→I)=>wordMass p x*f (fun i=>x (Fin.natAdd a i))
  change (∑ x,g x)=wordAvg p b f
  rw [←Equiv.sum_comp e g,Fintype.sum_prod_type,Finset.sum_comm]
  change _=∑ v,wordMass p v*f v
  apply sum_congr rfl;intro v _
  have identity (u : Fin a→I) : g (e (u,v))=wordMass p u*(wordMass p v*f v) := by
    change wordMass p (Fin.append u v)*f (fun i=>Fin.append u v (Fin.natAdd a i))=_
    simp only [wordMass,Fin.prod_univ_add,Fin.append_right,Fin.append_left,mul_assoc]
  simp_rw [identity];rw [←sum_mul,word_mass_one p tot,one_mul]

omit [Fintype I] in
theorem block_powers (R : Sq d) (k : ℕ) (len : Fin k→ℕ) :
    blockProd k (fun i=>R^(len i))=R^(∑ i,len i) := by
  induction k with
  | zero=>simp [blockProd,epochProd]
  | succ k ih=>
    change blockProd k (fun i=>R^(len i.succ))*R^(len 0)=_
    rw [ih (fun i=>len i.succ),Fin.sum_univ_succ,←pow_add,Nat.add_comm]

omit [Fintype I] in
theorem pow_contractive {R : Sq d} (h : Contractive R) (n : ℕ) : Contractive (R^n) := by
  induction n with
  | zero=>simpa using one_contractive d
  | succ n ih=>rw [pow_succ];exact mul_contractive ih h

/-- Fixed orders of the same sampled dataset, taking an arbitrary suffix in each epoch.
The length of every block and its own permutation are explicit. -/
theorem reused_suffix_error (p : I→ℝ) (x : I→Vec d) (hp : ∀ i,0 ≤ p i) (tot : ∑ i,p i=1)
    (η D : ℝ) (he : 0 ≤ η) (stable : η*D^2 ≤ 2) (bound : ∀ i,venergy (x i) ≤ D^2)
    (n k : ℕ) (skip len : Fin k→ℕ) (order : ∀ j,Fin (skip j+len j)≃Fin n) :
    let A:=fun i=>rowA η (x i)
    let R:=matrixMean p A
    let B:=fun (data : Fin n→I) (j : Fin k)=>epochProd A (len j) (fun i=>data (order j (Fin.natAdd (skip j) i)))
    wordAvg p n (fun z=>frob2 (blockProd k (B z)-R^(∑ j,len j))) ≤ k*(∑ j,(len j:ℝ))*η^2*D^4 := by
  let A:=fun i=>rowA η (x i)
  let R:=matrixMean p A
  let B:=fun (data : Fin n→I) (j : Fin k)=>epochProd A (len j) (fun i=>data (order j (Fin.natAdd (skip j) i)))
  have C (i) : Contractive (A i):=row_contractive _ he ((mul_le_mul_of_nonneg_left (bound i) he).trans stable)
  have sym:R.transpose=R:=by
    ext j l
    change (∑ i,p i*A i l j)=∑ i,p i*A i j l
    apply sum_congr rfl;intro i _
    exact congrArg (p i*·) (congrFun (congrFun (row_symmetric η (x i)) j) l)
  have C' (j : Fin k):Contractive (R^(len j)).transpose:=by rw [transpose_pow,sym];exact pow_contractive (mean_contractive p A hp tot C) _
  have each (j : Fin k):wordAvg p n (fun z=>frob2 (B z j-R^(len j))) ≤ (len j:ℝ)*η^2*D^4 := by
    let f:=fun (z : Fin (len j)→I)=>frob2 (epochProd A (len j) z-R^(len j))
    let g:=fun (z : Fin (skip j+len j)→I)=>f (fun i=>z (Fin.natAdd (skip j) i))
    change wordAvg p n (fun z=>g (z ∘ order j)) ≤ _
    rw [word_transport]
    change wordAvg p (skip j+len j) (fun z=>f (fun i=>z (Fin.natAdd (skip j) i))) ≤ _
    rw [word_suffix p tot]
    exact bounded_epoch_bound p x hp tot η D he stable bound (len j) (Equiv.refl _)
  have H:=dependent_blocks (wordMass p (n:=n)) (word_nonneg p hp) k B (fun j=>R^(len j))
    (fun z j=>epoch_contractive A C _ _) C' _ each
  rw [block_powers] at H
  change (∑ z,wordMass p z*frob2 (blockProd k (B z)-R^(∑ j,len j))) ≤ _
  simpa only [←sum_mul,mul_assoc] using H
end
end Recurrent.MultiEpoch
