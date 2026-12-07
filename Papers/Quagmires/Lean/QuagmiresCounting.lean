import Papers.Quagmires.Lean.Quagmires
import Mathlib.Data.Finset.Powerset
namespace Recurrent.Quagmires
noncomputable section
/-- Uniform k-subsets of the n distinct sample positions, including repeated answer strings.
The numerator counts genuinely successful subsets rather than independent Bernoulli draws. -/
theorem subsets_passAt {n k : ℕ} (h : k≤n) (correct : Finset (Fin n)) :
 let all := (Finset.univ : Finset (Fin n)).powersetCard k
 ((all.filter fun s=>¬Disjoint s correct).card:ℝ)/all.card = passRate n correct.card k := by
 classical
 let U : Finset (Fin n):=Finset.univ
 let A:=U.powersetCard k
 let F:=(U\correct).powersetCard k
 have sub : F⊆A := Finset.powersetCard_mono Finset.sdiff_subset
 have eq : (A.filter fun s=>¬Disjoint s correct)=A\F := by
  ext s
  simp only [Finset.mem_filter,Finset.mem_sdiff]
  by_cases ha : s∈A
  · have hs:=(Finset.mem_powersetCard.mp ha).2
    have hf : s∈F ↔ Disjoint s correct := by
     simp only [F,Finset.mem_powersetCard,hs,and_true,Finset.disjoint_left]
     constructor
     · intro H i hi;exact (Finset.mem_sdiff.mp (H hi)).2
     · intro H i hi;exact Finset.mem_sdiff.mpr ⟨Finset.mem_univ _,H hi⟩
    simp [ha,hf]
  · simp [ha]
 change ((A.filter fun s=>¬Disjoint s correct).card:ℝ)/A.card=_
 rw [eq,Finset.card_sdiff_of_subset sub,Nat.cast_sub (Finset.card_le_card sub)]
 have a : A.card=n.choose k := by simp [A,U,Finset.card_powersetCard]
 have f : F.card=(n-correct.card).choose k := by
  simp [F,U,Finset.card_powersetCard,Finset.card_sdiff_of_subset]
 rw [a,f]
 unfold passRate SoftThinking.passAt
 have hn : (n.choose k:ℝ)≠0:=by exact_mod_cast (Nat.choose_pos h).ne'
 field_simp
end
end Recurrent.Quagmires
