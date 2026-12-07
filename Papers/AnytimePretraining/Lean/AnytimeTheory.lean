import Papers.AnytimePretraining.Lean.Anytime
namespace Recurrent.Anytime
noncomputable section
open scoped BigOperators
def traceS {d} (l : Vec d) := ∑ i, l i
def diagD (u : ℝ) := 1-2*u+2*u^2
theorem diagD_bounds (u : ℝ) (hu : 0 ≤ u) (h : u ≤ 1/2) : 0 ≤ diagD u ∧ diagD u ≤ 1-u := by
 unfold diagD; constructor
 · nlinarith [sq_nonneg (u-1/2)]
 · nlinarith [mul_nonneg hu (sub_nonneg.mpr h)]
private theorem weighted_le {d} (l x y : Vec d) (hl : ∀ i, 0 ≤ l i) (h : ∀ i, x i ≤ y i) :
 dot l x ≤ dot l y := Finset.sum_le_sum (fun i _ => mul_le_mul_of_nonneg_left (h i) (hl i))
def steps {d} (l init : Vec d) (η : ℕ → ℝ) (σ2 : ℝ) : ℕ → Vec d
 | 0 => init
 | n+1 => moment l (steps l init η σ2 n) (η n) σ2
/-- Finite-dimensional Lemma 2. A constant coordinatewise supersolution yields the
uniform bound directly, allowing any step sequence bounded by the initial cap. -/
theorem uniform_moment {d} (l init : Vec d) (η : ℕ → ℝ) (cap σ2 : ℝ)
 (hl : ∀ i, 0 ≤ l i) (hi : ∀ i, 0 ≤ init i) (hs : 0 ≤ σ2) (hc : 0 ≤ cap)
 (hcap : cap*traceS l  ≤  1/2) (hη : ∀ n, 0 ≤ η n ∧ η n ≤ cap) (n : ℕ) :
 dot l (steps l init η σ2 n)  ≤  2*dot l init+σ2 := by
 let B := 2*dot l init+σ2
 let C : Vec d := fun i => init i+cap*(B+σ2)
 have hinit : 0 ≤ dot l init := Finset.sum_nonneg (fun i _ => mul_nonneg (hl i) (hi i))
 have hB : 0 ≤ B+σ2 := by dsimp [B]; linarith
 have hC : ∀ i, 0 ≤ C i := fun i => add_nonneg (hi i) (mul_nonneg hc hB)
 have hsum : dot l C  ≤  B := by
  have he : dot l C = dot l init + (cap*traceS l)*(B+σ2) := by
   simp only [dot, C, mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, traceS]; ring
  rw [he]; dsimp [B] at *
  nlinarith [mul_nonneg (sub_nonneg.mpr hcap) hB]
 have hli : ∀ i, l i  ≤  traceS l := fun i => Finset.single_le_sum (f:=l) (fun j _ => hl j) (Finset.mem_univ i)
 have bound : ∀ t i, steps l init η σ2 t i  ≤  C i := by
  intro t
  induction t with
  | zero => intro i; change init i  ≤  init i+cap*(B+σ2); linarith [mul_nonneg hc hB]
  | succ t ih =>
   intro i
   have hηt := hη t
   have hu : 0 ≤ η t*l i := mul_nonneg hηt.1 (hl i)
   have hu2 : η t*l i  ≤  1/2 := le_trans (mul_le_mul hηt.2 (hli i) (hl i) hc) hcap
   obtain ⟨hpos,hle⟩ := diagD_bounds _ hu hu2
   have hprev := le_trans (weighted_le l _ C hl ih) hsum
   have hx : η t^2*l i * (dot l (steps l init η σ2 t)+σ2)  ≤  η t^2*l i*(B+σ2) :=
    mul_le_mul_of_nonneg_left (by linarith) (mul_nonneg (sq_nonneg _) (hl i))
   have he : η t*(B+σ2)  ≤  C i := by
    change η t*(B+σ2)  ≤  init i+cap*(B+σ2)
    linarith [mul_le_mul_of_nonneg_right hηt.2 hB,hi i]
   change (1-2*η t*l i+2*η t^2*l i^2)*steps l init η σ2 t i + _  ≤  C i
   rw [show 1-2*η t*l i+2*η t^2*l i^2=diagD (η t*l i) by unfold diagD; ring]
   nlinarith [mul_le_mul_of_nonneg_left (ih i) hpos, mul_le_mul_of_nonneg_right hle (hC i),
     mul_le_mul_of_nonneg_left he hu]
 exact le_trans (weighted_le l _ C hl (bound n)) hsum
def transfer (l : ℝ) (rates : List ℝ) := (rates.map (fun η => 1-η*l)).prod
def upperBias (init l η γ t : ℝ) := Real.exp (-2*η*l*t^(1-γ))*init
def upperVariance (l η σ2 γ : ℝ) (t : ℕ) := η^2*σ2*∑ p ∈ Finset.range t,
 (((p+1 : ℕ):ℝ)^(-2*γ)*Real.exp (-2*η*l*((t:ℝ)^(1-γ)-((p+1 : ℕ):ℝ)^(1-γ)))*l)
def cutoff (N η γ : ℝ) := Real.log N/(η*N^(1-γ))
def boundComponents {d} (l w : Vec d) (N η γ σ2 : ℝ) : ℝ × ℝ × ℝ × ℝ :=
 let head := Finset.univ.filter (fun i => cutoff N η γ  ≤  l i)
 let tail := Finset.univ \ head
 ((∑ i ∈ head, l i*(w i)^2)/N, ∑ i ∈ tail, l i*(w i)^2, (head.card:ℝ)*σ2/N,
  σ2*∑ i ∈ tail, (η^2*(l i)^2*N^(1-2*γ)+η*l i*N^(-γ)))
theorem source_balance (a b : ℝ) (ha : a≠0) (hb : b≠0) :
 (1-gammaOpt a b)*(b-1)/a=1-1/b := by unfold gammaOpt; field_simp; ring
def shiftedRate (peak offset t : ℝ) := peak * Real.sqrt (offset/(t+offset))
end
end Recurrent.Anytime
