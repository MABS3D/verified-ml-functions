import Papers.Shared.Lean.Basic
namespace Recurrent.Anytime
noncomputable section
def moment {d} (l m : Vec d) (η σ2 : ℝ) : Vec d := fun i =>
 (1-2*η*l i+2*η^2*(l i)^2)*m i+η^2*l i*(dot l m+σ2)
def gammaOpt (a b : ℝ) := 1-a/b
theorem gamma_range (a b : ℝ) (ha : 1<a) (hab : a<b) (hb : b≤2*a) :
 0<gammaOpt a b ∧ gammaOpt a b≤1/2 := by
 have hp : 0<b := by linarith
 unfold gammaOpt; constructor <;> (field_simp; linarith)
def moving (old x weight : ℝ) := old+weight*(x-old)
theorem mean_step (n total x : ℝ) (hn : 0<n) :
 moving (total/n) x (1/(n+1))=(total+x)/(n+1) := by
 unfold moving; field_simp; ring
end
end Recurrent.Anytime
