import Papers.Shared.Lean.Basic
namespace Recurrent.ALM
noncomputable section
def comparable (tp sp tc sc : List UInt8) := tp=sp ∧ tc=sc
def logChunk (xs : List ℝ) := xs.sum
theorem join_chunk (a b : List ℝ) : logChunk (a++b)=logChunk a+logChunk b := by simp [logChunk]
def cell (p q : ℝ) := p*Real.log (p/q)
def binaryKL (p q : ℝ) := cell p q + cell (1-p) (1-q)
def debias (p boundary : ℝ) := p*boundary
theorem valid_debias (p s : ℝ) (hp : 0≤p) (hs : 0≤s) (hu : s≤1) :
 0≤debias p s ∧ debias p s≤p := ⟨mul_nonneg hp hs, mul_le_of_le_one_right hp hu⟩
theorem binary_self (p : ℝ) (hp : 0<p) (hu : p<1) : binaryKL p p=0 := by
 simp [binaryKL,cell,ne_of_gt hp,ne_of_gt (sub_pos.mpr hu)]
end
end Recurrent.ALM
