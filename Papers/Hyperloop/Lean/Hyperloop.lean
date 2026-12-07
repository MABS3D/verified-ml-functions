import Papers.Shared.Lean.Basic
namespace Recurrent.Hyperloop
noncomputable section
open scoped BigOperators
abbrev Stream (n d : ℕ) := Fin n → Vec d
def expand {n d} (x : Vec d) : Stream n d := fun _ => x
def collapse {n d} (s : Stream n d) : Vec d := fun j => (∑ i, s i j) / n
theorem copy_mean {n d} (hn : 0 < n) (x : Vec d) : collapse (expand (n:=n) x) = x := by
  funext j
  simp [collapse,expand,ne_of_gt hn]
def fullRMS {n d} (s : Stream n d) (ε : ℝ) : Stream n d :=
  fun i j => s i j / Real.sqrt ((∑ k, dot (s k) (s k))/(n*d : ℕ)+ε)
def logits {n d} (z : Stream n d) (W : Fin n → Stream n d) (b : Vec n) (α : ℝ) : Vec n :=
  fun i => α*(∑ k, dot (W i k) (z k))+b i
def combine {n d} (pre : Vec n) (s : Stream n d) : Vec d := fun j => ∑ i, pre i*s i j
def boundary {n d} (s : Stream n d) (pre post res : Vec n) (e : Vec d)
    (F : Vec d → Vec d) : Stream n d :=
  let v := F (combine (fun i => sigmoid (pre i)) s)
  fun i j => sigmoid (res i)*s i j + 2*sigmoid (post i)*(v j+e j)
def effective (beginning middle loops ending : ℕ) := beginning+middle*loops+ending
theorem spec_depth : [1,2,3].map (fun k => effective 4 12 k 4) = [20,32,44] := rfl
def cosine {d} (x y : Vec d) := dot x y / Real.sqrt (dot x x * dot y y)
def hessianSum {rows d} (x : Fin rows → Vec d) : Mat d d :=
  fun i j => 2 * ∑ k, x k i * x k j
end
end Recurrent.Hyperloop
