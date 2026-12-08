import Papers.Shared.Lean.Uncertainty
import Papers.HRMerge.Lean.Diagnostics

/-! Finite posterior version of the EU identities in §3 and Appendix A. -/

namespace EpistemicDistillation
open Uncertainty
open scoped BigOperators
noncomputable section

def targetAverage {M Y : Type*} [Fintype M] (w : M → ℝ) (law : M → Y → ℝ) : Y → ℝ :=
  mixture w law

def targetEU {M Y : Type*} [Fintype M] [Fintype Y] (w : M → ℝ) (law : M → Y → ℝ) : ℝ :=
  mutualInformation w law

theorem targetEU_eq_kl {M Y : Type*} [Fintype M] [Fintype Y] (w : M → ℝ) (law : M → Y → ℝ) :
    targetEU w law = mean w (fun m => kl (law m) (targetAverage w law)) :=
  mutual_eq_mean_kl w law

theorem target_upper_bound {M Y : Type*} [Fintype M] [Fintype Y]
    (w : M → ℝ) (law : M → Y → ℝ) (proxy : Y → ℝ)
    (hw : ∀ i, 0 ≤ w i) (hs : ∑ i, w i = 1) (hl : ∀ i j, 0 < law i j)
    (hp : ∀ j, 0 < proxy j) (hn : ∀ i, ∑ j, law i j = 1) (hpn : ∑ j, proxy j = 1) :
    targetEU w law ≤ mean w (fun i => kl (law i) proxy) := by
  rw [targetEU_eq_kl]
  exact mixture_minimizes_mean_kl w law proxy hw hs hl hp hn hpn

def draftMixture {Y : Type*} {k : ℕ} (draft : Fin k → Y → ℝ) : Y → ℝ :=
  mixture (uniform k) draft

def varianceProxy {Y : Type*} [Fintype Y] {k : ℕ} (draft : Fin k → Y → ℝ) : ℝ :=
  mutualInformation (uniform k) draft

def biasProxy {Y : Type*} [Fintype Y] {k : ℕ} (draft : Fin k → Y → ℝ) (teacher : Y → ℝ) : ℝ :=
  kl (draftMixture draft) teacher

theorem bias_variance {Y : Type*} [Fintype Y] {k : ℕ} (draft : Fin k → Y → ℝ) (teacher : Y → ℝ) :
    mean (uniform k) (fun i => kl (draft i) teacher) = varianceProxy draft + biasProxy draft teacher :=
  mean_kl_split _ _ _

def posteriorProxyError {M : Type*} [Fintype M] {k : ℕ}
    (w : M → ℝ) (test : M → ℝ) (draftTest : Fin k → ℝ) : ℝ :=
  |mean w test - mean (uniform k) draftTest|

def osdObjective {X M Y : Type*} [Fintype X] [Fintype M] [Fintype Y]
    (wx : X → ℝ) (wm : M → ℝ) (teacher : X → M → Y → ℝ) (student : X → Y → ℝ) : ℝ :=
  mean wx (fun x => mean wm (fun m => kl (teacher x m) (student x)))

def lowRankPerturbation {out input rank : ℕ} (base : Recurrent.Mat out input)
    (b : Recurrent.Mat out rank) (a : Recurrent.Mat rank input) (scale : ℝ) : Recurrent.Mat out input :=
  fun i j => base i j + scale * ∑ k, b i k * a k j

def groupDrafts {g s y : ℕ} (draft : Fin g → Fin s → Recurrent.Vec y) : Fin g → Recurrent.Vec y :=
  fun i => mixture (uniform s) (draft i)

def rmse {m : ℕ} (truth estimate : Recurrent.Vec m) : ℝ :=
  Real.sqrt (mean (uniform m) (fun i => (truth i - estimate i) ^ 2))

abbrev rankFidelity := @HRMerge.spearman

def logisticCalibration (weight bias score : ℝ) : ℝ := Recurrent.sigmoid (weight * score + bias)

def brier {m : ℕ} (label probability : Recurrent.Vec m) : ℝ :=
  mean (uniform m) (fun i => (label i - probability i) ^ 2)

def calibrationError {n bins : ℕ} (observed : Recurrent.Vec n) (prediction : Recurrent.Vec n)
    (groups : Fin bins → Finset (Fin n)) : ℝ :=
  ∑ b, ((groups b).card : ℝ) / n *
    |(∑ i ∈ groups b, observed i) / (groups b).card - (∑ i ∈ groups b, prediction i) / (groups b).card|

def draftBudget (partitions perPartition : ℕ) : ℕ := partitions * perPartition

def inferenceCost (draftPasses draftSize proxyPasses proxySize : ℕ) : ℕ :=
  draftPasses * draftSize + proxyPasses * proxySize

def relativeInferenceCost (cost baseline : ℕ) : ℝ := (cost : ℝ) / baseline

theorem reported_lightweight_inference_cost :
    inferenceCost 6 1 1 8 = 14 ∧ relativeInferenceCost (inferenceCost 6 1 1 8) (3 * 8) = 7 / 12 := by
  norm_num [inferenceCost, relativeInferenceCost]

def concordance {n : ℕ} (estimate truth : Recurrent.Vec n) : ℝ :=
  let w := uniform n
  2 * covariance w estimate truth /
    (populationVariance w estimate + populationVariance w truth + (mean w estimate - mean w truth) ^ 2)

def partitionDraftLaw {s m y : ℕ} (draft : Fin s → Fin m → Recurrent.Vec y) :
    Fin s × Fin m → Recurrent.Vec y :=
  fun i => draft i.1 i.2

def partitionEU {s m y : ℕ} (draft : Fin s → Fin m → Recurrent.Vec y) : ℝ :=
  mutualInformation (fun _ : Fin s × Fin m => (1 : ℝ) / draftBudget s m) (partitionDraftLaw draft)

end
end EpistemicDistillation
