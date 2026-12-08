import Mathlib.Data.Nat.ChineseRemainder
import Mathlib.Data.ZMod.Basic
import Mathlib.Algebra.Field.ZMod
import Mathlib.Tactic

/-! The exact integer specification of the frozen core in §3.2 and Appendix A. -/

namespace ArithmeticResidualBlocks

def primes : List ℕ := [7, 11, 13, 17, 19, 23]
def period : ℕ := primes.prod

theorem period_eq : period = 7436429 := by decide

theorem pairwise_primes : primes.Pairwise Nat.Coprime := by decide

theorem prime_of_mem {p : ℕ} (h : p ∈ primes) : p.Prime := by
  simp [primes] at h
  rcases h with rfl | rfl | rfl | rfl | rfl | rfl <;> decide

def encode (x p : ℕ) : ℕ := x % p

def decodeFrom (lanes : List ℕ) (co : lanes.Pairwise Nat.Coprime) (r : ℕ → ℕ) : ℕ :=
  Nat.chineseRemainderOfList r id lanes co

theorem decodeFrom_exact (lanes : List ℕ) (co : lanes.Pairwise Nat.Coprime)
    (hnz : ∀ p ∈ lanes, p ≠ 0) (r : ℕ → ℕ) (n : ℕ)
    (hn : n < lanes.prod) (hr : ∀ p ∈ lanes, n ≡ r p [MOD p]) :
    decodeFrom lanes co r = n := by
  have hb : decodeFrom lanes co r < lanes.prod := by
    simpa [decodeFrom] using Nat.chineseRemainderOfList_lt_prod r id lanes co hnz
  have hm : n ≡ decodeFrom lanes co r [MOD lanes.prod] := by
    simpa [decodeFrom] using Nat.chineseRemainderOfList_modEq_unique r id lanes co hr
  change n % lanes.prod = decodeFrom lanes co r % lanes.prod at hm
  exact (Nat.mod_eq_of_lt hb).symm.trans (hm.symm.trans (Nat.mod_eq_of_lt hn))

def decode (r : ℕ → ℕ) : ℕ := decodeFrom primes pairwise_primes r

theorem decode_encode {n : ℕ} (h : n < period) : decode (encode n) = n :=
  decodeFrom_exact primes pairwise_primes (fun _ hp => (prime_of_mem hp).ne_zero)
    (encode n) n h (fun p _ => (Nat.mod_mod n p).symm)

theorem encode_unique {a b : ℕ} (ha : a < period) (hb : b < period)
    (h : ∀ p ∈ primes, encode a p = encode b p) : a = b := by
  have hm : a ≡ b [MOD period] := by
    simpa [period] using (Nat.modEq_list_map_prod_iff (s := id) pairwise_primes).2 h
  change a % period = b % period at hm
  exact (Nat.mod_eq_of_lt ha).symm.trans (hm.trans (Nat.mod_eq_of_lt hb))

/-- Appendix A, positions in least-significant-first order. -/
def decimalValue : List ℕ → ℕ
  | [] => 0
  | d :: ds => d + 10 * decimalValue ds

def digitResidue (p : ℕ) : List ℕ → ℕ
  | [] => 0
  | d :: ds => (d + (10 % p) * digitResidue p ds) % p

theorem digitResidue_eq (p : ℕ) (digits : List ℕ) :
    digitResidue p digits = encode (decimalValue digits) p := by
  induction digits with
  | nil => simp [digitResidue, decimalValue, encode]
  | cons d ds ih =>
    simp only [digitResidue, decimalValue, ih, encode]
    conv_lhs => rw [Nat.add_mod, ← Nat.mul_mod]
    rw [← Nat.add_mod]

def coefficient (p k : ℕ) : ℕ := 10 ^ k % p

def coefficientDot (p : ℕ) : ℕ → List ℕ → ℕ
  | _, [] => 0
  | k, d :: ds => coefficient p k * d + coefficientDot p (k + 1) ds

theorem coefficientDot_modEq (p k : ℕ) (digits : List ℕ) :
    coefficientDot p k digits ≡ 10 ^ k * decimalValue digits [MOD p] := by
  induction digits generalizing k with
  | nil => simp [coefficientDot, decimalValue, Nat.ModEq]
  | cons d ds ih =>
    have hc : coefficient p k ≡ 10 ^ k [MOD p] := Nat.mod_mod _ _
    have hm := (hc.mul (Nat.ModEq.refl d)).add (ih (k + 1))
    have he : 10 ^ k * d + 10 ^ (k + 1) * decimalValue ds =
        10 ^ k * (d + 10 * decimalValue ds) := by
      rw [pow_succ]
      ring
    rw [he] at hm
    exact hm

theorem coefficientDot_exact (p : ℕ) (digits : List ℕ) :
    coefficientDot p 0 digits % p = encode (decimalValue digits) p := by
  have h := coefficientDot_modEq p 0 digits
  simpa [Nat.ModEq, encode] using h

def digitAt (n k : ℕ) : ℕ := n / 10 ^ k % 10

def decimalDigits : ℕ → ℕ → List ℕ
  | 0, _ => []
  | k + 1, n => n % 10 :: decimalDigits k (n / 10)

theorem decimalDigits_exact (k n : ℕ) (hn : n < 10 ^ k) :
    decimalValue (decimalDigits k n) = n := by
  induction k generalizing n with
  | zero =>
    have : n = 0 := by simp at hn; omega
    simp [decimalValue, decimalDigits, this]
  | succ k ih =>
    have hb : n / 10 < 10 ^ k := by
      apply (Nat.div_lt_iff_lt_mul (by decide : 0 < 10)).2
      simpa [pow_succ] using hn
    rw [decimalDigits, decimalValue, ih _ hb]
    exact Nat.mod_add_div n 10

def goodLanes (b : ℕ) := primes.filter (fun p => decide (b % p ≠ 0))
def missingLanes (b : ℕ) := primes.filter (fun p => !decide (b % p ≠ 0))

theorem filter_partition_product (l : List ℕ) (f : ℕ → Bool) :
    (l.filter f).prod * (l.filter (fun p => !(f p))).prod = l.prod := by
  induction l with
  | nil => simp
  | cons p l ih =>
    cases hp : f p with
    | false =>
      simp only [List.filter_cons, hp, Bool.not_false, Bool.false_eq_true, if_false, if_true,
        List.prod_cons]
      rw [mul_left_comm, ih]
    | true =>
      simp only [List.filter_cons, hp, Bool.not_true, Bool.false_eq_true, if_false, if_true,
        List.prod_cons]
      rw [Nat.mul_assoc, ih]

theorem lane_products (b : ℕ) : (goodLanes b).prod * (missingLanes b).prod = period := by
  simpa [goodLanes, missingLanes, period] using
    filter_partition_product primes (fun p => decide (b % p ≠ 0))

theorem missing_product_dvd (b : ℕ) : (missingLanes b).prod ∣ b := by
  have co : (missingLanes b).Pairwise Nat.Coprime :=
    pairwise_primes.sublist List.filter_sublist
  have hh : b ≡ 0 [MOD ((missingLanes b).map id).prod] := by
    apply (Nat.modEq_list_map_prod_iff (s := id) co).2
    intro p hp
    simpa [missingLanes, Nat.ModEq] using (List.mem_filter.mp hp).2
  simpa using Nat.modEq_zero_iff_dvd.mp hh

/-- The bound justifying partial CRT even for divisors that cancel several lanes. -/
theorem quotient_lt_good_product {a b q : ℕ} (ha : a < period) (hb : 0 < b)
    (hq : q * b = a) : q < (goodLanes b).prod := by
  have hdle : (missingLanes b).prod ≤ b := Nat.le_of_dvd hb (missing_product_dvd b)
  have hlt : q * (missingLanes b).prod < (goodLanes b).prod * (missingLanes b).prod := calc
    q * (missingLanes b).prod ≤ q * b := Nat.mul_le_mul_left q hdle
    _ = a := hq
    _ < (goodLanes b).prod * (missingLanes b).prod := (lane_products b).symm ▸ ha
  exact lt_of_mul_lt_mul_right hlt (Nat.zero_le _)

def modularQuotient (a b p : ℕ) : ℕ :=
  if hp : p.Prime then
    letI : Fact p.Prime := ⟨hp⟩
    ((a : ZMod p) / (b : ZMod p)).val
  else 0

theorem modularQuotient_exact {a b q p : ℕ} (hp : p.Prime) (hb : b % p ≠ 0)
    (hq : q * b = a) : modularQuotient a b p = q % p := by
  letI : Fact p.Prime := ⟨hp⟩
  have hbn : (b : ZMod p) ≠ 0 := by
    intro h
    apply hb
    exact Nat.dvd_iff_mod_eq_zero.mp ((ZMod.natCast_eq_zero_iff b p).mp h)
  simp only [modularQuotient, dif_pos hp]
  rw [← hq, Nat.cast_mul, mul_div_cancel_right₀ _ hbn, ZMod.val_natCast]

def partialQuotient (a b : ℕ) : ℕ :=
  decodeFrom (goodLanes b) (pairwise_primes.sublist List.filter_sublist)
    (modularQuotient a b)

theorem partialQuotient_exact {a b q : ℕ} (ha : a < period) (hb : 0 < b)
    (hq : q * b = a) : partialQuotient a b = q := by
  apply decodeFrom_exact
  · exact fun _ hp => (prime_of_mem (List.mem_filter.mp hp).1).ne_zero
  · exact quotient_lt_good_product ha hb hq
  · intro p hp
    have hp' : p ∈ primes ∧ b % p ≠ 0 := by simpa [goodLanes] using hp
    rw [modularQuotient_exact (prime_of_mem hp'.1) hp'.2 hq]
    exact (Nat.mod_mod q p).symm

def repairDivision (a b : ℕ) : ℕ → ℕ := encode (partialQuotient a b)

theorem repairDivision_exact {a b q : ℕ} (ha : a < period) (hb : 0 < b)
    (hq : q * b = a) : repairDivision a b = encode q := by
  simp [repairDivision, partialQuotient_exact ha hb hq]

inductive Operation
  | add | sub | mul | div
  deriving DecidableEq, Repr

structure Equation where
  left : ℕ
  op : Operation
  right : ℕ
  deriving DecidableEq, Repr

def Equation.validDomain (e : Equation) : Prop :=
  e.left < period ∧ e.right < period ∧
    match e.op with
    | .add => e.left + e.right < period
    | .sub => e.right ≤ e.left
    | .mul => e.left * e.right < period
    | .div => 0 < e.right ∧ e.right ∣ e.left

instance (e : Equation) : Decidable e.validDomain := by
  cases e with
  | mk a op b => cases op <;> unfold Equation.validDomain <;> infer_instance

def Equation.value (e : Equation) : ℕ :=
  match e.op with
  | .add => e.left + e.right
  | .sub => e.left - e.right
  | .mul => e.left * e.right
  | .div => e.left / e.right

def Equation.residue (e : Equation) (p : ℕ) : ℕ :=
  let a := encode e.left p
  let b := encode e.right p
  match e.op with
  | .add => (a + b) % p
  | .sub => (a + p - b) % p
  | .mul => (a * b) % p
  | .div => repairDivision e.left e.right p

def guardedCore (e : Equation) : Option ℕ :=
  if e.validDomain then some (decode e.residue) else none

theorem sub_residue {a b p : ℕ} (h : b ≤ a) (hp : 0 < p) :
    (a % p + p - b % p) % p = (a - b) % p := by
  have h' : (a - b + b) % p = a % p := by rw [Nat.sub_add_cancel h]
  rw [Nat.add_mod] at h'
  have ha := Nat.mod_lt a hp
  have hb := Nat.mod_lt b hp
  have hc := Nat.mod_lt (a - b) hp
  have hh : (a - b) % p + b % p < 2 * p := by omega
  by_cases hs : (a - b) % p + b % p < p
  · rw [Nat.mod_eq_of_lt hs] at h'
    have he : a % p + p - b % p = (a - b) % p + p := by omega
    rw [he, Nat.add_mod_right, Nat.mod_mod]
  · have he : (a - b) % p + b % p = ((a - b) % p + b % p - p) + p := by omega
    rw [he, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)] at h'
    have he' : a % p + p - b % p = (a - b) % p := by omega
    rw [he', Nat.mod_mod]

theorem guardedCore_exact (e : Equation) :
    guardedCore e = if e.validDomain then some e.value else none := by
  unfold guardedCore
  split
  · rename_i h
    congr 1
    apply decodeFrom_exact _ _ (fun _ hp => (prime_of_mem hp).ne_zero)
    · obtain ⟨a, op, b⟩ := e
      cases op <;> simp only [Equation.value, Equation.validDomain] at h ⊢
      · exact h.2.2
      · exact (Nat.sub_le ..).trans_lt h.1
      · exact h.2.2
      · exact (Nat.div_le_self ..).trans_lt h.1
    · intro p hp
      change e.value % p = e.residue p % p
      obtain ⟨a, op, b⟩ := e
      cases op <;> simp only [Equation.value, Equation.residue, Equation.validDomain, encode,
        Nat.mod_mod] at h ⊢
      · exact Nat.add_mod ..
      · exact (sub_residue h.2.2 (prime_of_mem hp).pos).symm
      · exact Nat.mul_mod ..
      · have he := Nat.div_mul_cancel h.2.2.2
        simp [repairDivision, partialQuotient_exact h.1 h.2.2.1 he, encode]
  · rfl

end ArithmeticResidualBlocks
