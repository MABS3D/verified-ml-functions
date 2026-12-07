import Papers.MultiEpochSGD.Lean.MultiEpochSpectralRiskBounds
import Papers.MultiEpochSGD.Lean.MultiEpochSpectralLowRegime
namespace Recurrent.MultiEpoch
noncomputable section
open Real Finset Filter
open scoped BigOperators Topology

/-- Two-sided asymptotic bounds by fixed strictly positive constants. -/
def comparable (f g : ℕ→ℝ) := ∃ l>0,∃ U>0,∀ᶠ n in atTop,l*g n ≤ f n ∧ f n ≤ U*g n

namespace SpectralShape
variable {a q : ℝ} (s : SpectralShape a q)
def highC (c u : ℝ) := (1+2*((a/q)^(a/q)/(u*c/(2*s.J))^(a/q)))+(1/2:ℝ)^(1-a)/(a-1)
def lowC (a b D : ℝ) := b/2*(2*b)^(-a)*exp (-2*(2*D*(b/2)^(-a)))
theorem highC_pos {c u : ℝ} (cp : 0<c) (up : 0<u) : 0<s.highC c u:=by
  have qp:=zero_lt_one.trans s.exponent;have ap:=zero_lt_one.trans s.ae;have Jp:=zero_lt_one.trans_le s.factor
  unfold highC;positivity [sub_pos.mpr s.ae]
theorem lowC_pos (a D : ℝ) {b : ℝ} (bp : 0<b) : 0<lowC a b D:=by unfold lowC;positivity
theorem laws (K N d : ℕ→ℕ) (M : ℕ→ℝ) {u D : ℝ} (up : 0<u) (dp : 0<D)
    (top : Tendsto M atTop atTop) (nt : Tendsto N atTop atTop) (room : dimensionalRoom d M)
    (bounds : ∀ᶠ j in atTop,u*(M j)^a ≤ (K j:ℝ)*N j ∧ u*(M j)^a ≤ (N j:ℝ)*s.B (M j) ∧
      ((K j:ℝ)*N j ≤ D*(M j)^a ∨ (N j:ℝ)*s.B (M j) ≤ D*(M j)^a)) :
    comparable (fun j=>s.risk (d j) (K j) (N j)) (fun j=>(M j)^(1-a)) :=by
  obtain ⟨b,bp,rm⟩:=room
  let r:=min b (1/2);have rp:0<r:=lt_min bp (by norm_num)
  have r1:2*r ≤ 1:=by linarith only [min_le_right b (1/2:ℝ)]
  obtain ⟨c,cp,norm⟩:=s.norm_bounds
  refine ⟨lowC a r D,lowC_pos _ _ rp,s.highC c u,s.highC_pos cp up,?_⟩
  have NR:Tendsto (fun j=>(N j:ℝ)) atTop atTop:=tendsto_natCast_atTop_atTop.comp nt
  filter_upwards [top.eventually_ge_atTop 2,top.eventually_ge_atTop (2/r),rm,
    nt.eventually_gt_atTop 0,NR.eventually_ge_atTop (2*(2*D*(r/2)^(-a))),bounds] with j m L dim n big H
  have mp:0<M j:=by linarith
  have dr:2*r*M j ≤ d j:=le_trans (by nlinarith only [mul_le_mul_of_nonneg_right (min_le_left b (1/2:ℝ)) mp.le]) dim
  have dn:0<d j:=by exact_mod_cast (mul_pos (by positivity : 0<2*r) mp).trans_le dr
  obtain ⟨cl,cu⟩:=norm (d j) dn
  have long:2 ≤ r*M j:=by rw [div_le_iff₀ rp] at L;linarith
  exact ⟨s.risk_lower mp rp r1 dp dr long n dn cu big H.2.2,s.risk_upper m cp up cl H.1 H.2.1⟩

theorem fresh_antitone (d : ℕ) : Antitone (s.risk d 1):=by
  intro i j ij;change catRisk _ _ _ _ 1 j ≤ catRisk _ _ _ _ 1 i
  rw [cat_one,cat_one];apply sum_le_sum;intro l hl
  have P:=s.prob_unit (mem_range.mp hl);have Z:=s.hit_unit l
  have H:=((mul_le_mul_of_nonneg_left Z.2 P.1).trans_eq (mul_one _)).trans P.2
  exact mul_le_mul_of_nonneg_left (pow_le_pow_of_le_one (sub_nonneg.mpr H) (sub_le_self 1 (mul_nonneg P.1 Z.1)) ij) (rpow_nonneg (idx_pos l).le _)
end SpectralShape

theorem pick_dilation {a C c : ℝ} (ha : 1<a) (cp : 0<c) : ∃ t≥(1:ℝ),C*t^(1-a)<c:=by
  have Z:= (tendsto_rpow_neg_atTop (sub_pos.mpr ha)).const_mul C
  have L:Tendsto (fun t : ℝ=>C*t^(1-a)) atTop (𝓝 0):=by simpa only [neg_sub,mul_zero] using Z
  exact ((eventually_ge_atTop (1:ℝ)).and (L.eventually_lt_const cp)).exists

namespace SpectralShape
variable {a q : ℝ} (s : SpectralShape a q)
theorem inverse_order (K N d : ℕ→ℕ) (M : ℕ→ℝ) (top : Tendsto M atTop atTop)
    (room : dimensionalRoom d M) (rate : comparable (fun j=>s.risk (d j) (K j) (N j)) (fun j=>(M j)^(1-a))) :
    comparable (fun j=>(s.crossing (d j) (K j) (N j):ℝ)) (fun j=>(M j)^a) :=by
  obtain ⟨A,Ap,C,Cp,band⟩:=rate
  obtain ⟨b,bp,rm⟩:=room
  let r:=min b (1/2);have rp:0<r:=lt_min bp (by norm_num)
  have r1:2*r ≤ 1:=by linarith only [min_le_right b (1/2:ℝ)]
  obtain ⟨c,cp,norm⟩:=s.norm_bounds
  let L:=lowC a r 1;let U:=s.highC c 1
  have Lp:0<L:=lowC_pos _ _ rp
  obtain ⟨S,S1,SU⟩:=pick_dilation (C:=U) s.ae Ap
  obtain ⟨R,R1,RU⟩:=pick_dilation (C:=C) s.ae Lp
  let h:=R⁻¹
  have Sp:=zero_lt_one.trans_le S1;have Rp:=zero_lt_one.trans_le R1
  have hp:0<h:=inv_pos.mpr Rp;have h1:h ≤ 1:=(inv_le_one₀ Rp).mpr R1
  have HL:C<L*h^(1-a):=by
    change C<L*(R⁻¹)^(1-a)
    rw [Real.inv_rpow Rp.le,←div_eq_mul_inv,lt_div_iff₀ (rpow_pos_of_pos Rp _)];exact RU
  have ap:=zero_lt_one.trans s.ae
  have ht:=top.const_mul_atTop hp
  have st:=top.const_mul_atTop Sp
  have Hpow: Tendsto (fun j=>(h*M j)^a) atTop atTop := (tendsto_rpow_atTop ap).comp ht
  let f:=fun j=>⌊(h*M j)^a⌋₊;let g:=fun j=>⌈(S*M j)^a⌉₊
  have ft:Tendsto f atTop atTop:=tendsto_nat_floor_atTop.comp Hpow
  have fr:Tendsto (fun j=>(f j:ℝ)) atTop atTop:=tendsto_natCast_atTop_atTop.comp ft
  refine ⟨h^a/2,half_pos (rpow_pos_of_pos hp _),S^a+1,by positivity,?_⟩
  filter_upwards [band,rm,top.eventually_ge_atTop 1,ht.eventually_ge_atTop (2/r),st.eventually_ge_atTop 2,
    Hpow.eventually_ge_atTop 2,ft.eventually_gt_atTop 0,fr.eventually_ge_atTop (2*(2*(1:ℝ)*(r/2)^(-a)))] with j B dim m long Sm Hp fn big
  have mp:=zero_lt_one.trans_le m
  have ms:1 ≤ S*M j:=one_le_mul_of_one_le_of_one_le S1 m
  have Z:0 ≤ M j^a:=rpow_nonneg mp.le a
  have dr:2*r*(h*M j) ≤ d j:=by
    have H:=mul_le_of_le_one_left mp.le h1
    exact (mul_le_mul_of_nonneg_left H (by positivity : 0 ≤ 2*r)).trans (le_trans (by nlinarith only [mul_le_mul_of_nonneg_right (min_le_left b (1/2:ℝ)) mp.le]) dim)
  have dn:0<d j:=by exact_mod_cast (mul_pos (by positivity : 0<2*r) (mul_pos hp mp)).trans_le dr
  have cl:=norm (d j) dn
  have fL:(f j:ℝ) ≤ (h*M j)^a:=Nat.floor_le (rpow_nonneg (mul_pos hp mp).le _)
  have gU:(S*M j)^a ≤ (g j:ℝ):=Nat.le_ceil _
  have V:=s.risk_lower (k:=1) (mul_pos hp mp) rp r1 (D:=1) zero_lt_one dr (by rw [div_le_iff₀ rp] at long;linarith)
    fn dn cl.2 big (Or.inl (by simpa only [Nat.cast_one,one_mul] using fL))
  have H:=s.risk_upper (k:=1) (n:=g j) (d:=d j) Sm cp (u:=1) zero_lt_one cl.1
    (by simpa only [Nat.cast_one,one_mul] using gU) (by simpa only [one_mul] using gU.trans (le_mul_of_one_le_right (Nat.cast_nonneg _) (s.b_one ms)))
  change L*(h*M j)^(1-a) ≤ s.risk (d j) 1 (f j) at V
  change s.risk (d j) 1 (g j) ≤ U*(S*M j)^(1-a) at H
  rw [Real.mul_rpow hp.le mp.le] at V;rw [Real.mul_rpow Sp.le mp.le] at H
  have Mpos:=rpow_pos_of_pos mp (1-a)
  have lo:s.risk (d j) (K j) (N j)<s.risk (d j) 1 (f j):=by
    apply B.2.trans_lt;exact (mul_lt_mul_of_pos_right HL Mpos).trans_le (by simpa only [mul_assoc] using V)
  have hi:s.risk (d j) 1 (g j) ≤ s.risk (d j) (K j) (N j):=by
    apply le_trans _ B.1
    exact H.trans (by simpa only [mul_assoc] using (mul_lt_mul_of_pos_right SU Mpos).le)
  have E:∃ i,s.risk (d j) 1 i ≤ s.risk (d j) (K j) (N j):=⟨_,hi⟩
  let m':=s.crossing (d j) (K j) (N j)
  have lower:f j<m':=by
    by_contra! hle
    exact (not_le_of_gt lo) ((s.fresh_antitone _ hle).trans (match_spec E).1)
  have upper:m' ≤ g j:=by
    classical
    change firstMatch _ _ ≤ _;rw [firstMatch,dif_pos E];exact Nat.find_min' E hi
  have fl:(h*M j)^a<(f j:ℝ)+1:=Nat.lt_floor_add_one _
  have gu:(g j:ℝ)<(S*M j)^a+1:=Nat.ceil_lt_add_one (rpow_nonneg (mul_pos Sp mp).le _)
  rw [Real.mul_rpow hp.le mp.le] at fl Hp
  rw [Real.mul_rpow Sp.le mp.le] at gu
  have mA:1 ≤ (M j)^a:=one_le_rpow m ap.le
  constructor
  · have H:(f j:ℝ) ≤ (m':ℝ):=by exact_mod_cast lower.le
    nlinarith only [fl,Hp,H]
  · have H:(m':ℝ) ≤ (g j:ℝ):=by exact_mod_cast upper
    nlinarith only [H,gu,mA]
end SpectralShape
end
end Recurrent.MultiEpoch
