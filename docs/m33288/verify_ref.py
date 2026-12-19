#!/usr/bin/env python3
"""INDEPENDENT verification of the oblate-spheroid spreading reference (R1).

Independent of the in-repo tensorbem.analytic implementation. Two checks:

  (A) Own closed-form evaluation of the Smythe oblate formula
      kappa = 4*pi*b*e / arctan(e*b/a),  e = sqrt(1-a^2/b^2)
      (b = equatorial semi-axis, a = polar semi-axis, a < b).
      Confirms the reference value is correctly derived from the formula.

  (B) Physical-limit checks -- known physics, independent of the formula:
        sphere limit   a -> b : kappa -> 4*pi*b
        thin-disc limit a -> 0 : kappa -> 8*b
      The thin-disc limit is the discriminating test: the *wrong* argument
      arctan(e) would give 16*b (factor 2 too large); the correct
      arctan(e*b/a) gives 8*b.  Passing (B) proves the in-repo formula is
      the correct Smythe form, hence the reference value is sound.

Literature anchor: Smythe, "Static and Dynamic Electricity", 3rd ed.,
Sec. 5.10 (cited in the in-repo docstring); Landau & Lifshitz,
"Electrodynamics of Continuous Media", Sec. 3.
"""
import math

b = 1.0   # equatorial semi-axis
a = 0.3   # polar semi-axis (a < b, oblate)
sigma = 3.5
phi = -1.0
ref = 9.468066325291261

# ---------------------------------------------------------------- (A)
e = math.sqrt(1.0 - (a / b) ** 2)
kappa_A = 4.0 * math.pi * b * e / math.atan(e * b / a)
print(f"[A] own closed form:  e={e:.12f}  e*b/a={e*b/a:.12f}")
print(f"[A] kappa = {kappa_A:.12f} m   (ref {ref:.12f}, rel {abs(kappa_A-ref)/ref:.2e})")
print(f"[A] I = sigma*kappa*phi = {sigma*kappa_A*phi:.12f} A")
print(f"[A] R = 1/(sigma*|kappa|) = {1.0/(sigma*abs(kappa_A)):.12f} ohm")
# The task-spec locator text reads atan(e*b/1) [i.e. /1, not /a]. Show that
# variant does NOT reproduce 9.468066, confirming the /a (=/0.3) form is right.
kappa_bad = 4.0 * math.pi * b * e / math.atan(e * b / 1.0)
print(f"[A] (typo variant atan(e*b/1)) kappa = {kappa_bad:.6f}  <- does NOT match ref")

# ---------------------------------------------------------------- (B)
def kappa_oblate(b, a):
    e = math.sqrt(1.0 - (a / b) ** 2)
    if e < 1e-12:
        return 4.0 * math.pi * b
    return 4.0 * math.pi * b * e / math.atan(e * b / a)

k_sphere = kappa_oblate(1.0, 0.999999)
k_disc = kappa_oblate(1.0, 1e-6)
ok_sphere = abs(k_sphere - 4 * math.pi) < 1e-3
ok_disc = abs(k_disc - 8.0) < 1e-3
print(f"[B] sphere limit (a->b):   kappa={k_sphere:.6f}  expect 4*pi={4*math.pi:.6f}  "
      f"{'OK' if ok_sphere else 'FAIL'}")
print(f"[B] thin-disc limit (a->0): kappa={k_disc:.6f}  expect 8*b=8  "
      f"{'OK' if ok_disc else 'FAIL'}")

# ---------------------------------------------------------------- summary
okA = abs(kappa_A - ref) / ref < 1e-9
print("\n=== SUMMARY ===")
print(f"[A] own closed form matches reference: {okA}")
print(f"[B] physical limits correct: {ok_sphere and ok_disc}")
print(f"INDEPENDENT REF CHECK: {'PASS' if (okA and ok_sphere and ok_disc) else 'FAIL'}")
