"""First-order check of the current-mode bandgap, with a textbook VBE model.

    python design/bandgap.py

VBE at 27 C is the unknown: read it from your Spectre operating point.
Assumes an ideal op-amp, ideal mirrors and temperature-independent resistors.
"""
import math

K_Q = 8.617e-5
T0 = 300.15
EG = 1.17        # extrapolated bandgap voltage, V
ETA = 3.5        # temperature exponent of saturation current
N = 8
UNIT = 5.4e3     # unit resistor


def bandgap(t, vbe0, u1=2, u2=20, u3=10, vos=0.0):
    """Return (vref, vbe, iptat, itotal). u1..u3 are unit-resistor counts.

    vos is the op-amp offset, in the direction that raises the PTAT current.
    """
    vt = K_Q * t
    ip = (vt * math.log(N) + vos) / (u1 * UNIT)
    ip0 = K_Q * T0 * math.log(N) / (u1 * UNIT)
    vbe = (EG * (1 - t / T0) + vbe0 * t / T0
           - ETA * vt * math.log(t / T0) + vt * math.log(ip / ip0))
    i = ip + vbe / (u2 * UNIT)
    return i * u3 * UNIT, vbe, ip, i


def tempco(vbe0, **kw):
    v = [bandgap(273.15 + c, vbe0, **kw)[0] for c in range(-40, 126, 5)]
    return (max(v) - min(v)) / bandgap(T0, vbe0, **kw)[0] / 165 * 1e6


if __name__ == "__main__":
    print("VBE27   R2/R1=10: Vref   TC      best R2/R1  Vref   TC")
    for vbe0 in (0.62, 0.65, 0.68, 0.71, 0.74):
        best = min((u / 10 for u in range(150, 261)), key=lambda u: tempco(vbe0, u2=u))
        print(f"{vbe0:.2f}   {bandgap(T0, vbe0)[0]:18.4f} {tempco(vbe0):5.0f}"
              f"   {best/2:9.2f}  {bandgap(T0, vbe0, u2=best)[0]:.4f} {tempco(vbe0, u2=best):4.0f}")
    print("\n  T      Vref    VBE    Iptat    Itotal   (VBE27 = 0.68)")
    for c in (-40, 27, 125):
        v, vbe, ip, i = bandgap(273.15 + c, 0.68)
        print(f"{c:4d}  {v:.4f}  {vbe:.3f}  {ip*1e6:5.2f}uA  {i*1e6:5.2f}uA")
    d = bandgap(T0, 0.68, vos=1e-3)[0] - bandgap(T0, 0.68)[0]
    print(f"\n1 mV of op-amp offset moves Vref by {d*1e3:.1f} mV")
