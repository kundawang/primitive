#!/usr/bin/env python3
"""Independent reference for primitive's optional perceptual (Lab) score mode.

This script uses only the Python standard library and shares NO code with the
Go implementation. It exists so the hand-calculated numbers encoded in
primitive/score_test.go can be re-derived and reviewed independently.

Color-space definition (fixed, identical on both sides):
  * Inputs are 8-bit sRGB channels.
  * sRGB EOTF: linear = c/12.92 if c <= 0.04045 else ((c+0.055)/1.055)**2.4
  * linear sRGB -> XYZ with the D65 Bradford-adapted matrix
        X = 0.4124564 R + 0.3575761 G + 0.1804375 B
        Y = 0.2126729 R + 0.7151522 G + 0.0721750 B
        Z = 0.0193339 R + 0.1191920 G + 0.9503041 B
  * Reference white D65: (Xn, Yn, Zn) = (0.95047, 1.0, 1.08883)
  * CIE L*a*b* with f(t) = cbrt(t) for t > (6/29)^3 else t/(3*(29/3)^2)+4/29
  * Color difference: CIE76 DeltaE*ab = sqrt(dL^2 + da^2 + db^2)

The objective reported by the Go code is the RMS of DeltaE over all pixels.

The hand-check fixture is a 1x2 image:
    pixel 0 target T = (0,0,255) pure blue
    pixel 1 target W = (255,255,255) white (zero error once painted white)
Two candidate colors cover pixel 0 opaquely:
    A = (187,255,0)   B = (221,255,0)   (B is A with the red channel +34)
RGB squared distance prefers A; DeltaE76 prefers B -- the priority flips.

Run with:  python3 -S scripts/lab_reference.py
(-S keeps the stdlib-only script independent of any site-packages.)
"""

import math


def srgb_to_linear(c):
    c = c / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def rgb_to_lab(r, g, b):
    R, G, B = (srgb_to_linear(v) for v in (r, g, b))
    X = R * 0.4124564 + G * 0.3575761 + B * 0.1804375
    Y = R * 0.2126729 + G * 0.7151522 + B * 0.0721750
    Z = R * 0.0193339 + G * 0.1191920 + B * 0.9503041
    Xn, Yn, Zn = 0.95047, 1.0, 1.08883
    d = 6.0 / 29.0

    def f(t):
        return t ** (1.0 / 3.0) if t > d ** 3 else t / (3.0 * d * d) + 4.0 / 29.0

    fx, fy, fz = f(X / Xn), f(Y / Yn), f(Z / Zn)
    return 116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)


def de76_sq(c1, c2):
    L1, a1, b1 = rgb_to_lab(*c1)
    L2, a2, b2 = rgb_to_lab(*c2)
    return (L1 - L2) ** 2 + (a1 - a2) ** 2 + (b1 - b2) ** 2


def composite(dst, src8, sa, ma):
    """One channel, exact mirror of primitive.compositeByte (16-bit int math)."""
    m = 0xFFFF
    src = src8 * 0x101
    a = (m - sa * ma // m) * 0x101
    return (((dst * a + src * ma) // m) >> 8) & 0xFF


def draw_byte(dst, src8, alpha8, ma):
    """drawLines premultiplies the source color before source-over."""
    m = 0xFFFF
    sa = alpha8 * 0x101
    premult8 = ((src8 * 0x101) * sa // m) >> 8
    return composite(dst, premult8, sa, ma)


def draw_alpha_byte(dst_alpha8, alpha8, ma):
    """The alpha channel is blended with the (unpremultiplied) source alpha
    itself as its 'color': drawLines passes sa>>8 == alpha8 for that channel."""
    return composite(dst_alpha8, alpha8, alpha8 * 0x101, ma)


def flatten_byte(dst, src8, alpha8):
    """image.RGBA target pixels are unassociated: full-mask, unpremultiplied."""
    return composite(dst, src8, alpha8 * 0x101, 0xFFFF)


def main():
    W, T = (255, 255, 255), (0, 0, 255)
    A, B = (187, 255, 0), (221, 255, 0)

    print("== Lab values (must match TestLabConversions) ==")
    for name, c in (("T", T), ("W", W), ("A", A), ("B", B)):
        L, a, b = rgb_to_lab(*c)
        print("Lab(%-2s %s) = (%.10f, %.10f, %.10f)" % (name, c, L, a, b))

    print("\n== candidate scores on the 1x2 fixture (RMS over N=2) ==")
    for name, c in (("A", A), ("B", B)):
        dsq = de76_sq(T, c)
        print("%s: dE76^2 = %.10f  dE76 = %.10f  LabRMS = %.10f"
              % (name, dsq, math.sqrt(dsq), math.sqrt(dsq / 2)))

    print("\n== legacy RGB RMS (4 channels, /255), N=2 ==")
    for name, c in (("A", A), ("B", B)):
        s = sum((T[i] - c[i]) ** 2 for i in range(3))
        print("%s: %.10f   (lower wins; RGB prefers A)" % (name, math.sqrt(s / 8) / 255.0))

    print("\n== semi-transparent overlay: Color(200,30,70,a=128) over white ==")
    ov = tuple(draw_byte(W[k], (200, 30, 70)[k], 128, 0xFFFF) for k in range(3))
    oa = draw_alpha_byte(255, 128, 0xFFFF)
    print("painted pixel = %s alpha = %d (opaque canvas stays opaque)" % (ov, oa))
    dsq = de76_sq(T, ov)
    print("dE76 = %.10f  LabRMS(N=2) = %.10f" % (math.sqrt(dsq), math.sqrt(dsq / 2)))

    print("\n== transparent / half-transparent target flattening over white ==")
    print("fully transparent ->", tuple(flatten_byte(W[k], 0, 0) for k in range(3)))
    print("(10,20,30,a=128)  ->", tuple(flatten_byte(W[k], (10, 20, 30)[k], 128) for k in range(3)))


if __name__ == "__main__":
    main()
