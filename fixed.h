// fixed.h — Q16.16 signed fixed-point, int64 accumulators, deterministic rounding.
//
// Every operation here is integer-only and defined bit-exactly, so the result is
// invariant across compilers and across -O0/-O3/-ffast-math/-march=native. This is
// the N1/N2/N5 removal from the determinism spec (float non-associativity, libm
// transcendentals, platform float all eliminated).
#pragma once
#include <cstdint>

namespace fx {

typedef int32_t  q16;   // Q16.16 value
typedef int64_t  acc;   // 48.16 accumulator

static const int FRAC = 16;
static const q16 ONE  = 1 << FRAC;

static inline q16 from_int(int v)      { return (q16)(v << FRAC); }
static inline q16 sat32(acc a) {
    // Saturating narrow from the 64-bit accumulator back to Q16.16.
    const acc MAX = 0x7fffffffLL, MIN = -0x80000000LL;
    if (a > MAX) return (q16)MAX;
    if (a < MIN) return (q16)MIN;
    return (q16)a;
}

// Multiply two Q16.16 values -> Q16.16, with round-half-to-even on the narrowing
// shift. Round-half-to-even (banker's rounding) is chosen so no implementation can
// pick its own rounding and diverge.
static inline q16 mul(q16 x, q16 y) {
    acc p = (acc)x * (acc)y;            // Q32.32 in 64 bits
    // Shift right by FRAC with round-half-to-even.
    acc shifted = p >> FRAC;            // arithmetic shift (floor toward -inf)
    acc rem     = p & ((1LL << FRAC) - 1);
    acc half    = 1LL << (FRAC - 1);
    if (rem > half || (rem == half && (shifted & 1)))
        shifted += 1;
    return sat32(shifted);
}

static inline q16 add(q16 x, q16 y)    { return sat32((acc)x + (acc)y); }
static inline q16 sub(q16 x, q16 y)    { return sat32((acc)x - (acc)y); }

// Narrow an int64 accumulator (already in Q16.16 units) with saturation.
static inline q16 narrow(acc a)        { return sat32(a); }

// ---- Consensus transcendental LUT ----
// tanh over the quantized input domain [-4, +4) in Q16.16, 256 entries, with a
// fixed linear interpolation rule. In production these table values become a
// versioned consensus parameter hashed into the epoch (BPP9000's trit-LUT
// philosophy). Here they are computed once at static-init from a *rational*
// (integer) approximation so the table itself is platform-independent too.
struct Tanh {
    q16 tbl[257];
    Tanh() {
        // Rational tanh approximation: t(x) ~= x*(27+x^2)/(27+9x^2), clamped.
        // Evaluated in Q16.16 integer arithmetic so the table is bit-identical
        // everywhere (no libm, no float).
        for (int i = 0; i <= 256; ++i) {
            // x in [-4,4): x = (i/256)*8 - 4
            acc x = ((acc)i * (8 << FRAC)) / 256 - (4 << FRAC); // Q16.16
            acc x2 = ( (x*x) >> FRAC );                          // x^2 Q16.16
            acc num = (acc)mul((q16)x, sat32((27<<FRAC) + x2));  // x*(27+x^2)
            acc den = (27<<FRAC) + 9*x2;                         // 27+9x^2
            acc val = (num << FRAC) / den;                       // Q16.16 divide
            if (val >  ONE) val =  ONE;
            if (val < -ONE) val = -ONE;
            tbl[i] = (q16)val;
        }
    }
    // Look up tanh(x) with linear interpolation between table entries.
    q16 operator()(q16 x) const {
        acc lo = -(4 << FRAC), hi = (4 << FRAC);
        if (x <= lo) return tbl[0];
        if (x >= hi) return tbl[256];
        // Fractional table index in Q16.16: t = (x-lo)/(hi-lo) * 256, kept in fixed point
        // so idx = t>>FRAC is the entry and frac = low bits drive the interpolation.
        acc t    = ((acc)(x - lo) * 256 * ONE) / (hi - lo); // Q16.16 index in [0,256)
        acc idx  = t >> FRAC;
        acc frac = t & ((1LL << FRAC) - 1);
        if (idx >= 256) { idx = 255; frac = (1LL << FRAC) - 1; }
        q16 a = tbl[idx], b = tbl[idx+1];
        return add(a, (q16)(( (acc)(b - a) * frac ) >> FRAC));
    }
};

static const Tanh TANH;

// Trinary activation: tanh(U) thresholded to {-1,0,+1} at +/- 0.5.
static inline int to_trit(q16 u) {
    q16 a = TANH(u);
    q16 thr = ONE / 2;
    if (a >=  thr) return  1;
    if (a <= -thr) return -1;
    return 0;
}

} // namespace fx
