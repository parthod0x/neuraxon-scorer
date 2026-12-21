// turboshake.h — self-contained TurboSHAKE128 (Keccak-p[1600,12] sponge).
//
// This is the permutation core of KangarooTwelve (same 12-round Keccak-p[1600],
// same round-constant window RC[12..23] that qubic/core's kangaroo_twelve.h uses).
// It is used here ONLY as a deterministic, integer-only KDF to derive genomes,
// mutations and PoW targets.
//
// PRODUCTION NOTE: Qubic consensus derives material with core's exact K12 *tree*
// wrapper (chunking at 8192 B + right_encode customization). All seeds in these
// prototypes are <= 96 bytes (single-chunk), but to byte-match consensus you would
// swap this KDF for core's KangarooTwelve(). The determinism property proven here
// (bit-identical output across compilers/optimization levels) is independent of
// which hash is used — that is the point of the exercise.
#pragma once
#include <cstdint>
#include <cstddef>
#include <cstring>

namespace ks {

// Round constants RC[12..23] of Keccak-f[1600] — the 12-round window used by
// Keccak-p[1600,12] / TurboSHAKE / K12. These match qubic/core's
// KeccakF1600RoundConstant0..10 exactly (verified against kangaroo_twelve.h).
static const uint64_t RC12[12] = {
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
    0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
    0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
    0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

static inline uint64_t rotl64(uint64_t x, unsigned n) {
    return (x << n) | (x >> (64u - n));
}

// Keccak-p[1600,12] on a 25-lane state (little-endian lanes).
static inline void keccak_p12(uint64_t s[25]) {
    static const unsigned rho[25] = {
         0,  1, 62, 28, 27, 36, 44,  6, 55, 20,  3, 10, 43,
        25, 39, 41, 45, 15, 21,  8, 18,  2, 61, 56, 14
    };
    static const unsigned pi[25] = {
         0,  6, 12, 18, 24,  3,  9, 10, 16, 22,  1,  7, 13,
        19, 20,  4,  5, 11, 17, 23,  2,  8, 14, 15, 21
    };
    for (int round = 0; round < 12; ++round) {
        // Theta
        uint64_t C[5], D[5];
        for (int x = 0; x < 5; ++x)
            C[x] = s[x] ^ s[x+5] ^ s[x+10] ^ s[x+15] ^ s[x+20];
        for (int x = 0; x < 5; ++x)
            D[x] = C[(x+4)%5] ^ rotl64(C[(x+1)%5], 1);
        for (int x = 0; x < 5; ++x)
            for (int y = 0; y < 5; ++y)
                s[x + 5*y] ^= D[x];
        // Rho + Pi
        uint64_t B[25];
        for (int i = 0; i < 25; ++i)
            B[pi[i]] = rotl64(s[i], rho[i]);
        // Chi
        for (int y = 0; y < 5; ++y)
            for (int x = 0; x < 5; ++x)
                s[x + 5*y] = B[x + 5*y] ^ ((~B[((x+1)%5) + 5*y]) & B[((x+2)%5) + 5*y]);
        // Iota
        s[0] ^= RC12[round];
    }
}

// TurboSHAKE128: capacity 256 bits -> rate = 168 bytes. Domain byte D in [0x01,0x7F].
// Absorb `in`, then squeeze `outLen` bytes into `out`.
static inline void turboshake128(const uint8_t* in, size_t inLen,
                                 uint8_t D, uint8_t* out, size_t outLen) {
    const size_t R = 168;
    uint64_t s[25];
    std::memset(s, 0, sizeof(s));
    uint8_t* sb = reinterpret_cast<uint8_t*>(s); // host is little-endian (x86-64)

    size_t off = 0;
    // Absorb full blocks.
    while (inLen - off >= R) {
        for (size_t i = 0; i < R; ++i) sb[i] ^= in[off + i];
        keccak_p12(s);
        off += R;
    }
    // Final block: remaining bytes, then domain byte, then pad10*1.
    size_t rem = inLen - off;
    for (size_t i = 0; i < rem; ++i) sb[i] ^= in[off + i];
    sb[rem] ^= D;
    sb[R - 1] ^= 0x80;
    keccak_p12(s);

    // Squeeze.
    size_t produced = 0;
    while (produced < outLen) {
        size_t take = (outLen - produced < R) ? (outLen - produced) : R;
        std::memcpy(out + produced, sb, take);
        produced += take;
        if (produced < outLen) keccak_p12(s);
    }
}

// Convenience KDF: K12-family digest with domain 0x07 (K12's final-node suffix).
static inline void kdf(const uint8_t* in, size_t inLen, uint8_t* out, size_t outLen) {
    turboshake128(in, inLen, 0x07, out, outLen);
}

// Deterministic 64-bit draw stream seeded from a label+index, for structural choices.
static inline uint64_t draw64(const uint8_t* seed, size_t seedLen, uint32_t tag, uint32_t idx) {
    uint8_t buf[128];
    size_t n = seedLen <= 112 ? seedLen : 112;
    std::memcpy(buf, seed, n);
    buf[n+0] = (uint8_t)(tag);      buf[n+1] = (uint8_t)(tag>>8);
    buf[n+2] = (uint8_t)(tag>>16);  buf[n+3] = (uint8_t)(tag>>24);
    buf[n+4] = (uint8_t)(idx);      buf[n+5] = (uint8_t)(idx>>8);
    buf[n+6] = (uint8_t)(idx>>16);  buf[n+7] = (uint8_t)(idx>>24);
    uint8_t o[8];
    kdf(buf, n+8, o, 8);
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v<<8) | o[i];
    return v;
}

} // namespace ks
