// scorer.cpp — drive the fixed-point Neuraxon scorer and print a canonical result.
//
// The whole point: the printed line (Rating + genome hash) must be BYTE-IDENTICAL
// across g++/clang++ and across -O0/-O3/-ffast-math/-march=native. build_check.sh
// compiles this under every combination and diffs the output.
#include "neuraxon_fp.h"
#include <cstdio>
#include <cstring>

static void hex(const uint8_t* b, int n, char* out) {
    static const char* H = "0123456789abcdef";
    for (int i = 0; i < n; ++i) { out[2*i]=H[b[i]>>4]; out[2*i+1]=H[b[i]&15]; }
    out[2*n]=0;
}

int main() {
    // Fixed test identity: pubkey(32) || nonce(32) || anchor(32) = 96-byte seed.
    uint8_t seed[96];
    for (int i = 0; i < 32; ++i) seed[i]      = (uint8_t)(i*7 + 1);    // pubkey
    for (int i = 0; i < 32; ++i) seed[32+i]   = (uint8_t)(i*13 + 5);   // nonce
    for (int i = 0; i < 32; ++i) seed[64+i]   = (uint8_t)(i*3 + 9);    // anchorDigest

    // KDF stability probe (also catches a broken permutation across builds).
    uint8_t probe[32]; ks::kdf(seed, 96, probe, 32);
    char ph[65]; hex(probe, 32, ph);

    nx::Scorer sc;
    sc.deriveTask(seed, 96);
    sc.deriveRootGenome(seed, 96);

    // Score as a depth-1 child inheriting from a parent at shift 0.
    nx::Rating r = sc.computeScoreFromParent(0, seed, 96);

    uint8_t ann[32]; sc.packHash(ann);
    char ah[65]; hex(ann, 32, ah);

    // Canonical result line.
    printf("KDF      %s\n", ph);
    printf("RATING   error=%u shift=%u\n", r.error, r.shift);
    printf("ANNHASH  %s\n", ah);
    printf("CONTROL  %d OUTPUT %d\n", sc.control, sc.output);

    // --- Ant-colony lineage over the real trit-task (the useful-PoW search) -----
    // A fresh identity runs a multi-generation improving lineage; each generation is
    // a full inherit->mutate->walk->grade ant step, and every (Rating, childAnnHash)
    // folds into a running K12 digest the way core folds resourceTestingDigest.
    // Every line below must also be byte-identical across all 12 builds.
    const int GENS = 12;
    nx::Scorer col;
    col.deriveTask(seed, 96);
    col.deriveRootGenome(seed, 96);
    nx::Rating traj[GENS];
    uint8_t ld[32];
    uint32_t finalShift = col.runColony(GENS, seed, 96, traj, ld);
    char ldh[65]; hex(ld, 32, ldh);
    uint8_t cann[32]; col.packCompactHash(cann); char cannh[65]; hex(cann, 32, cannh);

    printf("COLONY   gens=%d finalShift=%u\n", GENS, finalShift);
    for (int gi = 0; gi < GENS; ++gi)
        printf("  gen%02d  error=%u shift=%u\n", gi, traj[gi].error, traj[gi].shift);
    printf("COMPACT  bytes=%d hash=%s\n", nx::Scorer::COMPACT_BYTES, cannh);
    printf("LINEAGE  %s\n", ldh);
    return 0;
}
