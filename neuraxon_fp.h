// neuraxon_fp.h — a fixed-point, bit-deterministic Neuraxon-class scorer.
//
// Realizes the determinism design spec: a Neuraxon-class network whose forward
// dynamics + plasticity + grading are entirely integer (Q16.16), so the produced
// Rating{error,shift} and the packed-genome hash are bit-identical on every node.
// It drops into the same shape as core's score_engine interface:
//   deriveRootGenome -> computeScoreFromParent(parent,parentShift,pubkey,nonce,anchor)
//   -> Rating ; store/hash(genome).
//
// PINNED PLASTICITY RULES (from the cuNxon fidelity audit P1..P10; these are the
// choices to confirm with David/QCT before freezing as consensus params):
//   P1  signed STDP traces           -> ADOPT CUDA (comment-flagged deliberate)
//   P4  symmetric trinary (5 cases)  -> ADOPT CUDA (comment-flagged deliberate)
//   P5  w_meta serotonin factor      -> ADOPT PYTHON full form 0.5*5HT2A+0.1*(1-5HT1A)
//                                       (CUDA silently drops 5HT1A — treated as the
//                                        likely-unintended omission)
//   P8  AGMP eligibility state       -> ADOPT PYTHON separate eligibility trace
//                                       (CUDA aliases it to the STDP dw-stash — treated
//                                        as the likely defect)
// Receptor levels (D1,D2,5HT1A,5HT2A) are fixed consensus constants here.
#pragma once
#include "fixed.h"
#include "turboshake.h"
#include <cstdint>
#include <cstring>

namespace nx {

using fx::q16; using fx::acc;

static const int   NEURONS   = 64;
static const int   NEIGHBORS = 3;
static const int   SYN       = NEURONS * NEIGHBORS;
static const int   SEQLEN    = 64;
static const int   WINDOW    = 16;
static const int   SHIFTCAP  = 8;
static const int   ADV_THR   = 4;        // advance while window error <= this
static const int   MAXTICKS  = 4000;
static const int   NMUT      = 8;        // mutation steps per walk

// Fixed consensus constants (Q16.16). In production: versioned params.
static const q16 ETA      = fx::ONE / 32;     // learning rate
static const q16 DT_FAST  = fx::ONE / 4;      // dt/tau_fast
static const q16 DT_SLOW  = fx::ONE / 32;     // dt/tau_slow
static const q16 DT_META  = fx::ONE / 64;     // dt/tau_meta
static const q16 DT_TRACE = fx::ONE / 8;      // dt/tau for trace decay
static const q16 D1       = (q16)(0.8 * fx::ONE);
static const q16 D2       = (q16)(0.6 * fx::ONE);
static const q16 HT1A     = (q16)(0.3 * fx::ONE);
static const q16 HT2A     = (q16)(0.5 * fx::ONE);
static const q16 WCLAMP   = fx::ONE;          // |w| <= 1

struct Rating {
    uint32_t error;
    uint32_t shift;
    bool operator==(const Rating& o) const { return error==o.error && shift==o.shift; }
};

struct Genome {
    uint16_t neighbor[SYN];
    int8_t   init_state[NEURONS];   // {-1,0,1}
    q16      w_fast[SYN];
    q16      w_slow[SYN];
    q16      w_meta[SYN];
};

struct Scorer {
    Genome g;
    uint8_t inputs[SEQLEN];         // driving input trit per step (0/1/2 -> -1/0/1)
    uint8_t targets[SEQLEN];        // target trit per emit (0/1/2 -> -1/0/1)
    int input_neuron, control, output;

    // --- derivation from identity (K12-family KDF) ---
    static int8_t trit_of(uint64_t v) { return (int8_t)((int)(v % 3) - 1); }

    // Supervised trit->trit task in the Bpp9000 rolling-window format. The target is a
    // short, seed-derived PERIODIC trit pattern repeated over the sequence — learnable
    // enough that the ant-colony search visibly improves (vs a fully-random target the
    // toy net has no capacity to fit); the grading/format is unchanged.
    // Driven supervised task: a seed-derived input trit sequence is clamped onto the
    // input neuron each step; the target the output must reproduce is a fixed function of
    // the input (here a copy/echo). The ant-colony search must route input -> output and
    // tune the weights — learnable, so improvement is visible, while the grading is the
    // Bpp9000 rolling-window form.
    void deriveTask(const uint8_t* seed, size_t n) {
        for (int t = 0; t < SEQLEN; ++t) {
            inputs[t]  = (uint8_t)(ks::draw64(seed, n, 0x494E, t) % 3);  // 'IN'
            targets[t] = inputs[t];                                     // echo/copy task
        }
        input_neuron = (int)(ks::draw64(seed, n, 0x4354, 2) % NEURONS);
        control      = (int)(ks::draw64(seed, n, 0x4354, 0) % NEURONS);
        output       = (int)(ks::draw64(seed, n, 0x4354, 1) % NEURONS);
        if (output == control)      output = (output + 1) % NEURONS;
        if (output == input_neuron) output = (output + 1) % NEURONS;
        if (control == input_neuron) control = (control + 2) % NEURONS;
    }

    void deriveRootGenome(const uint8_t* seed, size_t n) {
        for (int i = 0; i < SYN; ++i) {
            g.neighbor[i] = (uint16_t)(ks::draw64(seed, n, 0x5749, i) % NEURONS); // 'WI'
            // weights in [-1,1] Q16.16 from the stream
            int64_t wf = (int64_t)(ks::draw64(seed, n, 0x5746, i) % (2*fx::ONE+1)) - fx::ONE;
            int64_t ws = (int64_t)(ks::draw64(seed, n, 0x5753, i) % (2*fx::ONE+1)) - fx::ONE;
            g.w_fast[i] = (q16)wf; g.w_slow[i] = (q16)ws; g.w_meta[i] = 0;
        }
        for (int nn = 0; nn < NEURONS; ++nn)
            g.init_state[nn] = trit_of(ks::draw64(seed, n, 0x5354, nn)); // 'ST'
        // Task-aware readout: the scorer knows which neuron is read out, so it seeds the
        // readout's afferents from the input neuron and starts their weights WEAK (≈0).
        // The root therefore fails (readout ≈ 0), and the ant-colony must discover the gain
        // that passes the input through — a clean, deterministic learning signal.
        for (int j = 0; j < NEIGHBORS; ++j) {
            int si = output * NEIGHBORS + j;
            g.neighbor[si] = (uint16_t)input_neuron;
            g.w_fast[si] = 0;
            g.w_slow[si] = 0;
        }
    }

    // --- forward dynamics + plasticity, all fixed point, fixed index order ---
    // state buffers
    int8_t  s[NEURONS], sp[NEURONS];
    q16     preT[NEURONS], postT[NEURONS];   // signed STDP traces (P1)
    q16     elig[SYN];                        // separate eligibility trace (P8 -> Python)

    void resetDynamics() {
        for (int i = 0; i < NEURONS; ++i) { s[i] = g.init_state[i]; preT[i]=postT[i]=0; }
        for (int i = 0; i < SYN; ++i) elig[i] = 0;
    }

    // Forward dynamics only (static genome): ascending neuron order (fixed reduction),
    // int64 accumulator. This is what the useful-PoW SCORER walks — grading evaluates a
    // fixed candidate network; the ant-colony search does the learning across candidates.
    void tickForward() {
        std::memcpy(sp, s, sizeof(sp));
        for (int nn = 0; nn < NEURONS; ++nn) {
            acc u = 0;
            for (int j = 0; j < NEIGHBORS; ++j) {
                int si = nn*NEIGHBORS + j;
                int pre = sp[ g.neighbor[si] ];
                q16 weff = fx::add(g.w_fast[si], g.w_slow[si]);
                u += (acc)fx::mul(weff, fx::from_int(pre));
            }
            s[nn] = (int8_t)fx::to_trit(fx::narrow(u));
        }
    }

    // Full Neuraxon dynamics: forward + neuromodulated plasticity (the network's own
    // learning). Deterministic (fixed point, fixed order); exercised in the determinism
    // proof separately from scoring (see plasticWalkHash).
    void tickPlastic() {
        tickForward();
        // Plasticity: ascending synapse order, fixed point.
        // Traces decay toward the signed post/pre state (P1 signed traces).
        for (int nn = 0; nn < NEURONS; ++nn) {
            preT[nn]  = fx::add(preT[nn],  fx::mul(DT_TRACE, fx::sub(fx::from_int(sp[nn]), preT[nn])));
            postT[nn] = fx::add(postT[nn], fx::mul(DT_TRACE, fx::sub(fx::from_int(s[nn]),  postT[nn])));
        }
        for (int nn = 0; nn < NEURONS; ++nn) {
            for (int j = 0; j < NEIGHBORS; ++j) {
                int si = nn*NEIGHBORS + j;
                int pre = sp[ g.neighbor[si] ];
                int post = s[nn];
                // Symmetric trinary coincidence (P4): signed-state gated STDP.
                q16 Aplus  = fx::mul(preT[g.neighbor[si]], fx::from_int(post));
                q16 Aminus = fx::mul(postT[nn],            fx::from_int(pre));
                q16 dw = fx::sub(fx::mul(fx::mul(ETA, Aplus), D1),
                                 fx::mul(fx::mul(ETA, Aminus), D2));
                // Eligibility is its OWN trace (P8 -> Python): e = lambda_e*e + sign(pre*post)
                int hebb = (pre>0&&post>0)||(pre<0&&post<0) ? 1 : ((pre!=0&&post!=0)? -1 : 0);
                elig[si] = fx::add(fx::mul((q16)(0.9*fx::ONE), elig[si]), fx::from_int(hebb));
                // w_fast toward 0.3*dw ; w_slow slower
                g.w_fast[si] = fx::add(g.w_fast[si], fx::mul(DT_FAST, fx::sub(fx::mul((q16)(0.3*fx::ONE), dw), g.w_fast[si])));
                g.w_slow[si] = fx::add(g.w_slow[si], fx::mul(DT_SLOW, fx::sub(fx::mul((q16)(0.1*fx::ONE), dw), g.w_slow[si])));
                // w_meta serotonin factor keeps BOTH receptors (P5 -> Python form):
                // factor = 0.5*5HT2A + 0.1*(1-5HT1A)
                q16 sero = fx::add(fx::mul((q16)(0.5*fx::ONE), HT2A),
                                   fx::mul((q16)(0.1*fx::ONE), fx::sub(fx::ONE, HT1A)));
                g.w_meta[si] = fx::add(g.w_meta[si], fx::mul(DT_META, fx::sub(fx::mul(sero, dw), g.w_meta[si])));
                // clamp fast/slow
                if (g.w_fast[si] >  WCLAMP) g.w_fast[si] =  WCLAMP;
                if (g.w_fast[si] < -WCLAMP) g.w_fast[si] = -WCLAMP;
                if (g.w_slow[si] >  WCLAMP) g.w_slow[si] =  WCLAMP;
                if (g.w_slow[si] < -WCLAMP) g.w_slow[si] = -WCLAMP;
            }
        }
    }

    // Grade from the current shift, advancing while each frame is mastered.
    // Mirrors score_bpp9000.h advanceShift() (scalar): emit-gated by the control
    // neuron, rolling window of width WINDOW, error = mismatches in the window.
    Rating advanceShift(uint32_t shift0) {
        uint32_t shift = shift0;
        for (;;) {
            // score one frame at `shift`: clamp the driving input each step, advance one
            // forward tick, and (inside the rolling window) count output!=target.
            resetDynamics();
            uint32_t failures = 0;
            uint32_t need = shift + WINDOW;
            for (uint32_t counter = 0; counter < need; ++counter) {
                s[input_neuron] = (int8_t)((int)inputs[counter] - 1);  // clamp input
                tickForward();
                if (counter >= shift) {
                    int8_t tgt = (int8_t)((int)targets[counter] - 1);
                    if (s[output] != tgt) failures++;
                }
            }
            if (failures > (uint32_t)ADV_THR) return Rating{ failures, shift };
            if (shift == (uint32_t)SHIFTCAP) return Rating{ failures, shift };
            shift++;
        }
    }

    // K12-seeded mutation (count/step are consensus params). Perturbs a few fast-weights
    // by a real step, optionally flips an init trit, and retargets one wiring slot — enough
    // exploration for the hill-climb to move the gated output. Fully deterministic.
    void mutate(const uint8_t* seed, size_t n, uint32_t step) {
        uint64_t m1 = ks::draw64(seed, n, 0x4D55, step*131u+7u);
        uint64_t m2 = ks::draw64(seed, n, 0x4D55, step*977u+13u);
        for (int k = 0; k < 3; ++k) {
            uint64_t mk = ks::draw64(seed, n, 0x4D56, step*7u + (uint32_t)k);  // 'MV'
            // Focus the first perturbation on the readout's own afferents (where it counts);
            // the others explore freely. Keeps the search deterministic.
            int si = (k == 0) ? (output * NEIGHBORS + (int)(mk % NEIGHBORS))
                              : (int)(mk % SYN);
            q16 delta = (mk & 1) ? (fx::ONE/8) : -(fx::ONE/8);
            g.w_fast[si] = fx::add(g.w_fast[si], delta);
            if (g.w_fast[si] >  WCLAMP) g.w_fast[si] =  WCLAMP;
            if (g.w_fast[si] < -WCLAMP) g.w_fast[si] = -WCLAMP;
        }
        if (m2 & 1) { int nn = (int)((m2 >> 1) % NEURONS); g.init_state[nn] = trit_of(m2 >> 8); }
        int ws = (int)(m1 % SYN);
        uint16_t tgt = (uint16_t)((m1 / SYN) % NEURONS);
        if (tgt == g.neighbor[ws]) tgt = (tgt + 1) % NEURONS;
        g.neighbor[ws] = tgt;
    }

    // inherit + mutate + walk, returning best Rating (keeps best genome in-place).
    Rating computeScoreFromParent(uint32_t parentShift,
                                  const uint8_t* seed, size_t n, uint32_t genTag = 0) {
        Rating cur = advanceShift(parentShift);
        Rating best = cur;
        Genome bestG = g;
        for (int step = 0; step < NMUT; ++step) {
            Genome snap = g;
            mutate(seed, n, genTag * 256u + (uint32_t)step);
            Rating r = advanceShift(cur.shift);
            // accept if not worse (higher shift, ties lower error)
            bool better = (r.error != 0xFFFFFFFFu) &&
                          (r.shift > cur.shift || (r.shift == cur.shift && r.error <= cur.error));
            if (better) {
                cur = r;
                if (r.shift > best.shift || (r.shift == best.shift && r.error <= best.error)) {
                    best = r; bestG = g;
                }
            } else {
                g = snap; // rollback
            }
        }
        g = bestG;
        return best;
    }

    // --- compact mutable-genome image (the on-chain StoredAnn analog) ---------
    // neighbor wiring (1 byte/syn, NEURONS<=256) + init trits packed 5-per-byte
    // (base-3, like Bpp9000's StoredAnn) + each weight quantized to a signed byte.
    // ~4x smaller than the raw q16 image; its K12 is the childAnnHash that folds.
    static const int COMPACT_BYTES = SYN + (NEURONS + 4) / 5 + SYN * 3;
    int packCompact(uint8_t* out) const {
        int p = 0;
        for (int i = 0; i < SYN; ++i) out[p++] = (uint8_t)g.neighbor[i];
        for (int i = 0; i < NEURONS; i += 5) {
            uint8_t b = 0;
            for (int k = 0; k < 5 && i + k < NEURONS; ++k)
                b = (uint8_t)(b * 3 + (g.init_state[i + k] + 1));
            out[p++] = b;
        }
        auto qbyte = [](q16 w) -> uint8_t {
            acc v = ((acc)w * 127) / (acc)fx::ONE;   // [-1,1] Q16.16 -> signed byte
            if (v >  127) v =  127;
            if (v < -127) v = -127;
            return (uint8_t)(int8_t)v;
        };
        for (int i = 0; i < SYN; ++i) out[p++] = qbyte(g.w_fast[i]);
        for (int i = 0; i < SYN; ++i) out[p++] = qbyte(g.w_slow[i]);
        for (int i = 0; i < SYN; ++i) out[p++] = qbyte(g.w_meta[i]);
        return p;
    }
    void packCompactHash(uint8_t out[32]) const {
        uint8_t buf[COMPACT_BYTES];
        int p = packCompact(buf);
        ks::kdf(buf, (size_t)p, out, 32);
    }

    // Rating.digestValue() analog: K12 of (error ‖ shift).
    void ratingDigest(const Rating& r, uint8_t out[32]) const {
        uint8_t b[8];
        for (int i = 0; i < 4; ++i) b[i]     = (uint8_t)(r.error >> (8 * i));
        for (int i = 0; i < 4; ++i) b[4 + i] = (uint8_t)(r.shift >> (8 * i));
        ks::kdf(b, 8, out, 32);
    }

    // Full ant-colony lineage over the trit-task: `gens` generations, each a complete
    // inherit->mutate->walk->grade ant step whose best child becomes the next parent.
    // Every (Rating, compact childAnnHash) folds into a running K12 digest, exactly the
    // way core folds resourceTestingDigest (^= digestValue ^ childAnnHash, then K12).
    // Returns the deepest achieved shift; fills the trajectory + final lineage digest.
    uint32_t runColony(int gens, const uint8_t* seed, size_t n,
                       Rating* trajectory, uint8_t lineageDigest[32]) {
        uint8_t digest[32];
        for (int i = 0; i < 32; ++i) digest[i] = 0;
        uint32_t parentShift = 0;
        for (int gen = 0; gen < gens; ++gen) {
            Rating r = computeScoreFromParent(parentShift, seed, n, (uint32_t)gen + 1u);
            trajectory[gen] = r;
            if (r.error != 0xFFFFFFFFu) parentShift = r.shift;   // inherit achieved floor
            uint8_t rh[32], ann[32];
            ratingDigest(r, rh);
            packCompactHash(ann);
            for (int i = 0; i < 32; ++i) digest[i] ^= (uint8_t)(rh[i] ^ ann[i]);
            uint8_t folded[32];
            ks::kdf(digest, 32, folded, 32);
            for (int i = 0; i < 32; ++i) digest[i] = folded[i];
        }
        for (int i = 0; i < 32; ++i) lineageDigest[i] = digest[i];
        return parentShift;
    }

    // Run the full plastic dynamics for K ticks and hash (state + evolved weights).
    // Exercises the neuromodulated-plasticity path (P1/P4/P5/P8 rules) in the determinism
    // proof — the network's own learning, deterministic and separate from task scoring.
    // NOTE: mutates the weights, so call on a dedicated instance.
    void plasticWalkHash(int K, uint8_t out[32]) {
        resetDynamics();
        for (int t = 0; t < K; ++t) tickPlastic();
        uint8_t buf[NEURONS + SYN * 4 * 3];
        size_t p = 0;
        for (int i = 0; i < NEURONS; ++i) buf[p++] = (uint8_t)(s[i] + 1);
        auto putq = [&](q16 v) { uint32_t u = (uint32_t)v; buf[p++]=u; buf[p++]=u>>8; buf[p++]=u>>16; buf[p++]=u>>24; };
        for (int i = 0; i < SYN; ++i) putq(g.w_fast[i]);
        for (int i = 0; i < SYN; ++i) putq(g.w_slow[i]);
        for (int i = 0; i < SYN; ++i) putq(g.w_meta[i]);
        ks::kdf(buf, p, out, 32);
    }

    // Pack the genome to a canonical little-endian byte image and hash it (the
    // childAnnHash analog that folds into resourceTestingDigest).
    void packHash(uint8_t out[32]) const {
        static uint8_t buf[SYN*2 + NEURONS + SYN*4*3];
        size_t p = 0;
        for (int i = 0; i < SYN; ++i) { buf[p++]=(uint8_t)g.neighbor[i]; buf[p++]=(uint8_t)(g.neighbor[i]>>8); }
        for (int i = 0; i < NEURONS; ++i) buf[p++]=(uint8_t)(g.init_state[i]+1);
        auto putq = [&](q16 v){ uint32_t u=(uint32_t)v; buf[p++]=u; buf[p++]=u>>8; buf[p++]=u>>16; buf[p++]=u>>24; };
        for (int i = 0; i < SYN; ++i) putq(g.w_fast[i]);
        for (int i = 0; i < SYN; ++i) putq(g.w_slow[i]);
        for (int i = 0; i < SYN; ++i) putq(g.w_meta[i]);
        ks::kdf(buf, p, out, 32);
    }
};

} // namespace nx
