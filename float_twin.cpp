// float_twin.cpp — the CONTROL experiment.
//
// Same network shape and same KDF-derived initial weights as the fixed-point
// scorer, but dynamics run in float/double with libm tanhf and a reduction the
// compiler is free to reassociate/contract. If THIS stays bit-identical across the
// build matrix, fixed point buys nothing; if it diverges, fixed point is necessary.
// We hash the final weight vector's raw bit patterns so any ULP difference shows.
#include "turboshake.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <cstdint>

static const int NEURONS=64, NEIGHBORS=3, SYN=NEURONS*NEIGHBORS, TICKS=200;

int main() {
    uint8_t seed[96];
    for (int i=0;i<32;i++){ seed[i]=(uint8_t)(i*7+1); seed[32+i]=(uint8_t)(i*13+5); seed[64+i]=(uint8_t)(i*3+9);}
    uint16_t nb[SYN]; float wf[SYN], ws[SYN]; int8_t st[NEURONS];
    for (int i=0;i<SYN;i++){
        nb[i]=(uint16_t)(ks::draw64(seed,96,0x5749,i)%NEURONS);
        wf[i]=((float)(ks::draw64(seed,96,0x5746,i)%131073)-65536.0f)/65536.0f;
        ws[i]=((float)(ks::draw64(seed,96,0x5753,i)%131073)-65536.0f)/65536.0f;
    }
    for (int n=0;n<NEURONS;n++) st[n]=(int8_t)((int)(ks::draw64(seed,96,0x5354,n)%3)-1);

    int8_t s[NEURONS], sp[NEURONS];
    for (int n=0;n<NEURONS;n++) s[n]=st[n];
    for (int t=0;t<TICKS;t++){
        std::memcpy(sp,s,sizeof(sp));
        for (int n=0;n<NEURONS;n++){
            // a reassociable float reduction + transcendental
            float u = 0.0f;
            for (int j=0;j<NEIGHBORS;j++){
                int si=n*NEIGHBORS+j;
                u += (wf[si]+ws[si]) * (float)sp[nb[si]];
            }
            float a = tanhf(u);
            s[n] = (a>=0.5f)?1:((a<=-0.5f)?-1:0);
            // a little plasticity so weights evolve (float)
            for (int j=0;j<NEIGHBORS;j++){
                int si=n*NEIGHBORS+j;
                float dw = 0.03125f * tanhf((float)sp[nb[si]]) * (float)s[n];
                wf[si] += 0.25f*(0.3f*dw - wf[si]);
            }
        }
    }
    // Hash the raw float bit patterns of the final fast weights.
    uint8_t buf[SYN*4];
    for (int i=0;i<SYN;i++){ uint32_t u; std::memcpy(&u,&wf[i],4); buf[4*i]=u;buf[4*i+1]=u>>8;buf[4*i+2]=u>>16;buf[4*i+3]=u>>24; }
    uint8_t h[32]; ks::kdf(buf,sizeof(buf),h,32);
    char hx[65]; static const char*H="0123456789abcdef";
    for(int i=0;i<32;i++){hx[2*i]=H[h[i]>>4];hx[2*i+1]=H[h[i]&15];} hx[64]=0;
    printf("FLOAT_WEIGHTS %s\n", hx);
    return 0;
}
