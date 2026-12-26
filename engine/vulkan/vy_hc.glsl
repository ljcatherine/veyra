// Shared by the hyper-connection kernels. The results are the ones of
// reference_math.glsl and expf.glsl, mostly without 64-bit numbers.
// SPDX-License-Identifier: GPL-3.0-or-later

// The float nearest to the root. The error of the hardware's root is at most
// one step, and the fma shows on which side of the middle x lies.
float vy_sqrt(float x) {
    float r=sqrt(x);
    float step=uintBitsToFloat((floatBitsToUint(r)&0x7f800000u)-(23u<<23));
    precise float rest=q36_router_fma(-r,r,x), half_way=r*step;
    if (rest>half_way) return uintBitsToFloat(floatBitsToUint(r)+1u);
    // Below a power of two the steps are half as long.
    const float below=uintBitsToFloat(floatBitsToUint(r)-1u);
    precise float half_down=r*(r-below);
    return rest<=-half_down ? below : r;
}

// q36_router_exp without its table of powers of 2^(1/32), which the compiler may
// turn into a branch for each entry. The same float for every x (checked for all).
float vy_exp(float x) {
    if (x<-104.0) return 0;
    if (x>89.0) return 1.0/0.0;
    precise double z=double(x)*46.16624130844683LF;
    const double kd=roundEven(z);
    const int k=int(kd);
    precise double r=z-kd;
    precise double power=(k&16)!=0 ? 1.4142135623730951LF : 1.0LF;
    power*=(k&8)!=0 ? 1.189207115002721LF : 1.0LF;
    power*=(k&4)!=0 ? 1.0905077326652577LF : 1.0LF;
    power*=(k&2)!=0 ? 1.0442737824274138LF : 1.0LF;
    power*=(k&1)!=0 ? 1.0218971486541166LF : 1.0LF;
    precise double a=fma(1.6938359250920212e-06LF,r,0.00023459809789509004LF);
    precise double b=fma(0.021660849396613134LF,r,1.0LF);
    precise double value=fma(a,r*r,b)*ldexp(power,k>>5);
    return q36_router_round(value);
}

// A sum as a float and what it lost.
vec2 vy_add(vec2 a,vec2 b) {
    precise float s=a.x+b.x, t=s-a.x;
    precise float lost=(a.x-(s-t))+(b.x-t);
    precise float rest=a.y+b.y+lost;
    return vec2(s,rest);
}

// x/(1+exp(-x)) for four numbers, as q36_router_vector_exp and q36_router_div
// give it. Numbers beyond their fast ways are done again, one after the other.
vec4 vy_silu(vec4 x) {
    vec4 y;
    [[unroll]] for (uint c=0;c<4;c++) {
        const float v=-x[c];
        precise float z=q36_router_fma(v,1.4426950216293335,12582912.0);
        precise float n=z-12582912.0;
        precise float r=q36_router_fma(-n,1.428606765330187e-6,q36_router_fma(-n,0.693145751953125,v));
        const float scale=uintBitsToFloat((floatBitsToUint(z)<<23)+0x3f800000u);
        precise float rr=r*r;
        precise float a=q36_router_fma(0.0082473903894424438,r,0.041899766772985458);
        precise float b=q36_router_fma(0.16668395698070526,r,0.49999126791954041);
        precise float tail=0.99999940395355225*r;
        precise float p=q36_router_fma(q36_router_fma(a,rr,b),rr,tail);
        precise float den=1.0+q36_router_fma(p,scale,scale);
        // The nearest float to x/den, for numbers of a normal size.
        const float size=abs(x[c]);
        const float inv=1.0/den;
        precise float q=size*inv;
        q=q36_router_fma(q36_router_fma(-q,den,size),inv,q);
        const float rest=q36_router_fma(-q,den,size);
        uint bits=floatBitsToUint(q);
        const uint other=bits+(rest<0 ? ~0u : 1u);
        precise float gap=abs(uintBitsToFloat(other)-q)*den, twice=2.0*abs(rest);
        if (twice>gap || (twice==gap && (bits&1u)!=0)) bits=other;
        y[c]=uintBitsToFloat(bits|(floatBitsToUint(x[c])&0x80000000u));
    }
#ifndef VY_STAT
    // exp(40) is less than 2^60, the limit of the division.
    const vec4 m=abs(x);
    if (any(greaterThan(m,vec4(40.0))) || any(lessThan(m,vec4(8.673617379884035e-19))))
        [[dont_unroll]] for (uint c=0;c<4;c++) {
            const float v=x[c];
            const float e=v>=-80.0 && v<=80.0 ? q36_router_vector_exp(-v) : vy_exp(-v);
            precise float den=1.0+e;
            y[c]=q36_router_div(v,den);
        }
#endif
    return y;
}

uint vy_bytes(ivec4 q) { return (uint(q.x)&255u)|((uint(q.y)&255u)<<8)|((uint(q.z)&255u)<<16)|(uint(q.w)<<24); }
