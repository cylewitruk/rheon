// Storage-only 16-bit accesses give each output its own writer, even at odd strides.
#extension GL_EXT_shader_16bit_storage : require
#include "forward.glsl"
#include "bf16.glsl"

layout(buffer_reference, std430, buffer_reference_align = 2) buffer Short { uint16_t value; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Word { uint value; };

float loadValue(uint64_t address, uint64_t i, uint kind) {
    if (kind == 0) return uintBitsToFloat(Word(address + i*4).value);
    uint bits = uint(Short(address + i*2).value);
    return kind == 1 ? uintBitsToFloat(bits << 16) : unpackHalf2x16(bits).x;
}

// Never let a speculative physical load address an absent buffer or an invalid offset.
float optionalFloat(uint slot, uint64_t i, float fallback) {
    bool exists = (pc.present & (1u << slot)) != 0;
    float x = loadValue(pc.ptr[slot],exists ? i : uint64_t(0),0);
    return exists ? x : fallback;
}

float activation(uint slot, uint64_t i) {
    return loadValue(pc.ptr[slot], i, pc.arg[0]);
}

float roundedValue(float x) {
    return pc.arg[0] == 0 ? x : uintBitsToFloat(bf16(x) << 16);
}

void storeValue(uint64_t address, uint64_t i, float x, uint kind) {
    if (kind == 0) Word(address + i*4).value = floatBitsToUint(x);
    else Short(address + i*2).value = uint16_t(bf16(x));
}

// Only the owning invocation reads and updates this output. Add after
// the last product so the rounding is identical to a separate gradient sum.
void finishProduct(uint64_t i, uint64_t col, float value, uint kind) {
    precise float sum = value;
    if (pc.arg[7]!=0) sum = loadValue(pc.ptr[0],i,0)+sum;
    else if ((pc.present&8u)!=0) sum += optionalFloat(3,col,0.0);
    storeValue(pc.ptr[0],i,sum,kind);
}

void outputValue(uint64_t i, float x) {
    storeValue(pc.ptr[0], i, x, pc.arg[0]);
}

// Correct the quotient with the remainder left by the device division.
// Keep native exceptional results where a residual would introduce a NaN.
float quotient(float x, float y) {
    precise float q = x / y;
    if (isinf(q) || isinf(y) || y == 0.0 || q == 0.0) return q;
    precise float residual = fma(-q, y, x);
    precise float result = q + residual / y;
    return result;
}

// Match the separate mean, square root and reciprocal rounding in the host norm.
float inverseRootMean(float sum, uint64_t width, float eps) {
    precise float x = quotient(sum, float(width)) + eps;
    precise float root = sqrt(x);
    if (x > 0.0 && !isinf(x)) {
        precise float residual = fma(-root, root, x);
        root += residual / (2.0 * root);
    }
    return quotient(1.0, root);
}

// High and residual parts of 2^(j/32), rounded separately to f32.
// Adding the small polynomial correction to the low part first keeps the
// last bit of sigmoid and softmax inputs through cancellation in a mix.
const vec2 powers[32]=vec2[](
    vec2(1.0000000000e+00, 0.0000000000e+00),
    vec2(1.0218971968e+00, -4.8115597728e-08),
    vec2(1.0442737341e+00, 4.8334701352e-08),
    vec2(1.0671404600e+00, -5.9337519565e-08),
    vec2(1.0905077457e+00, -1.3077540162e-08),
    vec2(1.1143867970e+00, -5.4355401513e-08),
    vec2(1.1387885809e+00, 5.3862221350e-08),
    vec2(1.1637248993e+00, -4.0514414712e-08),
    vec2(1.1892070770e+00, 3.7976353839e-08),
    vec2(1.2152473927e+00, -3.2673949990e-08),
    vec2(1.2418577671e+00, 4.4968381463e-08),
    vec2(1.2690509558e+00, 1.4193333175e-09),
    vec2(1.2968395948e+00, -4.0189993777e-08),
    vec2(1.3252366781e+00, -3.4963732798e-08),
    vec2(1.3542555571e+00, -1.0123349048e-08),
    vec2(1.3839099407e+00, -5.8755772470e-08),
    vec2(1.4142135382e+00, 2.4203234306e-08),
    vec2(1.4451807737e+00, 3.3242000264e-08),
    vec2(1.4768261909e+00, -4.5008986982e-08),
    vec2(1.5091644526e+00, -2.4959372569e-08),
    vec2(1.5422108173e+00, 8.0709046113e-09),
    vec2(1.5759809017e+00, -5.6610253152e-08),
    vec2(1.6104903221e+00, 9.8362171741e-09),
    vec2(1.6457555294e+00, -5.1249721578e-08),
    vec2(1.6817928553e+00, -2.4755327344e-08),
    vec2(1.7186193466e+00, -4.8496174410e-08),
    vec2(1.7562521696e+00, -9.2357703707e-09),
    vec2(1.7947090864e+00, -1.1415044687e-08),
    vec2(1.8340080976e+00, -1.1239278175e-08),
    vec2(1.8741676807e+00, -4.6630056483e-08),
    vec2(1.9152065516e+00, 9.8453285524e-09),
    vec2(1.9571441412e+00, -1.7021804410e-08)
);

float portableExp(float x) {
    if (isnan(x)) return x;
    if (x >= 88.72284) return uintBitsToFloat(0x7f800000u);
    if (x <= -103.97208) return 0.0;
    precise float k=roundEven(x*46.16624130844683);
    // ln(2)/32, split so the first product is exact even at the extremes.
    precise float r=(x-k*0.02166748046875)-k*(-6.63107625171e-6);
    precise float tail=r+r*r*(0.5+r*(1.0/6.0+r*(1.0/24.0+r/120.0)));
    vec2 base=powers[int(k)&31];
    precise float y=base.x+(base.y+base.x*tail);
    // Split the exponent so only the final multiply may be subnormal.
    int e=int(k)>>5, h=e/2;
    precise float value=y*uintBitsToFloat(uint(h+127)<<23)*uintBitsToFloat(uint(e-h+127)<<23);
    return value;
}

// log(1+x) = 2*atanh(x/(2+x)). For 0 <= x <= 1 the series argument
// is at most 1/3, and no subtraction loses a tiny x.
float logOnePlus(float x) {
    precise float z = x/(2.0+x), square = z*z;
    precise float p = 1.0/15.0;
    for (int k=13; k>0; k-=2) p = 1.0/float(k)+square*p;
    precise float value = (2.0*z)*p;
    return value;
}

// Shared with score steps, whose operands stay f32 even for BF16 activations.
float unaryValue(uint code, float x, float by, float low, float high, uint flags) {
    precise float y = x;
    if (isnan(x)) return x;
    switch (code) {
    case 1: y = x * (1.0 / (1.0 + portableExp(-x))); break;
    case 2: y = 1.0 / (1.0 + portableExp(-x)); break;
    case 3: y = x > 0.0 ? x : 0.0; break;
    case 4: y = x*x; break;
    case 5: {
        if (abs(x) <= 1.0) {
            // Near zero (1-exp(-2x)) loses leading bits. Use sinh/cosh there.
            precise float z = x*x;
            precise float s = ((((1.0/39916800.0*z+1.0/362880.0)*z+1.0/5040.0)*z+1.0/120.0)*z+1.0/6.0)*z+1.0;
            precise float c = ((((1.0/3628800.0*z+1.0/40320.0)*z+1.0/720.0)*z+1.0/24.0)*z+0.5)*z+1.0;
            y = x*s/c;
        } else {
            precise float e = portableExp(-2.0*abs(x));
            y = sign(x)*(1.0-(2.0*e)/(1.0+e));
        }
        break;
    }
    case 6: y = x*by; break;
    case 7: y = x+by; break;
    case 8:
        if ((flags&1u)!=0) y = y > low ? y : low;
        if ((flags&2u)!=0) y = isnan(y) || y < high ? y : high;
        break;
    }
    return y;
}
