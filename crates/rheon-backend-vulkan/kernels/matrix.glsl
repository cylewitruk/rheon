// Shared descriptor for uploaded, grouped and leased projections. A palette
// stores its width plus one, since a one-entry palette has zero index bits.
#extension GL_EXT_shader_8bit_storage : require
#include "values.glsl"

layout(buffer_reference, std430, buffer_reference_align = 1) readonly buffer Octet { uint8_t value; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Wide { uint64_t value; };

uint64_t field(uint64_t base, uint64_t i) {
    return Wide(base+8*i).value;
}

struct Matrix {
    uint64_t weight, scales, biases;
    uint kind, bits, groupSize, palette;
    uint64_t offset;
};

Matrix matrixAt(uint64_t address, uint64_t index) {
    uint64_t p = address+64*index;
    return Matrix(field(p,0),field(p,1),field(p,2),uint(field(p,3)),uint(field(p,4)),
                  uint(field(p,5)),uint(field(p,6)),field(p,7));
}

vec2 parameters(Matrix m, uint64_t group) {
    if (m.palette == 0) {
        return vec2(loadValue(m.scales,group,m.kind),loadValue(m.biases,group,m.kind));
    }
    uint width = m.palette-1;
    uint64_t bit = m.offset+group*width;
    uint64_t at = m.biases + bit/8;
    uint index = 0;
    for (uint k=0; k<4; ++k) index |= uint(Octet(at+k).value)<<(8*k);
    index = (index >> uint(bit%8)) & ((1u<<width)-1);
    return vec2(loadValue(m.scales,2*index,m.kind),loadValue(m.scales,2*index+1,m.kind));
}

// Weights are a little-endian bitstream, with integral words per row.
float quantized(Matrix m, uint64_t at) {
    uint64_t bit = at*m.bits;
    uint64_t ptr = m.weight+bit/8;
    uint q = uint(Octet(ptr).value);
    if (uint(bit%8)+m.bits>8) q |= uint(Octet(ptr+1).value)<<8;
    return float((q >> uint(bit%8)) & ((1u<<m.bits)-1));
}

float weightValue(Matrix m, uint64_t at, bool rounded) {
    if (m.bits == 0) return loadValue(m.weight,at,m.kind);
    vec2 pair = parameters(m,at/m.groupSize);
    float q = quantized(m,at);
    if (rounded) {
        float value = fma(pair.x,q,pair.y);
        return m.kind==1 ? uintBitsToFloat(bf16(value)<<16) : value;
    }
    precise float value = pair.x*q+pair.y;
    return value;
}

// Reference lane order from rheon_quant_mlx::fused. The control kernel
// executes virtual lanes serially, independent of subgroup size.
float fusedProduct(Matrix m, uint64_t x, uint64_t row, uint inputs, uint outputs) {
    precise float acc[32];
    for (uint lane=0; lane<32; ++lane) {
        precise float sum=0.0;
        if (inputs%256==0 && outputs%8==0) {
            for (uint64_t at=lane*8; at<inputs; at+=256) {
                uint64_t w = row*inputs+at;
                uint packedWord = Word(m.weight+w/2).value;
                vec2 pair = parameters(m,w/m.groupSize);
                float v[8];
                for (uint j=0; j<8; ++j) v[j] = activation(1,x+at+j);
                precise float s = ((v[0]+v[1])+(v[2]+v[3]))+((v[4]+v[5])+(v[6]+v[7]));
                precise float dot4 = v[0]*float(packedWord&15u);
                for (uint j=1; j<8; ++j) {
                    uint shift = 4*(j%4);
                    precise float t = v[j]/float(1u<<shift);
                    dot4 = fma(t,float((packedWord>>(16*(j/4)))&(15u<<shift)),dot4);
                }
                sum = fma(pair.x,dot4,fma(s,pair.y,sum));
            }
        } else {
            for (uint64_t at=lane; at<inputs; at+=32) {
                uint64_t w = row*inputs+at;
                vec2 pair = parameters(m,w/m.groupSize);
                sum = fma(activation(1,x+at),fma(pair.x,quantized(m,w),pair.y),sum);
            }
        }
        acc[lane]=sum;
    }
    for (uint step=1; step<32; step*=2) {
        for (uint i=0; i<32; i+=2*step) acc[i]+=acc[i+step];
    }
    return acc[0];
}

#include "blocks.glsl"

float product(Matrix m, uint64_t x, uint64_t row, uint inputs, uint outputs, bool transpose, uint arithmetic) {
    precise float sum=0.0;
    if (m.kind>=3) return blockProduct(m,x,row,inputs);
    // Fused selects a fixed order per matrix, even for a single pick.
    if (m.bits==4 && m.kind==1 && pc.arg[0]==1 && !transpose && arithmetic==2)
        return fusedProduct(m,x,row,inputs,outputs);
    if (m.bits!=0 && !transpose && arithmetic!=1) {
        sum=-0.0;
        for (uint64_t at=0; at<inputs; at+=m.groupSize) {
            uint64_t w = row*inputs+at;
            vec2 pair = parameters(m,w/m.groupSize);
            precise float qx=-0.0, xs=-0.0;
            for (uint k=0; k<m.groupSize; ++k) {
                float v = activation(1,x+at+k);
                qx += quantized(m,w+k)*v;
                xs += v;
            }
            sum += pair.x*qx+pair.y*xs;
        }
    } else {
        for (uint k=0; k<inputs; ++k) {
            uint64_t w = transpose ? uint64_t(k)*outputs+row : row*inputs+k;
            sum += weightValue(m,w,arithmetic==1)*activation(1,x+k);
        }
    }
    return sum;
}
