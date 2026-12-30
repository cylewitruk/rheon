// E4M3, E2M1 and E8M0 in that order. Powers of two include the scale
// format's smallest value, below the normal f32 exponent range.
float powerTwo(int e) {
    if (e>=128) return uintBitsToFloat(0x7f800000u);
    if (e>=-126) return uintBitsToFloat(uint(e+127)<<23);
    return e>=-149?uintBitsToFloat(1u<<uint(e+149)):0.0;
}

float largest(uint kind) {
    return kind==0?448.0:(kind==1?6.0:powerTwo(127));
}

float decodeMini(uint kind,uint code) {
    float nan=uintBitsToFloat(0x7fc00000u);
    if (kind==2) return code==255?nan:powerTwo(int(code)-127);
    uint signBit=kind==0?128:8, mag=code&(signBit-1);
    if (mag==127) return nan;
    int bits=kind==0?3:1, bias=kind==0?7:1;
    int exponent=int(mag)>>bits;
    int mantissa=int(mag)&((1<<bits)-1);
    if (exponent!=0) mantissa|=1<<bits;
    precise float v=float(mantissa)*powerTwo(max(exponent,1)-bias-bits);
    return (code&signBit)!=0?-v:v;
}

uint encodeMini(uint kind,float x) {
    if (kind==2) {
        uint bits=floatBitsToUint(min(x,largest(kind)));
        return (bits&0x7fffffu)==0?(bits>>23):0;
    }
    uint signBit=(floatBitsToUint(x)>>31)<<(kind==0?7:3);
    float v=min(abs(x),largest(kind));
    int m=kind==0?3:1, bias=kind==0?7:1;
    int e=max(1-bias,int(floatBitsToUint(v)>>23)-127);
    precise float units=v*powerTwo(m-e);
    return signBit|uint(((e+bias-1)<<m)+int(roundEven(units)));
}

// For an infinite power-up scale the stored code saturates, but a
// round-trip operation uses the original infinity.
float scaleFor(uint64_t start,uint count,uint fmt,float floorValue,out uint code) {
    precise float peak=floorValue;
    for (uint k=0;k<count;++k) {
        float v=abs(activation(1,start+k));
        if (!isnan(v)) peak=max(peak,v);
    }
    uint kind=(fmt>>8)&255;
    float limit=largest(fmt&255);
    precise float scale=quotient(peak,limit);
    if ((fmt>>16)==0) {
        precise float scaled=peak*(1.0/limit);
        uint bits=floatBitsToUint(scaled);
        scale=powerTwo(int(bits>>23)-127+int((bits&0x7fffffu)!=0));
    }
    code=encodeMini(kind,scale);
    return isinf(scale) && (fmt>>16)==0?scale:decodeMini(kind,code);
}

uint inputCode(uint kind,float x,float scale) {
    precise float v=quotient(x,scale);
    float limit=largest(kind);
    return encodeMini(kind,isnan(v)?-limit:clamp(v,-limit,limit));
}

layout(buffer_reference,std430,buffer_reference_align=1) buffer Encoded { uint8_t value; };

void packBlock(uint64_t i) {
    uint n=pc.arg[1], fmt=pc.arg[2], kind=fmt&255, code;
    uint64_t start=i*n;
    float scale=scaleFor(start,n,fmt,uintBitsToFloat(pc.arg[3]),code);
    if (pc.op==5) Encoded(pc.ptr[2]+i).value=uint8_t(code);
    for (uint64_t j=start;j<start+n;++j) {
        uint bits=inputCode(kind,activation(1,j),scale);
        if (pc.op==4) {
            precise float result=decodeMini(kind,bits)*scale;
            outputValue(j,isnan(result) ? uintBitsToFloat(0x7fc00000u) : result);
        } else if (kind==1) {
            bits|=inputCode(kind,activation(1,j+1),scale)<<4;
            Encoded(pc.ptr[0]+j/2).value=uint8_t(bits);
            ++j;
        } else Encoded(pc.ptr[0]+j).value=uint8_t(bits);
    }
}

// Each dot is split at both formats' scale boundaries. In a block matrix
// bits/groupSize identify columns/rows per weight scale, biases is the row
// offset and palette is the input block size. No expanded weight allocation.
float blockProduct(Matrix m,uint64_t x,uint64_t row,uint inputs) {
    uint fmt=uint(m.offset), inputKind=fmt&255, weightKind=m.kind-3;
    uint64_t scaleRow=(row+m.biases)/m.groupSize*(inputs/m.bits);
    precise float sum=0.0;
    for (uint64_t a=0;a<inputs;a+=m.palette) {
        uint code;
        // The code can saturate even when the divisor is infinite.
        float divisor=scaleFor(x+a,m.palette,fmt,uintBitsToFloat(uint(m.offset>>32)),code);
        float scale=decodeMini((fmt>>8)&255,code);
        for (uint64_t first=a;first<a+m.palette;) {
            uint64_t end=min(a+m.palette,(first/m.bits+1)*m.bits);
            precise float run=-0.0;
            for (uint64_t j=first;j<end;++j) {
                uint64_t index=row*inputs+j;
                uint w=uint(Octet(m.weight+(weightKind==1?index/2:index)).value);
                if (weightKind==1) w>>=uint(index%2)*4;
                uint v=inputCode(inputKind,activation(1,x+j),divisor);
                run+=decodeMini(weightKind,w)*decodeMini(inputKind,v);
            }
            uint s=uint(Octet(m.scales+scaleRow+first/m.bits).value);
            sum+=run*scale*decodeMini(2,s);
            first=end;
        }
    }
    return sum;
}
