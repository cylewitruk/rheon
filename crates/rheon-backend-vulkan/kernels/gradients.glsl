#include "values.glsl"

// Add once, after the complete reduction. An overwrite never reads the old value.
void contribute(uint64_t dst, uint64_t i, float part, bool add) {
    precise float value = part;
    if (add) value = loadValue(dst,i,0) + part;
    storeValue(dst,i,value,0);
}

// Derivative at x, given the sigmoid already used by the up gradient.
float siluSlope(float x, float s) {
    precise float result = s*(1.0+x*(1.0-s));
    return result;
}

// Flat clamp and ReLU regions stop even a nonfinite incoming derivative.
float slope(float x, float dy, uint op, float low, float high) {
    precise float y = dy;
    switch (op) {
    case 1:
    case 2: {
        float s = unaryValue(2,x,0,0,0,0);
        y *= op == 1 ? siluSlope(x,s) : s*(1.0-s);
        break;
    }
    case 3: if (x <= 0.0) y = 0.0; break;
    case 4: y *= 2.0*x; break;
    case 5: {
        float t = unaryValue(5,x,0,0,0,0);
        y *= 1.0-t*t;
        break;
    }
    case 6: y *= low; break;
    case 9: y = x > low ? dy : 0.0; break;
    case 10: y = x < high ? dy : 0.0; break;
    case 11: y = x > low && x < high ? dy : 0.0; break;
    }
    return y;
}
