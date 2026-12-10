// Escaped `bf16` matrices, decoded: each weight's sign and fraction as a byte, a 3-bit code a weight naming one of 7 common exponents
// or an escape, each block of 128 weights' count of escapes before it in its row, each row's first escape, the escaped exponents, and
// the common ones then a zero.

// A matrix to decode: its six parts, its rows and its columns, its escapes, and where in the scratch its values go, in bytes.
struct Escaped {
    const unsigned char* fractions;
    const unsigned char* codes;
    const u32* blocks;
    const u32* starts;
    const unsigned char* escapes;
    const unsigned char* exponents;
    u32 rows;
    u32 cols;
    u32 count;
    u32 pad;
    u64 out;
};

// Block `i % most` of matrix `i / most` of `count`, 128 weights of a row: decoded to `bf16`. An escape past the matrix's last reads
// its last, and a matrix without escapes reads the zero after its common exponents, so that wrong counts read only its own bytes.
extern "C" __global__ void escaped_decode(const Escaped* matrices, unsigned char* scratch, u64 count, u64 most) {
    u64 i = index();
    if (i >= count * most) return;
    const Escaped m = matrices[i / most];
    u64 per_row = m.cols / 128;
    u64 b = i % most;
    if (b >= (u64)m.rows * per_row) return;
    u64 row = b / per_row, first = (b % per_row) * 128;
    u64 at = (u64)m.starts[row] + m.blocks[b];
    const unsigned char* codes = m.codes + row * (m.cols / 8 * 3);
    const unsigned char* fractions = m.fractions + row * m.cols;
    u16* out = (u16*)(scratch + m.out) + row * m.cols;
    for (u64 col = first; col < first + 128; col++) {
        u64 bit = col * 3;
        u32 word = codes[bit >> 3];
        // A code of a row's last weight lies in its byte: the row's codes are whole bytes.
        if ((bit & 7) > 5) word |= (u32)codes[(bit >> 3) + 1] << 8;
        u32 code = (word >> (u32)(bit & 7)) & 7u;
        u32 exponent;
        if (code == 7u) {
            exponent = m.count == 0 ? m.exponents[7] : m.escapes[at < m.count ? at : m.count - 1];
            at++;
        } else {
            exponent = m.exponents[code];
        }
        u32 fraction = fractions[col];
        out[col] = (u16)(((fraction & 0x80u) << 8) | (exponent << 7) | (fraction & 0x7fu));
    }
}
