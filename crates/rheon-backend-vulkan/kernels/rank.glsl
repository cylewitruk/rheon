// Ties include signed zeros. All NaNs sort after numbers.
bool before(float a, uint ia, float b, uint ib) {
    if (isnan(a)!=isnan(b)) return isnan(b);
    if (!isnan(a) && a!=b) return a>b;
    return ia<ib;
}
