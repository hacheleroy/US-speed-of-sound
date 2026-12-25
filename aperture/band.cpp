// Coherent focusing for a 30-Tx subset. Geometry and times from nvraw.focus.
#include <complex>
#include <cmath>
using C = std::complex<float>;
extern "C" void band(int count, int width, const int *tx, const C *iq, float t0,
                     const float *time, C *out) {
  #pragma omp parallel for schedule(static)
  for (int p = 0; p < count * width; ++p) {
    const auto *a = time + p * 180;
    const auto *b = time + (p + width - 1 - 2 * (p % width)) * 180;
    C phase[180];
    for (int j = 0; j < 180; ++j) phase[j] = std::polar(1.f,40.84070450f*b[j]);
    for (int i = 0; i < 30; ++i) {
      C sum(0);
      for (int j = 0; j < 180; ++j) {
        float s = (a[tx[i]] + b[j] - t0) * 13.33f;
        if (s < 0 || s >= 1023) continue;
        int k = int(s);
        const auto *v = iq + (i*1024+k)*180+j;
        sum += (v[0]+(s-k)*(v[180]-v[0]))*phase[j];
      }
      out[p*30+i] = sum*std::polar(1.f,40.84070450f*a[tx[i]])/180.f;
    }
  }
}
