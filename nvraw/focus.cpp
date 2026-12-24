// IQ input is [tx, time, rx] in row-major order. Delays in microseconds.
#include <cmath>
#include <complex>

using z = std::complex<float>;

extern "C" void das(int n, const z* iq, const float* t, const int* ap,
                    float fs, float fc, float t0, float* results){
    #pragma omp parallel for schedule(dynamic,128)
    for (int p=0; p<n; ++p) {
        const int lo=ap[2*p], hi=ap[2*p+1];
        const float* dt=t+180*p;
        z phase[180];
        for(int i=lo;i<hi;++i) phase[i]=std::polar(1.f,6.283185307f*fc*dt[i]);
        z sum(0);
        float energy=0;
        int count=0;
        for(int i=lo;i<hi;++i){
            z row(0);
            for (int j=lo;j<hi;++j){
                const float k=fs*(dt[i]+dt[j]-t0);
                if(k<0 || k>=1023)continue;
                int a=int(k);
                const z *v=iq+(i*1024+a)*180+j;
                z y=v[0]+(k-a)*(v[180]-v[0]);
                row+=y*phase[j];
                energy+=std::norm(y);
                count++;
            }
            sum+=row*phase[i];
        }
        results[2*p]=count ? std::abs(sum)/count : 0;
        results[2*p+1]=energy ? std::norm(sum)/(count*energy) : 0;
    }
}
