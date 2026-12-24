// Time domain double focusing. iq is [tx,time,rx]. Times in microseconds.
#include <complex>
#include <cmath>
using C=std::complex<float>;
extern "C" void focus(int n,const C* iq,float t0,const float* times,C* out){
 #pragma omp parallel for schedule(static)
 for(int q=0;q<n*5;++q){
  int p=q/5,d=q%5;
  const float* t=times+(p*5+d)*180;
  const float* r=times+(p*5+4-d)*180;
  C demod[180];
  for(int j=0;j<180;++j) demod[j]=std::polar(1.f,40.84070450f*r[j]);
  for(int i=0;i<180;i++){
   C sum(0);
   for(int j=0;j<180;j++){
    float a=(t[i]+r[j]-t0)*13.33f;
    if(a<0 || a>=1023)continue;
    int k=int(a);
    const C* v=iq+(i*1024+k)*180+j;
    sum+=(v[0]+(a-k)*(v[180]-v[0]))*demod[j];
   }
   out[q*180+i]=sum*std::polar(1.f,40.84070450f*t[i])/180.f;
  }
 }
}
