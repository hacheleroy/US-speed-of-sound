#include <cmath>
#include <complex>
using C=std::complex<float>;
extern "C" void accumulate(const C* iq, float t0, float c, const int* keep, std::complex<double>* out){
 for(int tx=0;tx<180;tx++) for(int t=0;t<1024;t+=2) {
  float r=(t0+(t+0.5f)/13.33f)*c/2000;
  if(r<=0) continue;
  for(int rx=0;rx<180;rx+=4){
   float d=std::abs(tx-rx-1.5f)*0.201f;
   if(2*r<d) continue;
   int z=int((std::sqrt(r*r-0.25f*d*d)+0.28875f)*31/40.94475f+0.5f);
   if(z>=32) continue;
   int x=int((tx+rx+1.5f)*31/358+0.5f);
   int a=(d>=4)+(d>=9)+(d>=17);
   int idx=((a*32+z)*32+x)*65;
   auto f=out+idx;
   auto s=f+4*32*32*65;
   C p[8]; const C* v=iq+(tx*1024+t)*180+rx;
   for(int i=0;i<4;i++){p[i]=v[i];p[i+4]=v[180+i];}
   for(int i=0;i<8;i++)for(int j=0;j<=i;j++){
    auto val=std::complex<double>(p[i]*std::conj(p[j]));
    f[i*8+j]+=val;
    if(keep[tx])s[i*8+j]+=val;
   }
   f[64]+=1.; if(keep[tx])s[64]+=1.;
  }
 }
}
