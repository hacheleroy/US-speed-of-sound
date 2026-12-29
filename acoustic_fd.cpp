// Lossless constant-density acoustics inside a damped outer layer.
// Four simultaneous fields per transmit: background, tangent, weak, strong.
#include <vector>
#include <algorithm>
extern "C" void solve(int nx,int nz,int nt,int ns,int nr,const int* src,
                     const int* rx,const float* wave,const float* speed,
                     const float* contrast,const float* damp,
                     const float* levels,float* output) {
    const int size=nx*nz;
    std::vector<float> prev(4*size),cur(4*size),factor(4*size);
    for(int f=0;f<4;++f)
        for(int i=0;i<size;++i)
            factor[f*size+i]=speed[i]/(12.f*(1.f+(f<2?0.f:levels[f-2]*contrast[i])));
    for(int shot=0;shot<ns;++shot){
        std::fill(prev.begin(),prev.end(),0.f);
        std::fill(cur.begin(),cur.end(),0.f);
        for(int t=0;t<nt;++t){
            for(int f=0;f<4;++f){
                float* old=prev.data()+f*size;
                const float* a=cur.data()+f*size;
                const float* r=factor.data()+f*size;
                for(int z=2;z<nz-2;++z){
                    for(int i=z*nx+2;i<(z+1)*nx-2;++i){
                        const float lap=16.f*(a[i-1]+a[i+1]+a[i-nx]+a[i+nx])
                            -(a[i-2]+a[i+2]+a[i-2*nx]+a[i+2*nx])-60.f*a[i];
                        old[i]=(2.f*a[i]-(1.f-damp[i])*old[i]+r[i]*lap)/(1.f+damp[i]);
                        if(f==1){
                            const float* p=cur.data();
                            float lap0=16.f*(p[i-1]+p[i+1]+p[i-nx]+p[i+nx])
                                -(p[i-2]+p[i+2]+p[i-2*nx]+p[i+2*nx])-60.f*p[i];
                            old[i]-=contrast[i]*r[i]*lap0/(1.f+damp[i]);
                        }
                    }
                }
                if(f!=1) old[src[shot]]+=wave[t];
                for(int j=0;j<nr;++j)
                    output[((shot*4+f)*nr+j)*nt+t]=old[rx[j]];
            }
            prev.swap(cur);
        }
    }
}
