// Per-channel accumulator for full prefixes. No selection code.
#include <cmath>
extern "C" void evaluate(int n,int L,int S,int A,const int* ends,
    const float *const *P,const float *Y,const double *W,double *out) {
 for(int i=0;i<n;++i){
   double ab[32]={},sq[32]={},level[32]={},total[32]={};
   for(int s=0;s<S;++s){
     int h=ends[s];
     if(i+h>L)break;
     auto w=W+((i/12)*S+s)*A*14;
     for(int b=s?ends[s-1]:0;b<h;b+=12){
       double m[7]={},v[7][12];
       for(int r=0;r<7;r++){
         auto p=P[r]+i*ends[S-1]+b;
         for(int j=0;j<12;j++){v[r][j]=double(p[j])-Y[i+b+j];m[r]+=v[r][j];}
         m[r]/=12.;
         for(int j=0;j<12;j++)v[r][j]-=m[r];
       }
       for(int a=0;a<A;++a){
         auto t=w+a*14;
         double avg=0;
         for(int r=0;r<7;++r)avg+=t[r]*m[r];
         double x=0,y=0;
         #pragma omp simd reduction(+:x,y)
         for(int j=0;j<12;j++){
            double e=avg+t[7]*v[0][j]+t[8]*v[1][j]+t[9]*v[2][j]+t[10]*v[3][j]+t[11]*v[4][j]+t[12]*v[5][j]+t[13]*v[6][j];
            x+=std::abs(e);y+=e*e;
         }
         ab[a]+=x;sq[a]+=y;total[a]+=avg*12.;level[a]+=12.*avg*avg;
       }
     }
     for(int k=0;k<A;k++){
       double* z=out+((s*n+i)*A+k)*6;
       double whole=total[k]*total[k]/(h*h);
       z[0]+=level[k]/h;z[1]+=(sq[k]-level[k])/h;z[2]+=ab[k]/h;
       z[3]+=sq[k]/h;z[4]+=whole;z[5]+=sq[k]/h-whole;
     }
   }
 }
}
