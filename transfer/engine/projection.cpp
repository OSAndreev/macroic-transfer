// Scalar projection of an indefinite quadratic over a triangle times a line.
#include <cmath>
#include <algorithm>
#include <limits>
struct V{
    double x,y;
    V operator+(V v)const{return {x+v.x,y+v.y};}
    V operator-(V v)const{return {x-v.x,y-v.y};}
    V operator*(double s)const{return {x*s,y*s};}
    double dot(V v)const{return x*v.x+y*v.y;}
    double cross(V v)const{return x*v.y-y*v.x;}
};
struct Problem{
    int m; const double* D; V z; double e;
    V tri[3];
    double aa,ab,bb;V h;
    double L,H,lo,hi;V atlo,athi;
    V mul(V v)const{return {aa*v.x+ab*v.y,ab*v.x+bb*v.y};}
    void point(double s,V u){
        if(s<lo){lo=s;atlo=u;}
        if(s>hi){hi=s;athi=u;}
    }
    void face(V u,V v,double l,double r){
        if(l>r)return;
        // beta = u + s*v. Evaluate coefficients from residuals without subtracting large Gram terms.
        double x=z.dot(u),y=z.dot(v)-1;
        double a=y*y-e*v.dot(v),b=x*y-e*u.dot(v),c=x*x-e*(1+u.dot(u));
        for(int j=0;j<m;j++){
            auto row=D+3*j; V w{row[0],row[1]};
            x=w.dot(u)-row[2];y=w.dot(v);
            a+=y*y;b+=x*y;c+=x*x;
        }
        auto put=[&](double s){ if(s>=l&&s<=r)point(s,u+v*s); };
        if((a*l+2*b)*l+c<=0.)put(l);
        if((a*r+2*b)*r+c<=0.)put(r);
        if(a==0.){if(b!=0.)put(-c/(2*b));return;}
        double disc=b*b-a*c;
        if(disc<0.)return;
        double q=-b-std::copysign(std::sqrt(disc),b);
        put(q/a);if(q!=0)put(c/q);
    }
    void run(bool positive){
        tri[0]={-1.,2.};tri[1]=positive?V{0.,0.}:V{-1.,-2.};tri[2]=positive?V{0.,1.}:V{1.,0.};
        aa=z.x*z.x-e;ab=z.x*z.y;bb=z.y*z.y-e;h={0.,0.};
        for(int j=0;j<m;j++){
            auto p=D+j*3;aa+=p[0]*p[0];ab+=p[0]*p[1];bb+=p[1]*p[1];h=h+V{p[0],p[1]}*p[2];
        }
        L=lo=std::numeric_limits<double>::infinity();H=hi=-lo;
        for(V v:tri){L=std::min(L,z.dot(v));H=std::max(H,z.dot(v));}
        L-=std::sqrt(6*e);H+=std::sqrt(6*e);
        for(int i=0;i<3;i++){
            V v=tri[i],d=tri[(i+1)%3]-v;
            face(v,{0.,0.},L,H);
            double curvature=d.dot(mul(d));
            if(curvature<=0.)continue;
            double x=d.dot(h-mul(v))/curvature,y=d.dot(z)/curvature;
            double l=L,r=H;
            if(y!=0.){
                double a=-x/y,b=(1.-x)/y;
                l=std::max(l,std::min(a,b));r=std::min(r,std::max(a,b));
            }else if(x<0.||x>1.)continue;
            face(v+d*x,d*y,l,r);
        }
        double det=aa*bb-ab*ab;
        if(aa<=0.||det<=0.)return;
        auto inv=[&](V v)->V{return {(bb*v.x-ab*v.y)/det,(aa*v.y-ab*v.x)/det};};
        V s=inv(h),t=inv(z);
        double l=L,r=H;
        for(int i=0;i<3;i++){
            V d=tri[(i+1)%3]-tri[i];double x=d.cross(s-tri[i]),y=d.cross(t);
            if(y>0.)l=std::max(l,-x/y);
            else if(y<0.)r=std::min(r,-x/y);
            else if(x<0.)return;
        }
        face(s,t,l,r);
    }
};
extern "C" int complete(int n,int m,const double* D,const double* z,const double* eps,int positive,double* out){
    for(int i=0;i<n;i++){
        Problem f{};f.m=m;f.D=D+3*m*i;f.z={z[2*i],z[2*i+1]};f.e=eps[i];f.run(positive);
        if(f.hi>=f.lo){
            double* y=out+6*i;
            y[0]=f.lo;y[1]=f.hi;y[2]=f.atlo.x;y[3]=f.atlo.y;y[4]=f.athi.x;y[5]=f.athi.y;
        }
    }
    return 0;
}
