// SPDX-License-Identifier: Apache-2.0
// D2Q9. Cell-centred, density-shifted post-collision populations. x is contiguous.
#include <algorithm>
#include <array>
#include <memory>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace {
using Real = float;
using Pop = std::array<Real,9>;
constexpr int ex[] = {0,1,0,-1,0,1,-1,-1,1};
constexpr int ey[] = {0,0,1,0,-1,1,1,-1,-1};
constexpr int opp[] = {0,3,4,1,2,7,8,5,6};
constexpr Real wt[] = {4.f/9,1.f/9,1.f/9,1.f/9,1.f/9,1.f/36,1.f/36,1.f/36,1.f/36};
struct Link {int i,d; Real q;};
struct Span {int a,b;};

inline void macro(const Pop& p,Real& r,Real& j,Real& k){
    r=p[0]+(p[1]+p[3])+(p[2]+p[4])+(p[5]+p[7])+(p[6]+p[8]);
    j=p[1]-p[3]+(p[5]-p[7])-(p[6]-p[8]);
    k=p[2]-p[4]+(p[5]-p[7])+(p[6]-p[8]);
}
inline Pop eq(Real r,Real j,Real k){
    Pop a;
    Real inv=1/(1+r),base=r-1.5f*inv*(j*j+k*k);
    for(int d=0;d<9;d++){
        Real m=ex[d]*j+ey[d]*k;
        a[d]=wt[d]*(base+3*m+4.5f*inv*m*m);
    }
    return a;
}
inline Pop transfer(const Pop& a,Real scale){
    Real r,j,k; macro(a,r,j,k);
    Pop b=eq(r,j,k);
    for(int d=0;d<9;d++) b[d]+=scale*(a[d]-b[d]);
    return b;
}

struct Grid {
    int D, nx, ny, stride, area, off[9];
    Real U,tau;
    std::vector<Real> f, next;
    std::vector<uint8_t> solid;
    std::vector<Link> links;
    std::vector<Span> runs;
    double drag=0,lift=0;
    int pos(int x,int y)const{return (y+1)*stride+x+1;}
    Pop get(int i)const{Pop p;for(int d=0;d<9;d++)p[d]=f[i+d*area];return p;}
    void put(int i,const Pop& p){for(int d=0;d<9;d++)f[i+d*area]=p[d];}
    Real inflow(int y)const{Real t=(y+.5f)/ny;return 6*U*t*(1-t);}
    Grid(int diam,Real speed): D(diam), nx(22*D), ny(41*D/10), stride(nx+2),area((ny+2)*stride),
        U(speed),tau(.5f+3*speed*D/100),f(9*area),next(9*area),solid(area){
        for(int d=0;d<9;d++)off[d]=ex[d]+ey[d]*stride;
        for(int y=0;y<ny;y++)for(int x=0;x<nx;x++){
            const double a=x+.5-2*D,b=y+.5-2*D;
            const int i=pos(x,y);
            solid[i]=a*a+b*b<=.25*D*D;
            if(!solid[i]){
                Real pert=.035*speed*std::exp(-((a/D-1.5)*(a/D-1.5)+b*b/(D*D))/.48);
                put(i,eq(0,inflow(y),pert));
            }
        }
        for(int y=0;y<ny;y++)for(int x=0;x<nx;x++){
            int i=pos(x,y);
            if(solid[i])continue;
            for(int d=1;d<9;d++) if(solid[i+off[d]]){
                double a=x+.5-2*D,b=y+.5-2*D, dot=a*ex[d]+b*ey[d];
                int l=ex[d]*ex[d]+ey[d]*ey[d];
                double q=(-dot-std::sqrt(std::max(0.,dot*dot-l*(a*a+b*b-.25*D*D))))/l;
                links.push_back({i,d,Real(q)});
            }
        }
        build(nullptr);
    }
    void build(const uint8_t* active){
        runs.clear();
        for(int y=0;y<ny;y++){
            int first=-1;
            for(int x=0;x<=nx;x++){
                int i=pos(x,y);
                bool fluid=x<nx && !solid[i] && (!active || active[i]);
                if(fluid && first<0)first=i;
                if(!fluid && first>=0){runs.push_back({first,i});first=-1;}
            }
        }
    }
    void outer(){
        // Prescribed parabolic inlet flux, zero gauge pressure outlet (anti-bounce-back).
        for(int y=0;y<ny;y++){
            int a=pos(0,y), b=pos(nx-1,y);
            Real r,j,k; macro(get(b),r,j,k);
            j/=(1+r); k/=(1+r);
            for(int d:{1,5,8}) f[a-off[d]+d*area]=f[a+opp[d]*area]+6*wt[d]*inflow(y);
            for(int d:{3,6,7}){
                Real c=-j+ey[d]*k;
                f[b-off[d]+d*area]=-f[b+opp[d]*area]+wt[d]*(9*c*c-3*(j*j+k*k));
            }
        }
        for(int x=0;x<nx;x++)for(int d:{2,5,6}){
            int a=pos(x,0),b=pos(x,ny-1);
            f[a-off[d]+d*area]=f[a+opp[d]*area];
            f[b+off[d]+opp[d]*area]=f[b+d*area];
        }
    }
    void cylinder(){
        // Interpolated no-slip reflection. Both values are shifted by wt[d],
        // whose force cancels on the closed surface.
        double fx=0,fy=0;
        for(auto link:links){
            int d=link.d,i=link.i,o=opp[d],s=off[d];
            Real q=link.q, out=f[i+d*area];
            Real back=q<.5f ? 2*q*out+(1-2*q)*f[i-s+d*area]
                            : (out+(2*q-1)*f[i+o*area])/(2*q);
            f[i+s+o*area]=back;
            fx+=(out+back)*ex[d]; fy+=(out+back)*ey[d];
        }
        drag=2*fx/(D*U*U); lift=2*fy/(D*U*U);
    }
    void step(bool walls){
        if(walls)outer();
        cylinder();
        // Fused pull streaming and two-relaxation collision, odd relaxation = 1.
        const Real om=1/tau, alpha=.5f*(1-om);
        const int z=area,h=stride;
        const Real* __restrict a=f.data();
        Real* __restrict b=next.data();
        for(const Span& run:runs){
            for(int i=run.a;i<run.b;i++){
                Real p0=a[i],p1=a[i+z-1],p2=a[i+2*z-h],p3=a[i+3*z+1],p4=a[i+4*z+h];
                Real p5=a[i+5*z-h-1],p6=a[i+6*z-h+1],p7=a[i+7*z+h+1],p8=a[i+8*z+h-1];
                Real r=p0+(p1+p3)+(p2+p4)+(p5+p7)+(p6+p8);
                Real j=p1-p3+(p5-p7)-(p6-p8), k=p2-p4+(p5-p7)+(p6-p8);
                Real s=1/(1+r), t=r-1.5f*s*(j*j+k*k);
                Real e1=alpha*(p1+p3)+(om/9)*(t+4.5f*s*j*j);
                Real e2=alpha*(p2+p4)+(om/9)*(t+4.5f*s*k*k);
                Real e5=alpha*(p5+p7)+(om/36)*(t+4.5f*s*(j+k)*(j+k));
                Real e6=alpha*(p6+p8)+(om/36)*(t+4.5f*s*(j-k)*(j-k));
                b[i]=(1-om)*p0+(om*4/9)*t;
                b[i+z]=e1+j/3; b[i+3*z]=e1-j/3;
                b[i+2*z]=e2+k/3; b[i+4*z]=e2-k/3;
                b[i+5*z]=e5+(j+k)/12; b[i+7*z]=e5-(j+k)/12;
                b[i+6*z]=e6+(k-j)/12; b[i+8*z]=e6-(k-j)/12;
            }
        }
        f.swap(next);
    }
    void field(Real* dest)const{
        for(int y=0;y<ny;y++)for(int x=0;x<nx;x++){
            int i=pos(x,y);
            Real r=0,j=0,k=0;
            if(!solid[i])macro(get(i),r,j,k);
            *dest++=r; *dest++=j/((1+r)*U); *dest++=k/((1+r)*U);
        }
    }
    void init(const Real* data){
        for(int y=0;y<ny;y++)for(int x=0;x<nx;x++,data+=3){
            int i=pos(x,y);
            if(!solid[i]) put(i,eq(data[0],data[1]*U*(1+data[0]),data[2]*U*(1+data[0])));
        }
    }
};

struct Interface {
    int dst, c00;
    int dx,dy;
    Pop old;
    Pop sample(const Grid& c,Real scale)const{
        Pop x;
        for(int d=0;d<9;d++){
            const Real* a=c.f.data()+c00+d*c.area;
            // Lagrange polynomial at a quarter of a parent cell, applied
            // in each direction. Align the positive axis with the child.
            auto strip=[&](int k){return -3*a[k-dx]+30*a[k]+5*a[k+dx];};
            x[d]=(-3*strip(-dy)+30*strip(0)+5*strip(dy))*(1.f/1024);
        }
        return transfer(x,scale);
    }
};
struct Covered {int cr,fi;};
struct Domain {
    Grid c;
    std::unique_ptr<Grid> fine;
    std::vector<uint8_t> active;
    std::vector<Interface> ghosts;
    std::vector<Covered> covered,edge;
    Real ratio=1;
    Domain(int d, Real u):c(d,u){}
    Interface stencil(int x,int y)const{
        return {fine->pos(x,y),c.pos(x/2,y/2),2*(x%2)-1,(2*(y%2)-1)*c.stride,{}};
    }
    void restrict_cells(const std::vector<Covered>& what){
        const Grid& f=*fine;
        for(auto pair:what){
            int i=pair.fi;
            Pop p;
            for(int d=0;d<9;d++){
                const Real* a=f.f.data()+i+d*f.area;
                p[d]=.25f*((a[0]+a[1])+(a[f.stride]+a[f.stride+1]));
            }
            // A curved wall can cut the four-child footprint. Do not average
            // ghost values in the solid into a physical field sample.
            if(f.solid[i]||f.solid[i+1]||f.solid[i+f.stride]||f.solid[i+f.stride+1]){
                p.fill(0);
                int count=0;
                for(int ptr:{i,i+1,i+f.stride,i+f.stride+1}) if(!f.solid[ptr]){
                    for(int d=0;d<9;d++) p[d]+=f.f[ptr+d*f.area];
                    ++count;
                }
                if(!count)continue;
                for(auto& val:p)val/=count;
            }
            c.put(pair.cr,transfer(p,1/ratio));
        }
    }
    int refine(const uint8_t* mask){
        if(!fine){
            fine.reset(new Grid(2*c.D,c.U));
            active.resize(fine->area);
            // Ratio of POST-collision non-equilibrium parts with acoustic scaling.
            ratio=(fine->tau-1)/(2*(c.tau-1));
        } else restrict_cells(covered);
        Grid& f=*fine;
        ghosts.clear(); covered.clear(); edge.clear();
        std::vector<uint8_t> flags(f.area);
        for(int y=0;y<c.ny;y++)for(int x=0;x<c.nx;x++) if(mask[y*c.nx+x]){
            if(x<2||y<2||x>=c.nx-2||y>=c.ny-2)return -1;
            int i=c.pos(x,y), j=f.pos(2*x,2*y);
            if(!c.solid[i]){
                covered.push_back({i,j});
                bool band=false;
                for(int dy=-2;dy<=2;dy++)for(int dx=-2;dx<=2;dx++)
                    if(!mask[(y+dy)*c.nx+x+dx])band=true;
                if(band)edge.push_back({i,j});
            }
            for(int yy=2*y;yy<2*y+2;yy++)for(int xx=2*x;xx<2*x+2;xx++){
                int a=f.pos(xx,yy);
                flags[a]=1;
                if(!active[a]&&!f.solid[a])f.put(a,stencil(xx,yy).sample(c,ratio));
            }
        }
        for(auto l:f.links)if(!flags[l.i]||!flags[l.i-f.off[l.d]])return -2;
        for(int y=0;y<f.ny;y++)for(int x=0;x<f.nx;x++){
            int i=f.pos(x,y);
            if(flags[i]) continue;
            for(int d=1;d<9;d++)if(flags[i+f.off[d]]){
                ghosts.push_back(stencil(x,y)); break;
            }
        }
        active.swap(flags);
        f.build(active.data());
        return int(ghosts.size());
    }
    void advance(double* out){
        if(!fine){
            c.step(true);
            out[0]=c.drag; out[1]=c.lift;
            return;
        }
        Grid& f=*fine;
        for(auto& link:ghosts){
            link.old=link.sample(c,ratio);
            f.put(link.dst,link.old);
        }
        f.step(false);
        double fx=f.drag,fy=f.lift;
        c.step(true);
        for(auto& link:ghosts){
            Pop temp=link.sample(c,ratio);
            for(int d=0;d<9;d++)temp[d]=.5f*(temp[d]+link.old[d]);
            f.put(link.dst,temp);
        }
        f.step(false);
        // The two-cell overlap supplies all coarse streaming and interpolation
        // stencils near the interface. Interior cells sync on regrid and export.
        restrict_cells(edge);
        out[0]=(fx+f.drag)*.5; out[1]=(fy+f.lift)*.5;
    }
    void field(Real* dst){
        if(fine)restrict_cells(covered);
        c.field(dst);
    }
};
}
extern "C" {
Domain* create_grid(int d,float u){try{return new Domain(d,u);}catch(...){return nullptr;}}
int local_grid(Domain* p,const uint8_t* mask){try{return p->refine(mask);}catch(...){return -3;}}
void init_child(Domain* p,const Real* buffer){if(p->fine)p->fine->init(buffer);}
void destroy_grid(Domain* p){delete p;}
void advance_grid(Domain* p,int steps,double* forces){
    for(int i=0;i<steps;i++)p->advance(forces+2*i);
}
void export_grid(Domain* p,Real* buffer){p->field(buffer);}
void init_grid(Domain* p,const Real* buffer){p->c.init(buffer);}
}
