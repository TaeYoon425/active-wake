// SPDX-License-Identifier: Apache-2.0
// Reuse the same channel physics and boundary links for every method.
#include "channel.cpp"

namespace {
inline void coarse_step(Grid& c, Real scale, Real skew){
    // Only the prescribed inlet flux uses the time-dependent reference speed.
    const Real u=c.U;
    c.U=u*scale;
    c.flow.skew=skew;
    c.outer();
    c.U=u;
    c.step(false);
}
}

extern "C" int thin_overlap(Domain* p){
    auto& f=*p->fine;
    auto& active=p->active;
    // Only one parent overlap is needed when the midpoint uses the previous value.
    p->edge.erase(std::remove_if(p->edge.begin(),p->edge.end(),[&](Covered cell){
        for(int dy=-1;dy<=1;++dy)
          for(int dx=-1;dx<=1;++dx)
            if(!active[cell.fi+2*(dy*f.stride+dx)])return false;
        return true;
    }),p->edge.end());
    // Existing rim collisions are overwritten before any subsequent pull.
    return int(p->edge.size());
}
extern "C" void driven_steps(Domain* p, int steps, const double* input, double* force, int mode){
    auto& c=p->c;
    for(int i=0;i<steps;++i){
        const Real speed=input[2*i], skew=input[2*i+1];
        if(!p->fine){
            coarse_step(c,speed,skew);
            force[2*i]=c.drag;
            force[2*i+1]=c.lift;
            continue;
        }
        auto& f=*p->fine;
        // Fill both ghost buffers before subcycling. At frame boundaries
        // (including every regrid) hold the first half-step to reset history.
        const bool extrapolate = mode && (c.steps % (2*c.D));
        for(auto& link:p->ghosts){
            Pop a=link.sample(c,p->ratio);
            f.put(link.dst,a);
            if(mode){
                for(int j=0;j<9;j++){
                    const Real mid = extrapolate ? a[j]+.5f*(a[j]-link.old[j]) : a[j];
                    f.next[link.dst+j*f.area]=mid;
                }
            }
            link.old=a;
        }
        f.step(false);
        const double fx=f.drag,fy=f.lift;
        coarse_step(c,speed,skew);
        if(!mode)for(auto& link:p->ghosts){
            Pop mid=link.sample(c,p->ratio);
            for(int j=0;j<9;j++)mid[j]=.5f*(mid[j]+link.old[j]);
            f.put(link.dst,mid);
        }
        f.step(false);
        // A second difference smooths the upstream restriction and partially
        // removes box averaging downstream. This is an experimental closure.
        if(!mode) p->restrict_cells(p->edge);
        else for(auto cell:p->edge){
            const int r=cell.fi, h=f.stride;
            Pop a;
            const int j=p->active[r+2]?r+1:r;
            const int k=p->active[r+2*h]?r+h:r;
            const bool up=(cell.cr%c.stride-1) < 2*c.D;
            const Real coeff=up ? -3.f/64 : 1.f/64;
            for(int d=0;d<9;++d){
                const Real *b=f.f.data()+d*f.area;
                auto X=[&](int pos){return b[pos]+b[pos+h];};
                auto Y=[&](int pos){return b[pos]+b[pos+1];};
                const Real pxx=X(j-1)+X(j+1)-2*X(j);
                const Real pyy=Y(k-h)+Y(k+h)-2*Y(k);
                a[d]=.25f*(X(r)+X(r+1))-coeff*(pxx+pyy);
            }
            c.put(cell.cr,transfer(a,1/p->ratio));
        }
        force[2*i]=.5*(fx+f.drag);
        force[2*i+1]=.5*(fy+f.lift);
    }
}
