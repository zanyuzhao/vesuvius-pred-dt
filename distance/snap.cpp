// Finite-volume, two-class signed Euclidean distance, radius 48.
// Input is uint8 ZYX. Signed intermediate values are clipped squared distances.
// Only the requested core survives a processed axis. Remaining axes keep halos.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

namespace {
using D = int16_t;
constexpr int R=48, cap=R*R, limit=512;

template<class F> void lines(int n, int workers, F fn) {
    workers=std::min(n, workers);
    std::vector<std::thread> threads;
    threads.reserve(workers-1);
    try {
        for (int i=1; i<workers; ++i)
            threads.emplace_back(fn, n*i/workers, n*(i+1)/workers);
    } catch (...) {
        for (auto& t: threads) t.join();
        throw;
    }
    fn(0,n/workers);
    for (auto& t: threads) t.join();
}

struct Envelope {
    int pos[limit+2], cost[limit+2], first[limit+2], size;
    void add(int q, int v) {
        if (v>=cap) return;
        int from=0;
        while (size) {
            int k=size-1, p=pos[k];
            // First integer where q is no worse than p. For a nonpositive
            // numerator the previous candidate loses throughout [0,n).
            int num=(q-p)*(q+p)+v-cost[k], den=2*(q-p);
            from=num<=0?0:(num+den-1)/den;
            if (from>first[k]) break;
            --size;
        }
        pos[size]=q; cost[size]=v; first[size]=size?from:0;
        ++size;
    }
};

// For a constant-class run, any foreign-class slice farther than its
// immediate neighbour is dominated by that neighbour at the same XY.
// Each same-class slice contributes its previous-axis cost + squared offset.
template<class F> inline void extend(const D* a, int n, int lo, int hi, F save) {
    Envelope env;
    int l=0;
    while (l<hi) {
        bool fg=a[l]>0;
        int r=l+1;
        while (r<n && (a[r]>0)==fg) ++r;
        if (r>lo) {
            env.size=0;
            if (l>0) env.add(l-1,0);
            for (int q=l; q<r; ++q) env.add(q,std::abs(int(a[q])));
            if (r<n) env.add(r,0);
            int k=0;
            for (int j=std::max(lo,l); j<std::min(hi,r); ++j) {
                int v=cap;
                if (env.size) {
                    while (k+1<env.size && env.first[k+1]<=j) ++k;
                    int d=j-env.pos[k];
                    v=std::min(cap,env.cost[k]+d*d);
                }
                save(j-lo,fg,v);
            }
        }
        l=r;
    }
}
}

extern "C" int signed_core(const uint8_t* input, uint8_t* output,
                           int Z,int Y,int X,int z0,int y0,int x0,
                           int z1,int y1,int x1,int workers) {
    if (!input || !output || workers<1 || workers>4 ||
        std::max({Z,Y,X})>limit || std::min({z0,y0,x0})<0 ||
        z1>Z || y1>Y || x1>X || z1<=z0 || y1<=y0 || x1<=x0) return 1;
    const int W=x1-x0,H=y1-y0;
    try {
        std::vector<D> a(Z*Y*W);
        lines(Z*Y,workers,[&](int begin,int end){
            for (int i=begin;i<end;++i) {
                auto src=input+i*X;
                D* dst=a.data()+i*W;
                int l=0;
                while (l<x1) {
                    bool fg=src[l]!=0;
                    int r=l+1;
                    while (r<X && (src[r]!=0)==fg) ++r;
                    for (int j=std::max(x0,l); j<std::min(x1,r); ++j) {
                        int d=std::min(l?j-l+1:R,r<X?r-j:R);
                        d=std::min(d,R);
                        dst[j-x0]=fg?d*d:-d*d;
                    }
                    l=r;
                }
            }
        });
        std::vector<D> b(Z*H*W);
        lines(Z,workers,[&](int start,int end){
            D col[limit];
            for (int z=start; z<end; ++z) for(int x=0;x<W;++x) {
                for(int y=0;y<Y;++y) col[y]=a[(z*Y+y)*W+x];
                extend(col,Y,y0,y1,[&](int y,bool fg,int v){
                    b[(z*H+y)*W+x]=fg?v:-v;
                });
            }
        });
        std::array<uint8_t,cap+1> rounded;
        for(int i=0;i<=cap;++i) rounded[i]=uint8_t(std::sqrt(double(i))+0.5);
        lines(H*W,workers,[&](int start,int end){
            D col[limit];
            for (int i=start; i<end; ++i) {
                for(int z=0;z<Z;++z) col[z]=b[z*H*W+i];
                extend(col,Z,z0,z1,[&](int z,bool fg,int v){
                    output[z*H*W+i]=fg?127+rounded[v]:128-rounded[v];
                });
            }
        });
    } catch (...) {return 2;}
    return 0;
}
