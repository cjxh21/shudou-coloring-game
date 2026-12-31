// Offline segmentation experiment. Faces only grow across a shared pixel side.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

namespace {
struct Face {
    int parent, mass;
    float l, u, v, pressure;
};

struct Edge {
    int a, b, sides;
    float cost;
};

float distance2(const Face& a, const Face& b) {
    float l=a.l-b.l, u=a.u-b.u, v=a.v-b.v;
    return l*l + u*u + v*v;
}

struct Graph {
    std::vector<Face> faces;
    std::vector<Edge> edges;
    explicit Graph(int n): faces(n) {}

    int root(int i) {
        while (faces[i].parent != i) {
            i = faces[i].parent = faces[faces[i].parent].parent;
        }
        return i;
    }
    void join(int a, int b) {
        if (faces[a].mass < faces[b].mass) std::swap(a,b);
        auto& x = faces[a];
        auto& y = faces[b];
        y.parent = a;
        x.mass += y.mass;
        float f = float(y.mass)/x.mass;
        x.l += f*(y.l-x.l);
        x.u += f*(y.u-x.u);
        x.v += f*(y.v-x.v);
        x.pressure = std::min(x.pressure,y.pressure);
    }
    void update() {
        size_t n = 0;
        for (auto e : edges) {
            int a=root(e.a), b=root(e.b);
            if (a != b) edges[n++] = {std::min(a,b),std::max(a,b),e.sides,0};
        }
        edges.resize(n);
        std::sort(edges.begin(),edges.end(),[](const Edge& x, const Edge& y){
            return x.a != y.a ? x.a < y.a : x.b < y.b;
        });
        n=0;
        for (auto e : edges) {
            if (n && edges[n-1].a==e.a && edges[n-1].b==e.b) edges[n-1].sides += e.sides;
            else edges[n++]=e;
        }
        edges.resize(n);
    }
    // Ward's squared error per unit of removed interface. Saturating the
    // thickness factor avoids splitting broad, gently varying expanses.
    float score(int a, int b, int length, bool guided) {
        const auto& x=faces[a];
        const auto& y=faces[b];
        float area = float(x.mass)*y.mass/(x.mass+y.mass);
        float thickness = std::clamp(area/(length+1.f),.16f,4.f);
        float d = distance2(x,y);
        if (!guided && std::min(x.mass,y.mass)<4) {
            // Antialiasing leaves one-sample transitions. An isolated bright
            // extremum, unlike a transition, can be a real specular mark.
            bool glint=(x.mass<4 && x.pressure<1) || (y.mass<4 && y.pressure<1);
            if (!glint || d<45.f*45.f) return d*thickness*.003f;
        }
        if (!guided) return d*thickness;
        float p=std::min(x.pressure,y.pressure);
        if (p<=0.f) return std::numeric_limits<float>::infinity();
        return d*thickness/(p*p);
    }
    void simplify(float limit, bool guided) {
        update();
        for (float step : {.30f,.48f,.72f,1.f,1.f,1.f}) {
            float bound=limit*limit*step*step;
            size_t n=0;
            for (size_t i=0; i<edges.size(); ++i) {
                auto& e=edges[i];
                e.cost=score(e.a,e.b,e.sides,guided);
                if (e.cost<=bound) std::swap(edges[n++],e);
            }
            if (!n) continue;
            std::sort(edges.begin(),edges.begin()+n,[](const Edge& a, const Edge& b){
                if (a.cost!=b.cost) return a.cost<b.cost;
                return a.a!=b.a ? a.a<b.a : a.b<b.b;
            });
            for (size_t i=0; i<n; ++i) {
                const auto& e=edges[i];
                int a=root(e.a), b=root(e.b);
                if (a!=b && score(a,b,e.sides,guided)<=bound) join(a,b);
            }
            update();
        }
    }
};
}

EXPORT int partition_graph(const float* data, int w, int h, float limit, int* out) try {
    int n=w*h;
    Graph g(n);
    // A bounded initial pass contracts only flat interiors. Compare component
    // means too, so chains of individually similar pixels cannot cross a ramp.
    std::array<std::vector<int>, 14> buckets;
    for (int i=0;i<n;++i) {
        g.faces[i]={i,1,data[4*i],data[4*i+1],data[4*i+2],data[4*i+3]};
        auto add=[&](int j, int axis) {
            float d=distance2(g.faces[i],g.faces[j]);
            if (d<49.f) buckets[std::min(13,int(std::sqrt(d)*2))].push_back(i*2+axis);
        };
        if (i%w) add(i-1,0);
        if (i>=w) add(i-w,1);
    }
    for (auto& bin : buckets) {
        for (int k: bin) {
            int a=g.root(k/2), b=g.root(k/2-((k&1)?w:1));
            if (a!=b && distance2(g.faces[a],g.faces[b])<49.f) g.join(a,b);
        }
    }
    for (int i=0;i<n;++i) {
        int a=g.root(i);
        if (i%w && a!=g.root(i-1)) g.edges.push_back({a,g.root(i-1),1,0});
        if (i>=w && a!=g.root(i-w)) g.edges.push_back({a,g.root(i-w),1,0});
    }
    g.simplify(limit,false);
    std::fill(out,out+n,0);
    int last=0;
    std::vector<int> ids(n);
    for (int i=0;i<n;++i) {
        int& k=ids[g.root(i)];
        if (!k) k=++last;
        out[i]=k;
    }
    return last;
} catch (...) { return -1; }

EXPORT int merge_graph(const float* features, int n, const int* links, int count,
                       float limit, int* index) try {
    Graph g(n);
    for (int i=0;i<n;++i) {
        auto p=features+5*i;
        g.faces[i]={i,int(p[0]),p[1],p[2],p[3],p[4]};
    }
    for (int i=0;i<count;++i) {
        auto p=links+3*i;
        g.edges.push_back({p[0],p[1],p[2],0});
    }
    g.simplify(limit,true);
    for (int i=0;i<n;++i) index[i]=g.root(i);
    return 0;
} catch (...) { return -1; }
