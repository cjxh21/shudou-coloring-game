// Walk grid coedges without Python tuples per pixel. Both direction and
// insertion order match planar_graph.trace (horizontal before vertical).
#include <cstdint>
#include <vector>

#ifdef _WIN32
#define TRACE_API extern "C" __declspec(dllexport)
#else
#define TRACE_API extern "C"
#endif

// starts has n grid IDs, the first h horizontal and the rest vertical.
// Each directed chain of m edges needs m+1 IDs. Thus 2*n IDs, n+1 offsets
// and n flags suffice, even when all pixels are junctions.
TRACE_API int walk_grid(const int32_t* starts, int n, int h, int size, int stride,
                        int32_t* ids, int32_t* offsets, uint8_t* anchored,
                        int32_t* junctions) try {
    const int step[] = {-1, 1, -stride, stride};
    std::vector<uint8_t> incident(size), seen(size);
    std::vector<int> order;
    order.reserve(n);
    for (int i = 0; i < n; ++i) {
        int a = starts[i], dir = (i < h ? 1 : 3);
        if (a < 0 || a >= size-step[dir]) return -1;
        int b = a+step[dir];
        if (!incident[a]) order.push_back(a);
        if (!incident[b]) order.push_back(b);
        incident[a] |= 1 << dir;
        incident[b] |= 1 << (dir^1);
    }
    auto degree_two = [](unsigned mask) {
        unsigned rest = mask & (mask-1);
        return rest && !(rest & (rest-1));
    };
    int count = 0, p = 0;
    junctions[0] = 0;
    for (int cycles = 0; cycles <= 1; ++cycles) {
        for (int start : order) {
            if (degree_two(incident[start]) != bool(cycles)) continue;
            if (!cycles) {
                if (junctions[0] == n) return -1;
                junctions[++junctions[0]] = start;
            }
            for (int d = 0; d < 4; ++d) {
                if (!(incident[start] & ~seen[start] & (1 << d))) continue;
                if (count >= n || p >= 2*n) return -1;
                offsets[count] = p;
                anchored[count++] = !cycles;
                ids[p++] = start;
                int vertex = start, dir = d;
                for (;;) {
                    seen[vertex] |= 1 << dir;
                    vertex += step[dir];
                    seen[vertex] |= 1 << (dir^1);
                    if (p >= 2*n) return -1;
                    ids[p++] = vertex;
                    if (vertex == start || !degree_two(incident[vertex])) break;
                    const int unused = incident[vertex] & ~seen[vertex];
                    if (!unused) return -1;
                    dir = (unused & 1) ? 0 : (unused & 2) ? 1 : (unused & 4) ? 2 : 3;
                }
            }
        }
    }
    offsets[count] = p;
    return p == n+count ? count : -1;
} catch (...) {
    return -1;
}
