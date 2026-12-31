// Optional kernels for flat-color region growing and shared-boundary validation.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#ifdef _WIN32
#define FLAT_API extern "C" __declspec(dllexport)
#else
#define FLAT_API extern "C"
#endif

// Jacobi relaxation on a one-pixel padded grid. Read the previous wave
// completely before publishing the next, preserving the Python tie order.
FLAT_API int grow(int32_t* ids, int size, int step, const int32_t* todo,
                  const float* weights, int n) try {
    constexpr float inf = std::numeric_limits<float>::infinity();
    int directions[] = {-1, 1, -step, step};
    std::vector<float> cost(size, inf), next_cost(n);
    std::vector<int32_t> next_id(n), pending(n);
    for (int i = 0; i < size; ++i) if (ids[i]) cost[i] = 0;
    for (int i = 0; i < n; ++i) pending[i] = i;
    int64_t budget = 160000000;
    for (int remaining = n; remaining;) {
        budget -= remaining;
        if (budget < 0) return -2;
        int changes = 0;
        float bound = inf;
        for (int k = 0; k < remaining; ++k) {
            const int i = pending[k], p = todo[i];
            float best = cost[p];
            int label = ids[p];
            for (int j = 0; j < 4; ++j) {
                const int q = p + directions[j];
                const float candidate = cost[q] + weights[i * 4 + j];
                if (candidate < best) { best = candidate; label = ids[q]; }
            }
            if (best < cost[p]) {
                ++changes;
                bound = std::min(bound, best);
            }
            next_cost[i] = best;
            next_id[i] = label;
        }
        if (!changes) break;
        int left = 0;
        for (int k = 0; k < remaining; ++k) {
            const int i = pending[k], p = todo[i];
            ids[p] = next_id[i];
            cost[p] = next_cost[i];
            if (next_cost[i] >= bound) pending[left++] = i;
        }
        remaining = left;
    }
    return 0;
} catch (...) { return -1; }

// Emit intersecting chords in the same x-sweep order as the pinned engine.
// The caller refines the hits on the original curves. No quadratic pair arrays.
FLAT_API int hits(int n, const int64_t* order, const int64_t* curve,
                  const double* a, const double* b, int cap, double* output) {
    int count = 0;
    for (int i = 0; i < n; ++i) {
        const int x = int(order[i]);
        const double *p = a + 2*x, *r = b + 2*x;
        const double xmax = std::max(p[0], r[0]);
        const double ymin = std::min(p[1], r[1]), ymax = std::max(p[1], r[1]);
        const double ux = r[0]-p[0], uy = r[1]-p[1];
        for (int j = i+1; j < n; ++j) {
            const int y = int(order[j]);
            const double *q = a + 2*y, *s = b + 2*y;
            if (std::min(q[0], s[0]) > xmax) break;
            if (std::min(q[1], s[1]) > ymax || std::max(q[1], s[1]) < ymin) continue;
            if (curve[x] == curve[y] && std::abs(x-y) <= 1) continue;
            const double vx = s[0]-q[0], vy = s[1]-q[1];
            const double det = ux*vy - uy*vx;
            if (std::abs(det) <= 1e-10) continue;
            const double wx = q[0]-p[0], wy = q[1]-p[1];
            const double t = (wx*vy - wy*vx) / det, u = (wx*uy - wy*ux) / det;
            if (t < -1e-8 || t > 1+1e-8 || u < -1e-8 || u > 1+1e-8) continue;
            if (count == cap) return -1;
            double* row = output + 4*count++;
            row[0] = x; row[1] = y; row[2] = t; row[3] = u;
        }
    }
    return count;
}
