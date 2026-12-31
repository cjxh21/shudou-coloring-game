// Native kernels for planar_fit's small, repeated curve-fitting problems.
// All buffers are caller-owned or local to the call. No BLAS, Python or
// OpenCV symbols are needed in the shared library.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

namespace {
struct V {
    double x, y;
    V operator+(V v) const { return {x + v.x, y + v.y}; }
    V operator-(V v) const { return {x - v.x, y - v.y}; }
    V operator*(double s) const { return {x * s, y * s}; }
    double dot(V v) const { return x * v.x + y * v.y; }
    double norm() const { return std::sqrt(dot(*this)); }
    V unit() const {
        double h = std::max(norm(), 1.e-9);
        return {x/h, y/h};
    }
};
static_assert(sizeof(V) == 2*sizeof(double));

struct Handles {
    V a, b;
    V at(double w, double v) const { return a*w + b*v; }
    double largest() const { return std::max(a.norm(), b.norm()); }
};

// Only 2-4 unknowns. Accumulate the upper triangle of A^T A and A^T b
// while computing residuals, without building an n-by-4 matrix.
struct LeastSquares {
    int n;
    double g[4][4]{}, rhs[4]{};

    void add(const double *row, double value) {
        for (int i = 0; i < n; ++i) {
            rhs[i] += row[i]*value;
            for (int j = i; j < n; ++j)
                g[i][j] += row[i]*row[j];
        }
    }

    bool solve(double *delta, bool first) {
        // Symmetric Jacobi rotations preserve small/zero singular directions.
        double basis[4][4]{};
        for (int i = 0; i < n; ++i) {
            basis[i][i] = 1;
            for (int j = i+1; j < n; ++j) g[j][i] = g[i][j];
        }
        for (int sweep = 0; sweep < 12; ++sweep) {
            bool changed = false;
            for (int i = 0; i < n; ++i) {
                for (int j = i+1; j < n; ++j) {
                    double a = g[i][i], b = g[j][j], x = g[i][j];
                    if (std::abs(x) <= (std::abs(a)+std::abs(b))*1.e-16) continue;
                    changed = true;
                    double z = (b-a)/(2*x);
                    double t = std::copysign(1./(std::abs(z)+std::sqrt(1+z*z)), z);
                    double c = 1./std::sqrt(1+t*t), s = t*c;
                    g[i][i] -= t*x;
                    g[j][j] += t*x;
                    g[i][j] = g[j][i] = 0.;
                    for (int k = 0; k < n; ++k) {
                        if (k != i && k != j) {
                            double u = g[k][i], v = g[k][j];
                            g[k][i] = g[i][k] = c*u - s*v;
                            g[k][j] = g[j][k] = s*u + c*v;
                        }
                        double u = basis[k][i], v = basis[k][j];
                        basis[k][i] = c*u - s*v;
                        basis[k][j] = s*u + c*v;
                    }
                }
            }
            if (!changed) break;
        }
        double largest = 0.;
        for (int j = 0; j < n; ++j) largest = std::max(largest, g[j][j]);
        for (int j = 0; j < n; ++j) {
            // The initial solve uses NumPy's default rcond. Return to that
            // solver for ill-conditioned input. Later rcond=1e-4 applies
            // to singular values, hence the squared cutoff on eigenvalues.
            double d = g[j][j];
            if (first && d <= largest*1.e-10) return false;
            if (!first && d <= largest*1.e-8) continue;
            double proj = 0;
            for (int i = 0; i < n; ++i) proj += basis[i][j]*rhs[i];
            for (int i = 0; i < n; ++i) delta[i] += basis[i][j]*(proj/d);
        }
        return true;
    }
};

struct Sample {
    double length, t, w, v, speed, next, error;
    V residual, tangent;
};
}  // namespace

// Return the best iteration, 0 when no bounded fit exists or -1 to retry
// in NumPy. The second pass probes whether the iteration amplifies roundoff.
static int iterate(const V *p, int n, double tol, const V *left, const V *right,
                   V *controls, double *errors, bool probe) {
    Handles basis[4]{};
    int m = 0;
    if (left) basis[m++].a = left->unit();
    else { basis[m++].a.x = 1.; basis[m++].a.y = 1.; }
    if (right) basis[m++].b = right->unit();
    else { basis[m++].b.x = 1.; basis[m++].b.y = 1.; }

    std::vector<Sample> rows(n);
    for (int i = 1; i < n; ++i)
        rows[i].length = rows[i-1].length + (p[i]-p[i-1]).norm();
    double length = rows.back().length;
    for (auto &r : rows) r.t = r.length / std::max(length, 1.e-9);
    V a = p[0], b = p[n-1];
    Handles h{a, b};
    double best = std::numeric_limits<double>::infinity();
    int selected = 0;
    for (int step = 0; step < 14; ++step) {
        LeastSquares ls{m};
        double cost = 0., worst = 0.;
        V last_curve{}, last_derivative{};
        bool bounded = true;
        for (int i = 0; i < n; ++i) {
            auto &r = rows[i];
            double t = r.t, u = 1-t;
            r.w = 3*u*u*t;
            r.v = 3*t*t*u;
            r.residual = p[i] - (a*(u*u*u) + b*(t*t*t) + h.at(r.w, r.v));
            double x[4], y[4];
            if (!step) {
                for (int j = 0; j < m; ++j) {
                    V v = basis[j].at(r.w, r.v);
                    x[j] = v.x;
                    y[j] = v.y;
                }
                ls.add(x, r.residual.x);
                ls.add(y, r.residual.y);
                continue;
            }
            V d = ((h.a-a)*(u*u) + (h.b-h.a)*(2*t*u) + (b-h.b)*(t*t))*3;
            r.speed = d.norm();
            r.tangent = d.unit();
            V normal{-r.tangent.y, r.tangent.x};
            for (int j = 0; j < m; ++j) x[j] = normal.dot(basis[j].at(r.w, r.v));
            ls.add(x, normal.dot(r.residual));
            r.error = r.residual.norm();
            cost += r.error*r.error;
            worst = std::max(worst, r.error);

            // Same subdivision control-polygon bound as planar_fit._bezier.
            V curve = p[i]-r.residual;
            if (bounded && i > 0) {
                double dt = (t-rows[i-1].t)/3;
                V d1 = last_derivative*dt, d2 = d*dt;
                double bound = d1.norm()+(curve-last_curve-d1-d2).norm()+d2.norm();
                bounded = bound <= r.length-rows[i-1].length+2*tol;
            }
            last_curve = curve;
            last_derivative = d;
        }
        if (step && bounded && cost < best) {
            best = cost;
            selected = step;
            controls[0] = h.a;
            controls[1] = h.b;
            for (int i = 0; i < n; ++i) errors[i] = rows[i].error;
        }
        if ((std::isfinite(best) && worst < tol*.28) || step == 13) break;
        double delta[4]{};
        if (!ls.solve(delta, !step)) return -1;
        if (probe && !step) {
            const double eps = 1.e-13*std::max({1., a.norm(), b.norm()});
            for (int j = 0; j < m; ++j) delta[j] += (j+1)*eps;
        }
        Handles change{};
        double size = 0.;
        for (int j = 0; j < m; ++j) {
            change.a = change.a + basis[j].a*delta[j];
            change.b = change.b + basis[j].b*delta[j];
            size += delta[j]*delta[j];
        }
        if (step) {
            if (change.largest() > length*.32) {
                double scale = length*.32/std::sqrt(size);
                change = {change.a*scale, change.b*scale};
            }
            for (auto &r : rows) {
                V drift = r.residual - change.at(r.w, r.v);
                double dt = drift.dot(r.tangent)/std::max(r.speed, 1.e-5);
                r.next = r.t + std::clamp(dt, -.12, .12);
            }
            // Clamp only inverted neighbours to the old midpoints, then
            // enforce a nondecreasing sequence. Keep both input arrays intact.
            double prev = 0.;
            for (int i = 1; i < n-1; ++i) {
                auto &r = rows[i];
                double t = r.next;
                if (t < rows[i-1].next || t > rows[i+1].next)
                    t = std::clamp(t, (rows[i-1].t+r.t)*.5, (r.t+rows[i+1].t)*.5);
                r.error = prev = std::clamp(t, prev, 1.);
            }
            for (int i = 1; i < n-1; ++i) rows[i].t = rows[i].error;
            rows.back().t = 1.;
        }
        h = {h.a+change.a, h.b+change.b};
        if (Handles{h.a-a, h.b-b}.largest() > length*1.6) break;
    }
    return selected;
}

API int fit_cubic(const V *p, int n, double tol, const V *left, const V *right,
                  V *controls, double *errors) noexcept try {
    int step = iterate(p, n, tol, left, right, controls, errors, false);
    if (step <= 0) return step;
    if (*std::max_element(errors, errors+n) > tol) {
        // A tie at the split point can change both child curves. Defer
        // to the reference SVD for the exact np.argmax ordering.
        int margin = std::max(2, n/5);
        double high = -1., second = -1.;
        for (int i = margin; i < n-margin; ++i) {
            if (errors[i] > high) { second = high; high = errors[i]; }
            else second = std::max(second, errors[i]);
        }
        if (high >= 0 && high-second < 1.e-7) return -1;
    } else if (step >= 4) {
        // A late Gauss-Newton solution may be highly sensitive despite
        // small residuals. Probe at the scale of input roundoff and
        // retry with the original SVD if the SVG precision is at risk.
        V trial[2];
        std::vector<double> check(n);
        int other = iterate(p, n, tol, left, right, trial, check.data(), true);
        if (other <= 0 || *std::max_element(check.begin(), check.end()) > tol) return -1;
        for (int i = 0; i < 2; ++i) {
            if ((controls[i]-trial[i]).norm() > 1.e-6
                || std::round(1000*controls[i].x) != std::round(1000*trial[i].x)
                || std::round(1000*controls[i].y) != std::round(1000*trial[i].y))
                return -1;
            // A G1 join can also inherit error from the other half's
            // tangent. Leave a 1% guard band at SVG half-millipixel ties.
            if (bool(left) != bool(right)) {
                for (double value : {controls[i].x, controls[i].y}) {
                    if (std::abs(std::remainder(1000*value, 1.)) > .49) return -1;
                }
            }
        }
    }
    return 1;
} catch (...) {
    return -1;
}

API int is_straight(const V *p, int n, double straight) {
    V d = p[n-1]-p[0], u = d.unit(), v{-u.y, u.x};
    double length = d.norm();
    if (length == 0) return 0;
    for (int i = 0; i < n; ++i) {
        V q = p[i]-p[0];
        double along = q.dot(u);
        if (std::abs(q.dot(v)) > straight || along <= -straight || along >= length+straight)
            return 0;
    }
    return 1;
}

API int corner_peaks(const V *p, int n, int k, int closed, double threshold,
                     int *out) noexcept try {
    auto turn = [&](int i, int w) {
        V a = (p[i]-p[(i+n-w)%n]).unit(), b = (p[(i+w)%n]-p[i]).unit();
        return std::acos(std::clamp(a.dot(b), -1., 1.))*57.29577951308232;
    };
    std::vector<std::pair<double, int>> candidates;
    for (int i = 0; i < n; ++i) {
        if (!closed && (i < k || i >= n-k)) continue;
        double score = turn(i, k);
        if (closed || (i >= 2*k && i < n-2*k))
            score -= .4*std::max(0., turn(i, std::min(2*k, (n-1)/2))-score);
        if (score > threshold) candidates.emplace_back(-score, i);
    }
    std::sort(candidates.begin(), candidates.end());
    int count = 0;
    double previous = -1.e9;
    for (auto [score, i] : candidates) {
        // Resolve numerical ties in NumPy's original sorting order.
        if (score-previous < 1.e-9) return -1;
        previous = score;
        bool peak = true;
        for (int j = 0; j < count; ++j) {
            int d = std::abs(i-out[j]);
            if (std::min(d, n-d) < 1.5*k) { peak = false; break; }
        }
        if (peak) out[count++] = i;
    }
    std::sort(out, out+count);
    return count;
} catch (...) {
    return -1;
}
