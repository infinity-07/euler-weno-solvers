// Step 1 demo: 1D linear advection  u_t + u_x = 0
// Scheme: WENO5-JS flux reconstruction + RK3-SSP
// Grid:   N uniform cell-centered points on [0,1], periodic BC
// Test:   u0 = sin(2*pi*x),  exact = sin(2*pi*(x-t)),  convergence study

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <vector>

static constexpr double PI = 3.14159265358979323846;

// ── WENO5-JS: left-biased reconstruction at x_{i+1/2} ────────────────────────
// Stencil: v0=q[i-2], v1=q[i-1], v2=q[i], v3=q[i+1], v4=q[i+2]
// Returns  q̂^+_{i+1/2}  (upwind for a > 0)
static double weno5_left(double v0, double v1, double v2, double v3, double v4)
{
    // Sub-stencil 3rd-order reconstructions
    const double h0 =  v0/3.0 - 7.0*v1/6.0 + 11.0*v2/6.0;
    const double h1 = -v1/6.0 + 5.0*v2/6.0 +      v3/3.0;
    const double h2 =  v2/3.0 + 5.0*v3/6.0 -      v4/6.0;

    // Smoothness indicators (Jiang & Shu 1996)
    const double b0 = (13.0/12.0)*std::pow(v0 - 2*v1 + v2, 2) + 0.25*std::pow(v0 - 4*v1 + 3*v2, 2);
    const double b1 = (13.0/12.0)*std::pow(v1 - 2*v2 + v3, 2) + 0.25*std::pow(v1 - v3, 2);
    const double b2 = (13.0/12.0)*std::pow(v2 - 2*v3 + v4, 2) + 0.25*std::pow(3*v2 - 4*v3 + v4, 2);

    // Nonlinear weights  (ideal: d0=0.1, d1=0.6, d2=0.3)
    constexpr double eps = 1e-6;
    double w0 = 0.1 / std::pow(eps + b0, 2);
    double w1 = 0.6 / std::pow(eps + b1, 2);
    double w2 = 0.3 / std::pow(eps + b2, 2);
    const double ws = w0 + w1 + w2;
    return (w0*h0 + w1*h1 + w2*h2) / ws;
}

// ── Periodic ghost-cell fill ──────────────────────────────────────────────────
// Layout: | ghost(ng) | interior(N) | ghost(ng) |
//         0           ng            ng+N         ng+N+ng
static void fill_ghost(std::vector<double>& u, int N, int ng)
{
    for (int g = 0; g < ng; g++) {
        u[ng - 1 - g] = u[ng + N - 1 - g];   // left ghosts  <- mirror from right interior
        u[ng + N + g] = u[ng + g];             // right ghosts <- mirror from left interior
    }
}

// ── Spatial RHS:  L(u) = -dx_f,  f = u  (advection speed a = 1) ──────────────
// Since a > 0, global Lax-Friedrichs splitting gives f^+ = u, f^- = 0,
// so the numerical flux at i+1/2 is simply the left-biased WENO5 reconstruction.
static void compute_rhs(const std::vector<double>& u,
                        std::vector<double>& rhs,
                        int N, int ng, double dx)
{
    for (int i = 0; i < N; i++) {
        const int ii = i + ng;
        // f_hat_{i+1/2}: stencil centered at i
        const double fR = weno5_left(u[ii-2], u[ii-1], u[ii],   u[ii+1], u[ii+2]);
        // f_hat_{i-1/2}: stencil centered at i-1
        const double fL = weno5_left(u[ii-3], u[ii-2], u[ii-1], u[ii],   u[ii+1]);
        rhs[i] = -(fR - fL) / dx;
    }
}

// ── RK3-SSP (Shu & Osher 1988) ───────────────────────────────────────────────
static void rk3_step(std::vector<double>& u, int N, int ng, double dx, double dt)
{
    const int M = N + 2*ng;
    std::vector<double> u0(u), u1(M), u2(M);
    std::vector<double> rhs(N);

    // Stage 1:  u^(1) = u^n + dt * L(u^n)
    fill_ghost(u, N, ng);
    compute_rhs(u, rhs, N, ng, dx);
    for (int i = 0; i < N; i++) u1[i+ng] = u0[i+ng] + dt*rhs[i];

    // Stage 2:  u^(2) = 3/4 u^n + 1/4 ( u^(1) + dt * L(u^(1)) )
    fill_ghost(u1, N, ng);
    compute_rhs(u1, rhs, N, ng, dx);
    for (int i = 0; i < N; i++)
        u2[i+ng] = 0.75*u0[i+ng] + 0.25*(u1[i+ng] + dt*rhs[i]);

    // Stage 3:  u^(n+1) = 1/3 u^n + 2/3 ( u^(2) + dt * L(u^(2)) )
    fill_ghost(u2, N, ng);
    compute_rhs(u2, rhs, N, ng, dx);
    for (int i = 0; i < N; i++)
        u[i+ng] = (1.0/3.0)*u0[i+ng] + (2.0/3.0)*(u2[i+ng] + dt*rhs[i]);
}

// ── Error norms  (exact = sin(2*pi*(x-t))) ───────────────────────────────────
static void compute_errors(const std::vector<double>& u, int N, int ng,
                            double dx, double t,
                            double& e1, double& e2, double& einf)
{
    e1 = e2 = einf = 0.0;
    for (int i = 0; i < N; i++) {
        const double x   = (i + 0.5) * dx;
        const double err = std::abs(u[i+ng] - std::sin(2*PI*(x - t)));
        e1   += err;
        e2   += err * err;
        einf  = std::max(einf, err);
    }
    e1 *= dx;
    e2  = std::sqrt(e2 * dx);
}

// ── Single run: initialize -> advance to T -> return errors (and optionally u)
static void run(int N, double T, double CFL,
                double& e1, double& e2, double& einf,
                std::vector<double>* out_u = nullptr)
{
    constexpr int ng = 3;
    const double  dx = 1.0 / N;

    std::vector<double> u(N + 2*ng, 0.0);
    for (int i = 0; i < N; i++)
        u[i+ng] = std::sin(2*PI*(i + 0.5)*dx);

    double t = 0.0;
    while (t < T - 1e-14) {
        double dt = CFL * dx;          // a = 1, so dt = CFL * dx / |a|
        if (t + dt > T) dt = T - t;
        rk3_step(u, N, ng, dx, dt);
        t += dt;
    }

    compute_errors(u, N, ng, dx, T, e1, e2, einf);
    if (out_u) *out_u = u;
}

// ── Tecplot ASCII output ──────────────────────────────────────────────────────
static void write_plt(const std::vector<double>& u, int N, int ng,
                      double dx, double t, const std::string& path)
{
    std::ofstream f(path);
    f << "TITLE = \"WENO5-JS advection\"\n";
    f << "VARIABLES = \"x\" \"u_num\" \"u_exact\"\n";
    f << "ZONE T=\"t=" << std::fixed << std::setprecision(4) << t
      << "\" I=" << N << " F=POINT\n";
    f << std::setprecision(12);
    for (int i = 0; i < N; i++) {
        const double x = (i + 0.5) * dx;
        f << x << " " << u[i+ng] << " " << std::sin(2*PI*(x-t)) << "\n";
    }
}

// ── Main ──────────────────────────────────────────────────────────────────────
int main()
{
    constexpr double T   = 2.0;   // advect two full periods
    constexpr double CFL = 0.05;

    // ── Convergence table ─────────────────────────────────────────────────────
    std::printf("WENO5-JS + RK3-SSP  |  u_t + u_x = 0,  u0 = sin(2*pi*x),  T = %.1f\n", T);
    std::printf("%.79s\n", "-------------------------------------------------------------------------------");
    std::printf("   N      L1 error   L1 rate     L2 error   L2 rate     Linf error  Linf rate\n");
    std::printf("%.79s\n", "-------------------------------------------------------------------------------");

    const int Ns[] = {20, 40, 80, 160, 320};
    double pe1 = 0, pe2 = 0, peinf = 0;

    for (int k = 0; k < 5; k++) {
        const int N = Ns[k];
        double e1, e2, einf;
        run(N, T, CFL, e1, e2, einf);

        if (k == 0) {
            std::printf("%5d   %10.3e    --      %10.3e    --      %10.3e    --\n",
                        N, e1, e2, einf);
        } else {
            std::printf("%5d   %10.3e  %5.2f    %10.3e  %5.2f    %10.3e  %5.2f\n",
                        N, e1, std::log2(pe1/e1),
                           e2, std::log2(pe2/e2),
                         einf, std::log2(peinf/einf));
        }
        pe1 = e1; pe2 = e2; peinf = einf;
    }
    std::printf("%.79s\n", "-------------------------------------------------------------------------------");

    // ── Save solution (N=160) ─────────────────────────────────────────────────
    {
        constexpr int N = 160;
        double e1, e2, einf;
        std::vector<double> u;
        run(N, T, CFL, e1, e2, einf, &u);
        std::filesystem::create_directories("output");
        write_plt(u, N, 3, 1.0/N, T, "output/advection_N160.plt");
        std::printf("\nSolution  -> output/advection_N160.plt\n");
    }

    return 0;
}
