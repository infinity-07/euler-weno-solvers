// Step 2 demo: 1D Burgers equation  u_t + (u^2/2)_x = 0
// Scheme: WENO5-JS + Lax-Friedrichs flux splitting + RK3-SSP
//
// LF flux split:
//   alpha = max_i |u_i|  (global)
//   f+(u) = ( u^2/2 + alpha*u ) / 2
//   f-(u) = ( u^2/2 - alpha*u ) / 2
//
// Numerical flux at i+1/2:
//   F_hat_{i+1/2} = WENO5_left(f+_{i-2..i+2}) + WENO5_right(f-_{i-1..i+3})
//
// Tests:
//   (1) Smooth convergence -- u0 = sin(pi*x) on [0,2], T=0.1 (pre-shock)
//   (2) Riemann / shock    -- u0 = 1(x<0.5) | 0(x>=0.5) on [0,1], T=0.4

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <vector>

static constexpr double PI = 3.14159265358979323846;

// -- WENO5-JS left-biased reconstruction at x_{i+1/2} ------------------------
// Stencil: v0=u[i-2], v1=u[i-1], v2=u[i], v3=u[i+1], v4=u[i+2]
// Returns  q_hat+_{i+1/2}  (upwind for positive-definite flux f+)
static double weno5_left(double v0, double v1, double v2, double v3, double v4)
{
    const double h0 =  v0/3.0 - 7.0*v1/6.0 + 11.0*v2/6.0;
    const double h1 = -v1/6.0 + 5.0*v2/6.0 +      v3/3.0;
    const double h2 =  v2/3.0 + 5.0*v3/6.0 -      v4/6.0;

    const double b0 = (13.0/12.0)*(v0-2*v1+v2)*(v0-2*v1+v2) + 0.25*(v0-4*v1+3*v2)*(v0-4*v1+3*v2);
    const double b1 = (13.0/12.0)*(v1-2*v2+v3)*(v1-2*v2+v3) + 0.25*(v1-v3)*(v1-v3);
    const double b2 = (13.0/12.0)*(v2-2*v3+v4)*(v2-2*v3+v4) + 0.25*(3*v2-4*v3+v4)*(3*v2-4*v3+v4);

    constexpr double eps = 1e-6;
    double w0 = 0.1 / ((eps+b0)*(eps+b0));
    double w1 = 0.6 / ((eps+b1)*(eps+b1));
    double w2 = 0.3 / ((eps+b2)*(eps+b2));
    const double ws = w0 + w1 + w2;
    return (w0*h0 + w1*h1 + w2*h2) / ws;
}

// -- WENO5-JS right-biased reconstruction at x_{i+1/2} -----------------------
// Stencil: v0=u[i-1], v1=u[i], v2=u[i+1], v3=u[i+2], v4=u[i+3]
// Returns  q_hat-_{i+1/2}  (upwind for negative-definite flux f-)
//
// Mirror symmetry of WENO stencils:
//   weno5_right(v0,v1,v2,v3,v4) == weno5_left(v4,v3,v2,v1,v0)
static double weno5_right(double v0, double v1, double v2, double v3, double v4)
{
    return weno5_left(v4, v3, v2, v1, v0);
}

// -- Boundary conditions ------------------------------------------------------
static void fill_ghost_periodic(std::vector<double>& u, int N, int ng)
{
    for (int g = 0; g < ng; g++) {
        u[ng-1-g] = u[ng+N-1-g];
        u[ng+N+g] = u[ng+g];
    }
}

// Zero-order extrapolation (outflow / transmissive)
static void fill_ghost_outflow(std::vector<double>& u, int N, int ng)
{
    for (int g = 0; g < ng; g++) {
        u[ng-1-g] = u[ng];
        u[ng+N+g] = u[ng+N-1];
    }
}

// -- Spatial RHS with LF flux splitting ---------------------------------------
// Requires ghost cells to already be filled before calling.
static void compute_rhs(const std::vector<double>& u,
                        std::vector<double>& rhs,
                        int N, int ng, double dx)
{
    const int M = N + 2*ng;

    // Global spectral radius: alpha = max|u| over all points (incl. ghosts)
    double alpha = 0.0;
    for (int i = 0; i < M; i++) alpha = std::max(alpha, std::abs(u[i]));

    // LF flux splitting at every point (ghosts included for WENO stencils)
    std::vector<double> fp(M), fm(M);
    for (int i = 0; i < M; i++) {
        const double f = 0.5 * u[i] * u[i];    // physical flux f(u) = u^2/2
        fp[i] = 0.5 * (f + alpha * u[i]);       // f+ : associated eigenvalue >= 0
        fm[i] = 0.5 * (f - alpha * u[i]);       // f- : associated eigenvalue <= 0
    }

    // Assemble RHS from interface fluxes
    for (int i = 0; i < N; i++) {
        const int ii = i + ng;

        // F_hat_{i+1/2}
        //   f+ stencil: ii-2 .. ii+2   (left-biased WENO5)
        //   f- stencil: ii-1 .. ii+3   (right-biased WENO5)
        const double fR = weno5_left (fp[ii-2], fp[ii-1], fp[ii],   fp[ii+1], fp[ii+2])
                        + weno5_right(fm[ii-1], fm[ii],   fm[ii+1], fm[ii+2], fm[ii+3]);

        // F_hat_{i-1/2}  (shift stencil indices left by 1)
        const double fL = weno5_left (fp[ii-3], fp[ii-2], fp[ii-1], fp[ii],   fp[ii+1])
                        + weno5_right(fm[ii-2], fm[ii-1], fm[ii],   fm[ii+1], fm[ii+2]);

        rhs[i] = -(fR - fL) / dx;
    }
}

// -- RK3-SSP (Shu & Osher 1988) -----------------------------------------------
static void rk3_step(std::vector<double>& u, int N, int ng, double dx, double dt,
                     void (*fill_ghost)(std::vector<double>&, int, int))
{
    const int M = N + 2*ng;
    std::vector<double> u0(u), u1(M), u2(M);
    std::vector<double> rhs(N);

    fill_ghost(u, N, ng);
    compute_rhs(u, rhs, N, ng, dx);
    for (int i = 0; i < N; i++) u1[i+ng] = u0[i+ng] + dt*rhs[i];

    fill_ghost(u1, N, ng);
    compute_rhs(u1, rhs, N, ng, dx);
    for (int i = 0; i < N; i++)
        u2[i+ng] = 0.75*u0[i+ng] + 0.25*(u1[i+ng] + dt*rhs[i]);

    fill_ghost(u2, N, ng);
    compute_rhs(u2, rhs, N, ng, dx);
    for (int i = 0; i < N; i++)
        u[i+ng] = (1.0/3.0)*u0[i+ng] + (2.0/3.0)*(u2[i+ng] + dt*rhs[i]);
}

// -- Exact solution for smooth test: u0=sin(pi*x) on [0,2] periodic ----------
// Characteristics: u(x,t) = sin(pi*xi),  x = xi + t*sin(pi*xi).
// Shock forms at t_s = 1/pi ~ 0.318.  Newton iteration solves for xi.
static double burgers_exact(double x, double t)
{
    if (t < 1e-14) return std::sin(PI * x);
    double xi = x;
    for (int k = 0; k < 100; k++) {
        const double res  = xi + t * std::sin(PI * xi) - x;
        const double dres = 1.0 + t * PI * std::cos(PI * xi);
        const double step = res / dres;
        xi -= step;
        if (std::abs(step) < 1e-13) break;
    }
    return std::sin(PI * xi);
}

// -- Error norms (smooth test) ------------------------------------------------
static void compute_errors(const std::vector<double>& u, int N, int ng,
                           double dx, double t,
                           double& e1, double& e2, double& einf)
{
    e1 = e2 = einf = 0.0;
    for (int i = 0; i < N; i++) {
        const double x   = (i + 0.5) * dx;
        const double err = std::abs(u[i+ng] - burgers_exact(x, t));
        e1   += err;
        e2   += err * err;
        einf  = std::max(einf, err);
    }
    e1 *= dx;
    e2  = std::sqrt(e2 * dx);
}

// -- Run: smooth convergence study --------------------------------------------
static void run_smooth(int N, double T, double CFL,
                       double& e1, double& e2, double& einf,
                       std::vector<double>* out_u = nullptr)
{
    constexpr int ng = 3;
    const double  dx = 2.0 / N;    // domain [0, 2]

    std::vector<double> u(N + 2*ng, 0.0);
    for (int i = 0; i < N; i++)
        u[i+ng] = std::sin(PI * (i + 0.5) * dx);

    double t = 0.0;
    while (t < T - 1e-14) {
        double umax = 1e-14;
        for (int i = ng; i < ng+N; i++) umax = std::max(umax, std::abs(u[i]));
        double dt = CFL * dx / umax;
        if (t + dt > T) dt = T - t;
        rk3_step(u, N, ng, dx, dt, fill_ghost_periodic);
        t += dt;
    }

    compute_errors(u, N, ng, dx, T, e1, e2, einf);
    if (out_u) *out_u = u;
}

// -- Run: Riemann / shock problem ---------------------------------------------
// u0 = uL (x < x0),  uR (x >= x0)  on [xL, xR]
// For uL > uR: shock at x_s(t) = x0 + s*t,  s = (uL + uR) / 2
static void run_riemann(int N, double xL, double xR, double x0,
                        double uL, double uR, double T, double CFL,
                        std::vector<double>& out_u)
{
    constexpr int ng = 3;
    const double  dx = (xR - xL) / N;

    std::vector<double> u(N + 2*ng, 0.0);
    for (int i = 0; i < N; i++) {
        const double x = xL + (i + 0.5) * dx;
        u[i+ng] = (x < x0) ? uL : uR;
    }

    double t = 0.0;
    while (t < T - 1e-14) {
        double umax = 1e-14;
        for (int i = ng; i < ng+N; i++) umax = std::max(umax, std::abs(u[i]));
        double dt = CFL * dx / umax;
        if (t + dt > T) dt = T - t;
        rk3_step(u, N, ng, dx, dt, fill_ghost_outflow);
        t += dt;
    }
    out_u = u;
}

// -- Tecplot ASCII output -----------------------------------------------------
static void write_plt(const std::vector<double>& u, int N, int ng,
                      double xL, double dx, double t,
                      const std::string& title,
                      std::function<double(double)> exact_fn,
                      const std::string& path)
{
    std::ofstream f(path);
    f << "TITLE = \"" << title << "\"\n";
    f << "VARIABLES = \"x\" \"u_num\" \"u_exact\"\n";
    f << "ZONE T=\"t=" << std::fixed << std::setprecision(4) << t
      << "\" I=" << N << " F=POINT\n";
    f << std::setprecision(12);
    for (int i = 0; i < N; i++) {
        const double x = xL + (i + 0.5) * dx;
        f << x << " " << u[i+ng] << " " << exact_fn(x) << "\n";
    }
}

// -- Main ---------------------------------------------------------------------
int main()
{
    constexpr double CFL = 0.4;
    std::filesystem::create_directories("output");

    // (1) Smooth convergence study
    const double T_smooth = 0.1;   // shock forms at t = 1/pi ~ 0.318

    std::printf("WENO5-JS (LF split) + RK3-SSP  |  u_t + (u^2/2)_x = 0,  u0=sin(pi*x),  T=%.2f\n", T_smooth);
    std::printf("%.79s\n", "-------------------------------------------------------------------------------");
    std::printf("   N      L1 error   L1 rate     L2 error   L2 rate     Linf error  Linf rate\n");
    std::printf("%.79s\n", "-------------------------------------------------------------------------------");

    const int Ns[] = {20, 40, 80, 160, 320};
    double pe1=0, pe2=0, peinf=0;
    for (int k = 0; k < 5; k++) {
        double e1, e2, einf;
        run_smooth(Ns[k], T_smooth, CFL, e1, e2, einf);
        if (k == 0)
            std::printf("%5d   %10.3e    --      %10.3e    --      %10.3e    --\n",
                        Ns[k], e1, e2, einf);
        else
            std::printf("%5d   %10.3e  %5.2f    %10.3e  %5.2f    %10.3e  %5.2f\n",
                        Ns[k], e1, std::log2(pe1/e1),
                               e2, std::log2(pe2/e2),
                             einf, std::log2(peinf/einf));
        pe1=e1; pe2=e2; peinf=einf;
    }
    std::printf("%.79s\n", "-------------------------------------------------------------------------------");

    // Save smooth solution (N=160)
    {
        double e1, e2, einf;
        std::vector<double> u;
        run_smooth(160, T_smooth, CFL, e1, e2, einf, &u);
        write_plt(u, 160, 3, 0.0, 2.0/160, T_smooth,
                  "WENO5-JS Burgers smooth",
                  [=](double x){ return burgers_exact(x, T_smooth); },
                  "output/burgers_smooth_N160.plt");
        std::printf("\nSmooth solution  -> output/burgers_smooth_N160.plt\n");
    }

    // (2) Riemann / shock problem
    // u0 = 1.0 (x < 0.5),  0.0 (x >= 0.5)  on [0,1]
    // Shock speed s = (1+0)/2 = 0.5,  shock position at T: x_s = 0.5 + 0.5*T
    const double T_riemann   = 0.4;
    const double uL = 1.0, uR = 0.0, x0 = 0.5;
    const double shock_speed = 0.5 * (uL + uR);

    std::printf("\nRiemann shock  |  uL=%.1f, uR=%.1f, T=%.2f,  shock at x=%.3f\n",
                uL, uR, T_riemann, x0 + shock_speed * T_riemann);

    {
        std::vector<double> u;
        run_riemann(200, 0.0, 1.0, x0, uL, uR, T_riemann, CFL, u);
        const double dx = 1.0 / 200;
        write_plt(u, 200, 3, 0.0, dx, T_riemann,
                  "WENO5-JS Burgers Riemann",
                  [=](double x){ return (x < x0 + shock_speed * T_riemann) ? uL : uR; },
                  "output/burgers_riemann_N200.plt");
        std::printf("Riemann solution -> output/burgers_riemann_N200.plt\n");
    }

    return 0;
}
