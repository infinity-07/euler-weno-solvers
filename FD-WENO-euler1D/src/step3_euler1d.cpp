// Step 3: 1D Euler equations  U_t + F(U)_x = 0
//
//   U = { rho, rho*u, E }^T
//   F = { rho*u,  rho*u^2+p,  u*(E+p) }
//   p = (gamma-1)*(E - 0.5*rho*u^2),   c = sqrt(gamma*p/rho)
//
// Scheme: WENO5-JS + characteristic-wise LF flux splitting + RK3-SSP
//   alpha      = max_i(|u_i|+c_i)
//   F+/-(U)    = (F(U) +/- alpha*U) / 2
//   At i+1/2:  avg state -> L, R eigenvector matrices
//              project F+/F- to char space, WENO5 reconstruct, project back
//
// Test cases (matching FV-eulerEquation-1D):
//   (1) SMOOTH      -- rho=1+0.2*sin(2*pi*(x-t)), u=1, p=1, [0,1] periodic, T=2
//   (2) Lax         -- Riemann,  [0,1], T=0.14,  outflow BC
//   (3) Sod         -- Riemann,  [0,1], T=0.2,   outflow BC
//   (4) Shu-Osher   -- shock+entropy wave, [-5,5], T=1.8, outflow BC
//   (5) Blast wave  -- two strong shocks,  [0,1],  T=0.038, reflective BC

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <string>
#include <vector>

static constexpr double GAMMA = 1.4;
static constexpr int    NVAR  = 3;
static constexpr double PI    = 3.14159265358979323846;

using State = std::array<double, NVAR>;   // { rho, rho*u, E }

// -- Euler utilities ----------------------------------------------------------

static double pressure(const State& U)
{
    return (GAMMA - 1.0) * (U[2] - 0.5 * U[1] * U[1] / U[0]);
}

static double spectral_radius(const State& U)
{
    const double p = pressure(U);
    const double u = U[1] / U[0];
    return std::abs(u) + std::sqrt(GAMMA * p / U[0]);
}

static State phys_flux(const State& U)
{
    const double rho  = U[0];
    const double rhou = U[1];
    const double E    = U[2];
    const double u    = rhou / rho;
    const double p    = (GAMMA - 1.0) * (E - 0.5 * rhou * u);
    return { rhou, rhou*u + p, u*(E + p) };
}

static State prim_to_cons(double rho, double u, double p)
{
    return { rho, rho*u, p/(GAMMA-1.0) + 0.5*rho*u*u };
}

// -- WENO5-JS reconstructions -------------------------------------------------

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

static double weno5_right(double v0, double v1, double v2, double v3, double v4)
{
    return weno5_left(v4, v3, v2, v1, v0);
}

// -- Boundary conditions ------------------------------------------------------

static void fill_ghost_periodic(std::vector<State>& U, int N, int ng)
{
    for (int g = 0; g < ng; g++) {
        U[ng-1-g] = U[ng+N-1-g];
        U[ng+N+g] = U[ng+g];
    }
}

// Zero-order extrapolation (Neumann / outflow)
static void fill_ghost_outflow(std::vector<State>& U, int N, int ng)
{
    for (int g = 0; g < ng; g++) {
        U[ng-1-g] = U[ng];
        U[ng+N+g] = U[ng+N-1];
    }
}

// Solid-wall reflective: rho and E mirror, rho*u flips sign
static void fill_ghost_reflective(std::vector<State>& U, int N, int ng)
{
    for (int g = 0; g < ng; g++) {
        State lft = U[ng + g];       lft[1] = -lft[1];
        State rgt = U[ng + N-1-g];   rgt[1] = -rgt[1];
        U[ng-1-g]   = lft;
        U[ng+N+g]   = rgt;
    }
}

// -- 1D Euler eigenvector matrices at state U ---------------------------------
//
// Eigenvalues: lambda = { u-c, u, u+c }
//
// Right eigenvector matrix R  (columns are right eigenvectors):
//   R = | 1      1      1    |
//       | u-c    u      u+c  |
//       | H-uc   u^2/2  H+uc |
//
// Left eigenvector matrix L = R^{-1}  (rows are left eigenvectors):
//   B1 = (gamma-1)/c^2,   B2 = B1*u^2/2
//   L = | (B2+u/c)/2    -(B1*u+1/c)/2    B1/2 |
//       | 1-B2           B1*u            -B1   |
//       | (B2-u/c)/2    -(B1*u-1/c)/2    B1/2 |

static void eigenvectors(const State& U,
                         double L[NVAR][NVAR],
                         double R[NVAR][NVAR])
{
    const double rho = U[0];
    const double u   = U[1] / rho;
    const double p   = pressure(U);
    const double c   = std::sqrt(GAMMA * p / rho);
    const double H   = (U[2] + p) / rho;
    const double B1  = (GAMMA - 1.0) / (c * c);
    const double B2  = 0.5 * B1 * u * u;

    R[0][0] = 1.0;    R[0][1] = 1.0;          R[0][2] = 1.0;
    R[1][0] = u - c;  R[1][1] = u;             R[1][2] = u + c;
    R[2][0] = H-u*c;  R[2][1] = 0.5*u*u;      R[2][2] = H+u*c;

    L[0][0] =  0.5*(B2 + u/c);   L[0][1] = -0.5*(B1*u + 1.0/c);  L[0][2] =  0.5*B1;
    L[1][0] =  1.0 - B2;         L[1][1] =  B1*u;                 L[1][2] = -B1;
    L[2][0] =  0.5*(B2 - u/c);   L[2][1] = -0.5*(B1*u - 1.0/c);  L[2][2] =  0.5*B1;
}

// -- Spatial RHS: characteristic-wise LF splitting + WENO5 -------------------
//
// For each interface `face` (between cells face-1 and face):
//   1. Average state -> eigenvector matrices L, R
//   2. Project split fluxes F+/F- to characteristic space
//   3. WENO5 reconstruct in characteristic space
//   4. Project back with R -> interface flux
//
// F+ stencil (left-biased):  F+[face-3 .. face+1]
// F- stencil (right-biased): F-[face-2 .. face+2]

static void compute_rhs(const std::vector<State>& U,
                        std::vector<State>& rhs,
                        int N, int ng, double dx)
{
    const int M = N + 2*ng;

    // Global spectral radius
    double alpha = 0.0;
    for (int i = 0; i < M; i++) alpha = std::max(alpha, spectral_radius(U[i]));

    // LF flux splitting at all points (ghost cells included for WENO stencils)
    std::vector<State> Fp(M), Fm(M);
    for (int i = 0; i < M; i++) {
        const State F = phys_flux(U[i]);
        for (int k = 0; k < NVAR; k++) {
            Fp[i][k] = 0.5 * (F[k] + alpha * U[i][k]);
            Fm[i][k] = 0.5 * (F[k] - alpha * U[i][k]);
        }
    }

    // Compute interface fluxes: face runs from ng to ng+N (N+1 interfaces)
    std::vector<State> face_flux(M);

    for (int face = ng; face <= ng + N; face++) {

        // Average state at interface (arithmetic mean of conserved variables)
        State Uavg;
        for (int k = 0; k < NVAR; k++)
            Uavg[k] = 0.5 * (U[face-1][k] + U[face][k]);

        // Eigenvector matrices at average state
        double L[NVAR][NVAR], R[NVAR][NVAR];
        eigenvectors(Uavg, L, R);

        // Project F+/F- to characteristic space for the 5-point stencil
        // vp[s+2][k] = L[k,:] . F+[face+s-1],   s = -2..2
        // vm[s+2][k] = L[k,:] . F-[face+s  ],   s = -2..2
        double vp[5][NVAR], vm[5][NVAR];
        for (int s = -2; s <= 2; s++) {
            const State& fp = Fp[face + s - 1];
            const State& fm = Fm[face + s    ];
            for (int k = 0; k < NVAR; k++) {
                vp[s+2][k] = L[k][0]*fp[0] + L[k][1]*fp[1] + L[k][2]*fp[2];
                vm[s+2][k] = L[k][0]*fm[0] + L[k][1]*fm[1] + L[k][2]*fm[2];
            }
        }

        // WENO5 reconstruction in characteristic space
        // v_half[k] = WENO5_left(vp[:,k]) + WENO5_right(vm[:,k])
        double v_half[NVAR];
        for (int k = 0; k < NVAR; k++) {
            v_half[k] = weno5_left (vp[0][k], vp[1][k], vp[2][k], vp[3][k], vp[4][k])
                      + weno5_right(vm[0][k], vm[1][k], vm[2][k], vm[3][k], vm[4][k]);
        }

        // Project back to physical space: flux = R * v_half
        for (int k = 0; k < NVAR; k++)
            face_flux[face][k] = R[k][0]*v_half[0] + R[k][1]*v_half[1] + R[k][2]*v_half[2];
    }

    // Assemble RHS from adjacent interface fluxes
    for (int i = 0; i < N; i++) {
        const int ii = i + ng;
        for (int k = 0; k < NVAR; k++)
            rhs[i][k] = -(face_flux[ii+1][k] - face_flux[ii][k]) / dx;
    }
}

// -- RK3-SSP ------------------------------------------------------------------

static void rk3_step(std::vector<State>& U, int N, int ng, double dx, double dt,
                     void (*fill_ghost)(std::vector<State>&, int, int))
{
    const int M = N + 2*ng;
    std::vector<State> U0(U), U1(M), U2(M);
    std::vector<State> rhs(N);

    fill_ghost(U, N, ng);
    compute_rhs(U, rhs, N, ng, dx);
    for (int i = 0; i < N; i++)
        for (int k = 0; k < NVAR; k++)
            U1[i+ng][k] = U0[i+ng][k] + dt*rhs[i][k];

    fill_ghost(U1, N, ng);
    compute_rhs(U1, rhs, N, ng, dx);
    for (int i = 0; i < N; i++)
        for (int k = 0; k < NVAR; k++)
            U2[i+ng][k] = 0.75*U0[i+ng][k] + 0.25*(U1[i+ng][k] + dt*rhs[i][k]);

    fill_ghost(U2, N, ng);
    compute_rhs(U2, rhs, N, ng, dx);
    for (int i = 0; i < N; i++)
        for (int k = 0; k < NVAR; k++)
            U[i+ng][k] = (1.0/3.0)*U0[i+ng][k] + (2.0/3.0)*(U2[i+ng][k] + dt*rhs[i][k]);
}

// -- Generic runner -----------------------------------------------------------

static void run(int N, double xL, double xR, double T, double CFL,
                std::function<State(double)> init_fn,
                void (*fill_ghost)(std::vector<State>&, int, int),
                std::vector<State>& out_U)
{
    constexpr int ng = 3;
    const double  dx = (xR - xL) / N;

    std::vector<State> U(N + 2*ng);
    for (int i = 0; i < N; i++)
        U[i+ng] = init_fn(xL + (i + 0.5) * dx);

    double t = 0.0;
    while (t < T - 1e-14) {
        double alpha = 0.0;
        for (int i = ng; i < ng+N; i++) alpha = std::max(alpha, spectral_radius(U[i]));
        double dt = CFL * dx / alpha;
        if (t + dt > T) dt = T - t;
        rk3_step(U, N, ng, dx, dt, fill_ghost);
        t += dt;
    }
    out_U = U;
}

// -- Error norms (density) ----------------------------------------------------

static void compute_errors(const std::vector<State>& U, int N, int ng,
                           double xL, double dx, double t,
                           double& e1, double& e2, double& einf)
{
    // Exact: rho = 1 + 0.2*sin(2*pi*(x-t))
    e1 = e2 = einf = 0.0;
    for (int i = 0; i < N; i++) {
        const double x   = xL + (i + 0.5) * dx;
        const double ref = 1.0 + 0.2 * std::sin(2.0 * PI * (x - t));
        const double err = std::abs(U[i+ng][0] - ref);
        e1   += err;
        e2   += err * err;
        einf  = std::max(einf, err);
    }
    e1 *= dx;
    e2  = std::sqrt(e2 * dx);
}

// -- Tecplot output: x, rho, u, p, E ------------------------------------------

static void write_plt(const std::vector<State>& U, int N, int ng,
                      double xL, double dx,
                      const std::string& title, const std::string& path)
{
    std::ofstream f(path);
    f << "TITLE = \"" << title << "\"\n";
    f << "VARIABLES = \"x\" \"rho\" \"u\" \"p\" \"E\"\n";
    f << "ZONE I=" << N << " F=POINT\n";
    f << std::setprecision(12);
    for (int i = 0; i < N; i++) {
        const double x   = xL + (i + 0.5) * dx;
        const double rho = U[i+ng][0];
        const double u   = U[i+ng][1] / rho;
        const double E   = U[i+ng][2];
        const double p   = pressure(U[i+ng]);
        f << x << " " << rho << " " << u << " " << p << " " << E << "\n";
    }
}

// -- Main ---------------------------------------------------------------------

int main()
{
    constexpr double CFL = 0.4;
    constexpr int    ng  = 3;
    std::filesystem::create_directories("output");

    // =========================================================================
    // (1) SMOOTH: rho=1+0.2*sin(2*pi*(x-t)), u=1, p=1, [0,1] periodic, T=2
    // =========================================================================
    {
        const double xL = 0.0, xR = 1.0, T = 2.0;
        auto init = [](double x) {
            return prim_to_cons(1.0 + 0.2*std::sin(2.0*PI*x), 1.0, 1.0);
        };

        std::printf("=== (1) SMOOTH  rho=1+0.2*sin(2*pi*(x-t)), u=1, p=1,  T=%.1f ===\n", T);
        std::printf("%.79s\n", "-------------------------------------------------------------------------------");
        std::printf("   N      L1 error   L1 rate     L2 error   L2 rate     Linf error  Linf rate\n");
        std::printf("%.79s\n", "-------------------------------------------------------------------------------");

        const int Ns[] = {20, 40, 80, 160, 320};
        double pe1=0, pe2=0, peinf=0;
        for (int k = 0; k < 5; k++) {
            std::vector<State> U;
            run(Ns[k], xL, xR, T, CFL, init, fill_ghost_periodic, U);
            double e1, e2, einf;
            compute_errors(U, Ns[k], ng, xL, (xR-xL)/Ns[k], T, e1, e2, einf);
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

        std::vector<State> U;
        run(160, xL, xR, T, CFL, init, fill_ghost_periodic, U);
        write_plt(U, 160, ng, xL, (xR-xL)/160, "Euler Smooth", "output/euler_smooth_N160.plt");
        std::printf("Smooth  -> output/euler_smooth_N160.plt\n\n");
    }

    // =========================================================================
    // (2) Lax problem,  [0,1], T=0.14, outflow BC
    //     Left:  rho=0.445, u=0.698, p=3.528
    //     Right: rho=0.5,   u=0,     p=0.571
    // =========================================================================
    {
        const double xL = 0.0, xR = 1.0, T = 0.14;
        auto init = [](double x) -> State {
            return (x < 0.5) ? prim_to_cons(0.445, 0.698, 3.528)
                              : prim_to_cons(0.5,   0.0,   0.571);
        };
        std::vector<State> U;
        run(400, xL, xR, T, CFL, init, fill_ghost_outflow, U);
        write_plt(U, 400, ng, xL, (xR-xL)/400, "Lax problem", "output/euler_lax_N400.plt");
        std::printf("=== (2) Lax problem  T=%.2f ===\n", T);
        std::printf("Lax     -> output/euler_lax_N400.plt\n\n");
    }

    // =========================================================================
    // (3) Sod shock tube, [0,1], T=0.2, outflow BC
    //     Left:  rho=1,     u=0, p=1
    //     Right: rho=0.125, u=0, p=0.1
    // =========================================================================
    {
        const double xL = 0.0, xR = 1.0, T = 0.2;
        auto init = [](double x) -> State {
            return (x < 0.5) ? prim_to_cons(1.0,   0.0, 1.0)
                              : prim_to_cons(0.125, 0.0, 0.1);
        };
        std::vector<State> U;
        run(400, xL, xR, T, CFL, init, fill_ghost_outflow, U);
        write_plt(U, 400, ng, xL, (xR-xL)/400, "Sod shock tube", "output/euler_sod_N400.plt");
        std::printf("=== (3) Sod shock tube  T=%.2f ===\n", T);
        std::printf("Sod     -> output/euler_sod_N400.plt\n\n");
    }

    // =========================================================================
    // (4) Shu-Osher problem, [-5,5], T=1.8, outflow BC
    //     Left  (x<-4): rho=3.857143, u=2.629369, p=10.333333
    //     Right (x>=-4): rho=1+0.2*sin(5x), u=0, p=1
    // =========================================================================
    {
        const double xL = -5.0, xR = 5.0, T = 1.8;
        auto init = [](double x) -> State {
            return (x < -4.0) ? prim_to_cons(3.857143, 2.629369, 10.333333)
                               : prim_to_cons(1.0 + 0.2*std::sin(5.0*x), 0.0, 1.0);
        };
        std::vector<State> U;
        run(400, xL, xR, T, CFL, init, fill_ghost_outflow, U);
        write_plt(U, 400, ng, xL, (xR-xL)/400, "Shu-Osher", "output/euler_shuosher_N400.plt");
        std::printf("=== (4) Shu-Osher problem  T=%.2f ===\n", T);
        std::printf("Shu-Osher -> output/euler_shuosher_N400.plt\n\n");
    }

    // =========================================================================
    // (5) Blast wave, [0,1], T=0.038, reflective BC
    //     rho=1, u=0 everywhere
    //     p = 1000 (x<0.1),  0.01 (0.1<=x<0.9),  100 (x>=0.9)
    // =========================================================================
    {
        const double xL = 0.0, xR = 1.0, T = 0.038;
        auto init = [](double x) -> State {
            double p = (x < 0.1) ? 1000.0 : (x < 0.9) ? 0.01 : 100.0;
            return prim_to_cons(1.0, 0.0, p);
        };
        std::vector<State> U;
        run(400, xL, xR, T, CFL, init, fill_ghost_reflective, U);
        write_plt(U, 400, ng, xL, (xR-xL)/400, "Blast wave", "output/euler_blast_N400.plt");
        std::printf("=== (5) Blast wave  T=%.3f ===\n", T);
        std::printf("Blast   -> output/euler_blast_N400.plt\n");
    }

    return 0;
}
