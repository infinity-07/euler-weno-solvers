#include <cmath>
#include <filesystem>
#include <iomanip>
#include <map>
#include <mpi.h>
#include <vector>

#include "../include/Equations.hpp"
#include "../include/Utility.hpp"
#include "../include/WENOFV.hpp"

CWENOFV::~CWENOFV()
{
}

void CWENOFV::initializeSolver()
{
    // Note: Variables containing 'world' refer to the entire computational domain

    // Get thread rank and size
    MPI_Comm_rank(MPI_COMM_WORLD, &m_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &m_size);

    m_numProcessorsX = 4; // Number of processors in X direction
    // m_numProcessorsY = 1; // Number of processors in Y direction
    m_procIndexX = m_rank % m_numProcessorsX;
    m_procIndexY = m_rank / m_numProcessorsX;
    const int totalProcessors = m_numProcessorsX;

    if (m_size != totalProcessors)
    {
        std::cerr << "This program requires exactly " << totalProcessors << " processes." << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    if (m_rank == 0)
        std::cout << "Initializing variables..." << std::endl;

    m_testcase = (TESTCASETYPE)std::stoi(option["TESTCASE"]);
    m_rkMeth = (RKMETHOD)std::stoi(option["RKMETH"]);

    m_riemannFluxType = (RIEMANNFLUXTYPE)std::stoi(option["RIEMANNFLUX"]);
    m_reconstructionType = (RECONSTRUCTIONTYPE)std::stoi(option["RECONSTRUCTIONTYPE"]);

    // Set equation parameters based on the testcase
    equation->setEquationParameters(m_testcase);
    m_timeMoments = equation->outputTimes;
    m_varNum = equation->getVarNum();

    // Initialize scheme, PPlimiter, and CFL number from options
    m_scheme = (SCHEMETYPE)std::stoi(option["SCHEME"]);
    m_pplimiter = (SCHEMETYPE)std::stoi(option["PPlimiter"]);
    m_cfl = std::stod(option["CFL"]);

    m_ghostCellNum = 3;

    // Initialize number of elements in X and Y directions
    m_worldElemNumX = std::stoi(option["ELEMNUMX"]);
    m_worldElemNumY = std::stoi(option["ELEMNUMY"]);

    m_worldStartElemX = m_ghostCellNum;
    m_worldStartElemY = m_ghostCellNum;
    m_worldEndElemX = m_worldStartElemX + m_worldElemNumX;
    m_worldEndElemY = m_worldStartElemY + m_worldElemNumY;

    if (m_worldElemNumX % m_numProcessorsX != 0)
    {
        std::cout << m_worldElemNumX << " " << m_numProcessorsX << " " << std::endl;

        std::cerr << "The total number of elements in X and Y directions must be divisible by the number of processors in X and Y directions respectively." << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    // Define element range including ghost cells
    // Calculate the range of elements this process will handle
    m_elemNumX = m_worldElemNumX / m_numProcessorsX;
    m_elemNumY = m_worldElemNumY;
    m_startElemX = m_ghostCellNum;
    m_startElemY = m_ghostCellNum;
    m_endElemX = m_startElemX + m_elemNumX;
    m_endElemY = m_startElemY + m_elemNumY;
    m_totalElemNumX = m_elemNumX + 2 * m_ghostCellNum;
    m_totalElemNumY = m_elemNumY + 2 * m_ghostCellNum;

    // Calculate element size in X and Y directions
    m_deltaX = (equation->xR - equation->xL) / m_worldElemNumX; // Structured grid
    m_deltaY = (equation->yR - equation->yL) / m_worldElemNumY; // Structured grid

    const double procXLeft = equation->xL + m_procIndexX * m_elemNumX * m_deltaX;
    const double procYLeft = equation->yL + m_procIndexY * m_elemNumY * m_deltaY;

    const double procGhostXLeft = procXLeft - m_deltaX * m_ghostCellNum;
    const double procGhostYLeft = procYLeft - m_deltaY * m_ghostCellNum;

    // Set the output directory based on the current timestamp and test case types
    m_outputDir = "./output/";
    m_outputDir += getTimestamp() + "_" + TESTCASETYPE_STRINGS[m_testcase] + "_";
    m_outputDir += SCHEMETYPE_STRINGS[m_scheme] + "_";
    m_outputDir += RECONSTRUCTIONTYPE_STRINGS[m_reconstructionType] + "_";
    m_outputDir += RIEMANNFLUXTYPE_STRINGS[m_riemannFluxType] + "_";
    m_outputDir += sc_common::intToString(m_worldElemNumX) + "x" + sc_common::intToString(m_worldElemNumY) + "/";

    if (m_rank == 0)
        std::cout << "Generating grid..." << std::endl;

    // Generate computational grid
    m_grids.Resize(m_totalElemNumX, m_totalElemNumY);
    for (int ei = 0; ei < m_totalElemNumX; ++ei)
    {
        for (int ej = 0; ej < m_totalElemNumY; ++ej)
        {
            const double loc_xl = procGhostXLeft + ei * m_deltaX;
            const double loc_xr = procGhostXLeft + (ei + 1) * m_deltaX;
            const double loc_yl = procGhostYLeft + ej * m_deltaY;
            const double loc_yr = procGhostYLeft + (ej + 1) * m_deltaY;

            m_grids[ei][ej] = Cgrid(loc_xl, loc_xr, loc_yl, loc_yr);
        }
    }

    if (m_rank == 0)
    {
        m_worldGrids.Resize(m_worldElemNumX + 2 * m_ghostCellNum, m_worldElemNumY + 2 * m_ghostCellNum);
        for (int ei = 0; ei < m_worldElemNumX + 2 * m_ghostCellNum; ++ei)
        {
            for (int ej = 0; ej < m_worldElemNumY + 2 * m_ghostCellNum; ++ej)
            {
                const double loc_xl = equation->xL - m_ghostCellNum * m_deltaX + ei * m_deltaX;
                const double loc_xr = equation->xL - m_ghostCellNum * m_deltaX + (ei + 1) * m_deltaX;
                const double loc_yl = equation->yL - m_ghostCellNum * m_deltaY + ej * m_deltaY;
                const double loc_yr = equation->yL - m_ghostCellNum * m_deltaY + (ej + 1) * m_deltaY;

                m_worldGrids[ei][ej] = Cgrid(loc_xl, loc_xr, loc_yl, loc_yr);
            }
        }
    }

    // Resize solution matrix and initialize variables
    m_Uh.Resize(m_totalElemNumX, m_totalElemNumY);
    for (int ei = 0; ei != m_totalElemNumX; ++ei)
        for (int ej = 0; ej != m_totalElemNumY; ++ej)
            m_Uh[ei][ej].vector.Resize(m_varNum);

    if (m_rank == 0)
    {
        // Initialize arrays to store global data
        m_worldUh.Resize(m_worldElemNumX + 2 * m_ghostCellNum, m_worldElemNumY + 2 * m_ghostCellNum);
        for (int ei = 0; ei != m_worldElemNumX + 2 * m_ghostCellNum; ei++)
            for (int ej = 0; ej != m_worldElemNumY + 2 * m_ghostCellNum; ej++)
                m_worldUh[ei][ej].vector.Resize(m_varNum);
    }

    // Resize and initialize Un matrix for storing solutions
    m_Un.Resize(m_totalElemNumX, m_totalElemNumY);
    for (int ei = 0; ei != m_totalElemNumX; ++ei)
        for (int ej = 0; ej != m_totalElemNumY; ++ej)
            m_Un[ei][ej].vector.Resize(m_varNum);

    // Resize and initialize RHS matrix
    m_rhs.Resize(m_totalElemNumX, m_totalElemNumY);
    for (int ei = 0; ei != m_totalElemNumX; ++ei)
        for (int ej = 0; ej != m_totalElemNumY; ++ej)
            m_rhs[ei][ej].vector.Resize(m_varNum);

    // Initialize number of Gauss points and resize reference points and weights
    m_gpNum = 4;
    m_gpoints_ref.Resize(m_gpNum);
    m_gweights_ref.Resize(m_gpNum);
    sc_math::GaussLobatto_ref(m_gpNum, m_gpoints_ref, m_gweights_ref);
    // Note: The sum of m_gweights_ref is 2

    // Resize and initialize flux matrices
    m_gridFlux.Resize(m_totalElemNumX, m_totalElemNumY);
    for (int ei = 0; ei < m_totalElemNumX; ++ei)
    {
        for (int ej = 0; ej < m_totalElemNumY; ++ej)
        {
            m_gridFlux[ei][ej].bottomFlux.Resize(m_varNum, m_gpNum);
            m_gridFlux[ei][ej].topFlux.Resize(m_varNum, m_gpNum);
            m_gridFlux[ei][ej].leftFlux.Resize(m_varNum, m_gpNum);
            m_gridFlux[ei][ej].rightFlux.Resize(m_varNum, m_gpNum);
        }
    }

    if (m_rank == 0)
    {
        m_worldGridFlux.Resize(m_worldElemNumX + 2 * m_ghostCellNum, m_worldElemNumY + 2 * m_ghostCellNum);
        for (int ei = 0; ei < m_worldElemNumX + 2 * m_ghostCellNum; ++ei)
        {
            for (int ej = 0; ej < m_worldElemNumY + 2 * m_ghostCellNum; ++ej)
            {
                m_worldGridFlux[ei][ej].bottomFlux.Resize(m_varNum, m_gpNum);
                m_worldGridFlux[ei][ej].topFlux.Resize(m_varNum, m_gpNum);
                m_worldGridFlux[ei][ej].leftFlux.Resize(m_varNum, m_gpNum);
                m_worldGridFlux[ei][ej].rightFlux.Resize(m_varNum, m_gpNum);
            }
        }
    }

    // PP-limiter theta
    m_totalTheta.Resize(m_totalElemNumX, m_totalElemNumY);
    if (m_rank == 0)
        m_worldTotalTheta.Resize(m_worldElemNumX + 2 * m_ghostCellNum, m_worldElemNumY + 2 * m_ghostCellNum);

    // DeltaT for every cell
    m_totalDeltaT.Resize(m_totalElemNumX, m_totalElemNumY);
    if (m_rank == 0)
        m_worldTotalDeltaT.Resize(m_worldElemNumX + 2 * m_ghostCellNum, m_worldElemNumY + 2 * m_ghostCellNum);

    m_totalLambdaY.Resize(m_totalElemNumX, m_totalElemNumY);
    if (m_rank == 0)
        m_worldTotalLambdaY.Resize(m_worldElemNumX + 2 * m_ghostCellNum, m_worldElemNumY + 2 * m_ghostCellNum);

    m_totalLambdaX.Resize(m_totalElemNumX, m_totalElemNumY);
    if (m_rank == 0)
        m_worldTotalLambdaX.Resize(m_worldElemNumX + 2 * m_ghostCellNum, m_worldElemNumY + 2 * m_ghostCellNum);

    if (m_rank == 0)
        std::cout << "Outputing config document..." << std::endl;
    if (m_rank == 0)
        backupProjectFiles();

    initializeAve();

    MPI_Barrier(MPI_COMM_WORLD);
    std::cout << m_rank << " finished initialization." << std::endl;
    exchangeGhostCellsValue();
    // outputPerRankAveWithGhost("initial");

    MPI_Barrier(MPI_COMM_WORLD);
}
void CWENOFV::initializeAve(void)
{
    const int loc_gpNum = 4; // Number of Gauss points for local integration
    double gPointX, gWeightX;
    double gPointY, gWeightY;
    Array1D<double> loc_gpoints_ref(loc_gpNum), loc_gweights_ref(loc_gpNum);
    sc_math::GaussLegendre_ref(loc_gpNum, loc_gpoints_ref, loc_gweights_ref);

    Array1D<double> Conserved_var(m_varNum);

    if (m_rank == 0)
        std::cout << "Initializing cell averages..." << std::endl;

    for (int ei = m_startElemX; ei != m_endElemX; ++ei)
    {
        for (int ej = m_startElemY; ej != m_endElemY; ++ej)
        {
            m_Uh[ei][ej].vector.setZero();

            // Loop over Gauss points for numerical integration
            for (int gpi = 0; gpi != loc_gpNum; ++gpi)
            {
                for (int gpj = 0; gpj != loc_gpNum; ++gpj)
                {
                    // Calculate the Gauss point location within the cell
                    gPointX = m_grids[ei][ej].m_xCenter + 0.5 * m_grids[ei][ej].m_xDistance * loc_gpoints_ref[gpi];
                    gPointY = m_grids[ei][ej].m_yCenter + 0.5 * m_grids[ei][ej].m_yDistance * loc_gpoints_ref[gpj];

                    // Calculate the Gauss weights for the cell
                    gWeightX = 0.5 * m_grids[ei][ej].m_xDistance * loc_gweights_ref[gpi];
                    gWeightY = 0.5 * m_grids[ei][ej].m_yDistance * loc_gweights_ref[gpj];

                    // Get the initial conserved variables at the Gauss point
                    equation->getU0(gPointX, gPointY, Conserved_var);

                    // Accumulate the weighted conserved variables
                    for (int r = 0; r != m_varNum; ++r)
                        m_Uh[ei][ej].vector[r] += Conserved_var[r] * gWeightX * gWeightY;
                }
            }
            // Normalize by the cell area to get the average value
            for (int r = 0; r != m_varNum; ++r)
                m_Uh[ei][ej].vector[r] = m_Uh[ei][ej].vector[r] / m_grids[ei][ej].m_area;
        }
    }
    if (m_rank == 0)
        std::cout << "Cell averages initialization completed..." << std::endl;
}

void CWENOFV::run(void)
{
    ///////////////////////////////////////////////////////////////////////////////
    // Main execution function for the WENO finite volume solver
    // Handles time integration using different Runge-Kutta methods
    // Includes parallel processing support using MPI
    ///////////////////////////////////////////////////////////////////////////////

    m_solverTimer.reset("solver");
    m_mainTimer.reset("main", &m_solverTimer);
    m_wenoTimer.reset("weno", &m_mainTimer);
    m_ppLimiterTimer.reset("ppLimiter", &m_mainTimer);
    m_FVTimer.reset("FV", &m_mainTimer);
    m_outputTimer.reset("output", &m_solverTimer);
    m_initialiTimer.reset("initialization", &m_solverTimer);
    m_riemannTimer.reset("riemann", &m_mainTimer);
    m_MPITimer.reset("mpi", &m_solverTimer);

    m_solverTimer.start();

    m_initialiTimer.start();
    initializeSolver();
    m_initialiTimer.pause();

    // Initialize current time
    double now = 0;
    int count(0);

    int m_currentOutputIndex = 1; // 初始指向第一个输出时刻

    m_outputTimer.start();
    outputResults(count, now, "initial");
    m_outputTimer.pause();

    m_mainTimer.start();

    // 主循环改为处理多个输出时间点
    while (m_currentOutputIndex < m_timeMoments.size())
    {
        const double targetTime = m_timeMoments[m_currentOutputIndex];

        // 时间积分到当前目标时刻
        while (std::abs(now - targetTime) > 1e-10)
        {
            // 计算允许的最大时间步
            const double remainingTime = targetTime - now;
            double timestep = calculateDeltaT(now);
            timestep = std::min(timestep, remainingTime);

            performTimeIntegration(timestep);
            now += timestep;
            count++;

            // 更新进度
            if (m_rank == 0 && count % 10 == 0)
                m_solverTimer.updateProgress(now / m_timeMoments.back());

            if (m_rank == 0 && count % 1000 == 0)
            {
                std::cout << "\n"
                          << std::endl;

                m_solverTimer.printHierarchy();

                std::cout << "\n"
                          << std::endl;
            }

            m_mainTimer.pause();
            m_outputTimer.start();
            outputResults(count, now);
            m_outputTimer.pause();
            m_mainTimer.start();
        }

        // 到达目标时刻后输出
        m_mainTimer.pause();
        m_outputTimer.start();
        outputResults(count, now, "intermediate");
        m_outputTimer.pause();
        m_mainTimer.start();

        m_currentOutputIndex++;
    }

    // 最终输出
    m_mainTimer.pause();
    m_outputTimer.start();
    outputResults(count, now, "final");
    m_outputTimer.pause();

    if (m_rank == 0)
        m_solverTimer.printHierarchy();
}

void CWENOFV::RunRK1(double deltaT)
{
    // Assemble the right-hand side (RHS) for the equations
    assembleRHS();

    // Update solution vector using the RK2 coefficients
    for (int ei = m_startElemX; ei != m_endElemX; ei++)
        for (int ej = m_startElemY; ej != m_endElemY; ej++)
            for (int r = 0; r < m_varNum; r++)
                m_Uh[ei][ej].vector[r] += deltaT * m_rhs[ei][ej].vector[r];
}
void CWENOFV::RunRK2(double deltaT)
{
    // Copy current solution to temporary storage
    for (int ei = m_startElemX; ei != m_endElemX; ei++)
        for (int ej = m_startElemY; ej != m_endElemY; ej++)
            for (int r = 0; r != m_varNum; ++r)
                m_Un[ei][ej].vector[r] = m_Uh[ei][ej].vector[r];

    for (int step = 0; step != 2; step++)
    {
        // Assemble the right-hand side (RHS) for the equations
        assembleRHS();

        double a, b, c;
        // Set coefficients for the second-order Runge-Kutta scheme based on the step
        switch (step)
        {
        case 0:
            a = 1.0;
            b = 0.0;
            c = 1.0;
            break;
        case 1:
            a = 0.5;
            b = 0.5;
            c = 0.5;
            break;
        default:
            std::cout << "Error: Invalid RK2 step" << std::endl;
            std::cin.get();
            exit(1);
            break;
        }

        // Update solution vector using the RK2 coefficients
        for (int ei = m_startElemX; ei != m_endElemX; ei++)
            for (int ej = m_startElemY; ej != m_endElemY; ej++)
                for (int r = 0; r < m_varNum; r++)
                    m_Uh[ei][ej].vector[r] = a * m_Un[ei][ej].vector[r] + b * m_Uh[ei][ej].vector[r] + c * deltaT * m_rhs[ei][ej].vector[r];
    }
}
void CWENOFV::RunRK3(double deltaT)
{
    // Copy current solution to temporary storage
    for (int ei = m_startElemX; ei != m_endElemX; ei++)
        for (int ej = m_startElemY; ej != m_endElemY; ej++)
            for (int r = 0; r != m_varNum; ++r)
                m_Un[ei][ej].vector[r] = m_Uh[ei][ej].vector[r];

    for (int step = 0; step != 3; step++)
    {
        // Assemble the right-hand side (RHS) for the equations
        assembleRHS();

        double a, b, c;
        // Set coefficients for the third-order Runge-Kutta scheme based on the step
        switch (step)
        {
        case 0:
            a = 1.0;
            b = 0.0;
            c = 1.0;
            break;
        case 1:
            a = 3.0 / 4.0;
            b = 1.0 / 4.0;
            c = 1.0 / 4.0;
            break;
        case 2:
            a = 1.0 / 3.0;
            b = 2.0 / 3.0;
            c = 2.0 / 3.0;
            break;
        default:
            std::cout << "Error: Invalid RK3 step" << std::endl;
            std::cin.get();
            exit(1);
            break;
        }

        // Update solution vector using the RK3 coefficients
        for (int ei = m_startElemX; ei != m_endElemX; ei++)
            for (int ej = m_startElemY; ej != m_endElemY; ej++)
                for (int r = 0; r < m_varNum; r++)
                    m_Uh[ei][ej].vector[r] = a * m_Un[ei][ej].vector[r] + b * m_Uh[ei][ej].vector[r] + c * deltaT * m_rhs[ei][ej].vector[r];
    }
}
double CWENOFV::calculateDeltaT(double now)
{
    // Initialize timestep to a large value
    double timestep(1.0);

    int localExistNan(0);

    // Temporary variables for calculations
    Array1D<double> loc_Uh(m_varNum);
    loc_Uh.setZero();

    // calculate the time step
    for (int ei = m_startElemX; ei != m_endElemX; ei++)
    {
        for (int ej = m_startElemY; ej != m_endElemY; ej++)
        {
            // Extract average solution values for the cell
            for (int r = 0; r != m_varNum; ++r)
                loc_Uh[r] = m_Uh[ei][ej].vector[r];

            // Calculate local timestep based on CFL condition
            const double eigenvalueX = equation->getMaxEigenValue(loc_Uh, 1, 0);
            const double eigenvalueY = equation->getMaxEigenValue(loc_Uh, 0, 1);
            double tmp = m_cfl / (eigenvalueX / m_deltaX + eigenvalueY / m_deltaY);

            // tmp = 10.0 * m_deltaX * m_deltaX; // for 6-order accuracy test

            m_totalDeltaT[ei][ej] = tmp;
            if (isnan(tmp))
            {
                localExistNan = 1;
                std::cout << loc_Uh << "\n"
                          << std::endl;
            }

            // Update timestep if smaller timestep is found
            if (tmp > timestep)
                continue;
            else
                timestep = tmp;
        }
    }

    // Reduce existNan across all processes
    int globalExistNan;
    MPI_Allreduce(&localExistNan, &globalExistNan, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    if (globalExistNan > 0)
    {
        if (m_rank == 0)
            std::cout << "Error: exist nan DeltaT" << std::endl;

        MPI_Barrier(MPI_COMM_WORLD);

        outputDeltaT(sc_common::doubleToString(now));
        std::cin.get();
        exit(1);
    }

    // Obtain the minimum timestep across all processes using MPI_Reduce
    const double localTimestep = timestep;
    double globalTimestep;
    MPI_Reduce(&localTimestep, &globalTimestep, 1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Bcast(&globalTimestep, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    return globalTimestep;
}
void CWENOFV::performTimeIntegration(double timestep)
{
    // // Time integration step
    // const double deltaT = calculateDeltaT(now);

    switch (m_rkMeth)
    {
    case RK1:
        RunRK1(timestep);
        break;
    case RK2:
        RunRK2(timestep);
        break;
    case RK3:
        RunRK3(timestep);
        break;
    default:
        std::cout << "Error: Invalid Runge-Kutta method" << std::endl;
        std::cin.get();
        exit(1);
    }

    // // Update current time and count iterations
    // now = now + deltaT;
    // count++;
}

void CWENOFV::assembleRHS(void)
{
    for (int ei = 0; ei != m_totalElemNumX; ei++)
        for (int ej = 0; ej != m_totalElemNumY; ej++)
            m_rhs[ei][ej].vector.setZero();

    m_wenoTimer.start();
    // Calculate numerical fluxes using WENO scheme
    switch (m_reconstructionType)
    {
    case CONVERVATIVE: // reconstruct conservative variables
        getFlux_conservative();
        break;
    case CHARACTERISTIC: // reconstruct characteristic variables
        getFlux_characteristic();
        break;
        // case PRIMITIVE: // reconstruct primitive variables
        //     getFlux_primitive();
        //     break;
        // case PRIMITIVE2: // reconstruct primitive variables(a imporved version)
        //     getFlux_primitive2();
        // break;
    case PRIMITIVE3: // reconstruct primitive variables(a imporved version)
        getFlux_primitive3();
        break;
    // case ThincOnlyForZ1: // reconstruct primitive variables(a imporved version)
    //     getFlux_WENOEXPandTHINC();
    //     break;
    default:
        std::cerr << "Error: Invalid reconstruction type" << std::endl;
        break;
    }
    m_wenoTimer.pause();

    // useFVLimiter();

    // Apply bound-preserving limiter
    m_ppLimiterTimer.start();
    if (m_pplimiter == true)
        useBoundPreservingLimiter();
    m_ppLimiterTimer.pause();

    // Compute numerical flux using Riemann solver
    assembleBoundaryFaceTerm();

    // Assemble source term for specific test cases (e.g., gravity term for DAMBREAK)
    assembleSourceTerm();
}

void CWENOFV::getFlux_conservative(void)
{
    ///////////////////////////////////////////////////////////////////////////////////////
    /////// Implement the 2D WENO scheme using a dimension by dimension approach. /////////
    ///////////////////////////////////////////////////////////////////////////////////////

    // Li, Z., Vittoz, L., Oger, G., & Le Touzé, D. (2022).
    // A simplified and efficient weakly-compressible FV-WENO scheme for immiscible two-phase flows.
    // Computers & Fluids, 244. https://doi.org/10.1016/j.compfluid.2022.105555

    // Warning: only for GaussType = Lobatto N = 4

    m_wenoTimer.pause();
    m_mainTimer.pause();

    exchangeGhostCellsValue();

    m_mainTimer.start();
    m_wenoTimer.start();

    m_totalLambdaY.setZero();

    const int tempNum = 7; // Number of stencil points

    Array1D<double> loc_Uh(m_varNum);
    Array2D<Cvector> Uave(tempNum, tempNum);
    Array2D<Cvector> Ugp(m_gpNum, m_gpNum);
    Array2D<Cvector> Utemple(tempNum, m_gpNum);

    for (int tempIndex = 0; tempIndex != tempNum; tempIndex++)
        for (int gp = 0; gp != m_gpNum; gp++)
            Utemple[tempIndex][gp].vector.Resize(m_varNum);

    for (int i = 0; i != tempNum; ++i)
        for (int j = 0; j != tempNum; ++j)
            Uave[i][j].vector.Resize(m_varNum);

    for (int gpi = 0; gpi != m_gpNum; gpi++)
        for (int gpj = 0; gpj != m_gpNum; gpj++)
            Ugp[gpi][gpj].vector.Resize(m_varNum);

    // use WENO limiter for every cell
    for (int ei = m_startElemX; ei != m_endElemX; ei++)
    {
        for (int ej = m_startElemY; ej != m_endElemY; ej++)
        {
            //(1)Step-1: set stencil
            for (int r = 0; r != m_varNum; ++r)
                for (int eii = 0; eii != tempNum; eii++)
                    for (int ejj = 0; ejj != tempNum; ejj++)
                        Uave[eii][ejj].vector[r] = m_Uh[ei + eii - 3][ej + ejj - 3].vector[r];

            //(3)Step-3: weno restruction in y-direction
            for (int tempIndex = 0; tempIndex != tempNum; tempIndex++)
            {
                for (int gp = 0; gp != m_gpNum; ++gp)
                {
                    for (int r = 0; r != m_varNum; ++r)
                    {
                        double uavemmm = Uave[tempIndex][0].vector[r];
                        double uavemm = Uave[tempIndex][1].vector[r];
                        double uavem = Uave[tempIndex][2].vector[r];
                        double uavec = Uave[tempIndex][3].vector[r];
                        double uavep = Uave[tempIndex][4].vector[r];
                        double uavepp = Uave[tempIndex][5].vector[r];
                        double uaveppp = Uave[tempIndex][6].vector[r];

                        Utemple[tempIndex][gp].vector[r] = useWENO(uavemmm, uavemm, uavem, uavec, uavep, uavepp, uaveppp, gp, m_totalLambdaY[ei][ej]);
                    }
                }
            }

            //(6)Step-6: weno restruction in x-direction
            for (int gpj = 0; gpj != m_gpNum; ++gpj) // y
            {
                for (int gpi = 0; gpi != m_gpNum; ++gpi) // x
                {
                    if (gpi == 0 || gpi == m_gpNum - 1 || gpj == 0 || gpj == m_gpNum - 1)
                    {
                        for (int r = 0; r != m_varNum; ++r)
                        {
                            double uavemmm = Utemple[0][gpj].vector[r];
                            double uavemm = Utemple[1][gpj].vector[r];
                            double uavem = Utemple[2][gpj].vector[r];
                            double uavec = Utemple[3][gpj].vector[r];
                            double uavep = Utemple[4][gpj].vector[r];
                            double uavepp = Utemple[5][gpj].vector[r];
                            double uaveppp = Utemple[6][gpj].vector[r];

                            Ugp[gpi][gpj].vector[r] = useWENO(uavemmm, uavemm, uavem, uavec, uavep, uavepp, uaveppp, gpi, m_totalLambdaY[ei][ej]);
                        }
                    }
                }
            }

            // Step-6: get flux
            for (int r = 0; r != m_varNum; r++)
            {
                for (int gp = 0; gp != m_gpNum; gp++)
                {
                    m_gridFlux[ei][ej].bottomFlux[r][gp] = Ugp[gp][0].vector[r];
                    m_gridFlux[ei][ej].topFlux[r][gp] = Ugp[gp][m_gpNum - 1].vector[r];
                    m_gridFlux[ei][ej].leftFlux[r][gp] = Ugp[0][gp].vector[r];
                    m_gridFlux[ei][ej].rightFlux[r][gp] = Ugp[m_gpNum - 1][gp].vector[r];
                }
            }
        }
    }
}
void CWENOFV::getFlux_characteristic(void)
{
    ///////////////////////////////////////////////////////////////////////////////////////
    /////// Implement the 2D WENO scheme using a dimension by dimension approach. /////////
    ///////////////////////////////////////////////////////////////////////////////////////

    // Li, Z., Vittoz, L., Oger, G., & Le Touzé, D. (2022).
    // A simplified and efficient weakly-compressible FV-WENO scheme for immiscible two-phase flows.
    // Computers & Fluids, 244. https://doi.org/10.1016/j.compfluid.2022.105555

    // Warning: only for GaussType = Lobatto N = 4
    m_wenoTimer.pause();
    m_mainTimer.pause();
    exchangeGhostCellsValue();
    // getWorldUh();
    // worldToProcUh();

    m_mainTimer.start();
    m_wenoTimer.start();

    m_totalLambdaY.setZero();

    const int tempNum = 7; // Number of stencil points

    Array1D<double> loc_Uh(m_varNum);
    Array2D<double> eigenMatrixL(m_varNum, m_varNum), eigenMatrixR(m_varNum, m_varNum);
    Array2D<Cvector> Uave(tempNum, tempNum), Uave_c(tempNum, tempNum);
    Array2D<Cvector> Ugp_c(m_gpNum, m_gpNum), Ugp(m_gpNum, m_gpNum);
    Array2D<Cvector> Utemple_c(tempNum, m_gpNum);
    Array2D<Cvector> Utemple(tempNum, m_gpNum);

    for (int tempIndex = 0; tempIndex != tempNum; tempIndex++)
    {
        for (int gp = 0; gp != m_gpNum; gp++)
        {
            Utemple[tempIndex][gp].vector.Resize(m_varNum);
            Utemple_c[tempIndex][gp].vector.Resize(m_varNum);
        }
    }

    for (int i = 0; i != tempNum; ++i)
    {
        for (int j = 0; j != tempNum; ++j)
        {
            Uave[i][j].vector.Resize(m_varNum);
            Uave_c[i][j].vector.Resize(m_varNum);
        }
    }

    for (int gpi = 0; gpi != m_gpNum; gpi++)
    {
        for (int gpj = 0; gpj != m_gpNum; gpj++)
        {
            Ugp_c[gpi][gpj].vector.Resize(m_varNum);
            Ugp[gpi][gpj].vector.Resize(m_varNum);
        }
    }

    // use WENO limiter for every cell
    for (int ei = m_startElemX; ei != m_endElemX; ei++)
    {
        for (int ej = m_startElemY; ej != m_endElemY; ej++)
        {
            //(1)Step-1: set stencil
            for (int r = 0; r != m_varNum; ++r)
                for (int eii = 0; eii != tempNum; eii++)
                    for (int ejj = 0; ejj != tempNum; ejj++)
                        Uave[eii][ejj].vector[r] = m_Uh[ei + eii - 3][ej + ejj - 3].vector[r];

            //(2)Step-2: y-direction characteristic projection
            for (int i = 0; i != tempNum; ++i)
            {
                loc_Uh = Uave[i][3].vector;
                equation->getLEigenMatrix(loc_Uh, 0, 1, eigenMatrixL);

                for (int j = 0; j != tempNum; ++j)
                    Uave_c[i][j].vector = eigenMatrixL * Uave[i][j].vector;
            }

            //(3)Step-3: weno restruction in y-direction
            for (int tempIndex = 0; tempIndex != tempNum; tempIndex++)
            {
                for (int gp = 0; gp != m_gpNum; ++gp)
                {
                    for (int r = 0; r != m_varNum; ++r)
                    {
                        double uavemmm = Uave_c[tempIndex][0].vector[r];
                        double uavemm = Uave_c[tempIndex][1].vector[r];
                        double uavem = Uave_c[tempIndex][2].vector[r];
                        double uavec = Uave_c[tempIndex][3].vector[r];
                        double uavep = Uave_c[tempIndex][4].vector[r];
                        double uavepp = Uave_c[tempIndex][5].vector[r];
                        double uaveppp = Uave_c[tempIndex][6].vector[r];

                        Utemple_c[tempIndex][gp].vector[r] = useWENO(uavemmm, uavemm, uavem, uavec, uavep, uavepp, uaveppp, gp, m_totalLambdaY[ei][ej]);
                    }
                }
            }

            //(4)Step-4: y-direction project back to physical space
            for (int tempIndex = 0; tempIndex != tempNum; tempIndex++)
            {
                loc_Uh = Uave[tempIndex][3].vector;
                equation->getREigenMatrix(loc_Uh, 0, 1, eigenMatrixR);

                for (int gp = 0; gp != m_gpNum; ++gp)
                    Utemple[tempIndex][gp].vector = eigenMatrixR * Utemple_c[tempIndex][gp].vector;
            }

            //(5)Step-5: x-direction characteristic projection compute eigenMatrix
            loc_Uh = Uave[3][3].vector;
            equation->getLEigenMatrix(loc_Uh, 1, 0, eigenMatrixL);
            equation->getREigenMatrix(loc_Uh, 1, 0, eigenMatrixR);

            for (int tempIndex = 0; tempIndex != tempNum; tempIndex++)
                for (int gp = 0; gp != m_gpNum; ++gp)
                    Utemple_c[tempIndex][gp].vector = eigenMatrixL * Utemple[tempIndex][gp].vector;

            //(6)Step-6: weno restruction in x-direction
            for (int gpj = 0; gpj != m_gpNum; ++gpj) // y
            {
                for (int gpi = 0; gpi != m_gpNum; ++gpi) // x
                {
                    if (gpi == 0 || gpi == m_gpNum - 1 || gpj == 0 || gpj == m_gpNum - 1)
                    {
                        for (int r = 0; r != m_varNum; ++r)
                        {
                            double uavemmm = Utemple_c[0][gpj].vector[r];
                            double uavemm = Utemple_c[1][gpj].vector[r];
                            double uavem = Utemple_c[2][gpj].vector[r];
                            double uavec = Utemple_c[3][gpj].vector[r];
                            double uavep = Utemple_c[4][gpj].vector[r];
                            double uavepp = Utemple_c[5][gpj].vector[r];
                            double uaveppp = Utemple_c[6][gpj].vector[r];

                            Ugp_c[gpi][gpj].vector[r] = useWENO(uavemmm, uavemm, uavem, uavec, uavep, uavepp, uaveppp, gpi, m_totalLambdaY[ei][ej]);
                        }

                        //(7)Step-7: x-direction project back to physical space
                        Ugp[gpi][gpj].vector = eigenMatrixR * Ugp_c[gpi][gpj].vector;
                    }
                }
            }

            // Step-6: get flux
            for (int r = 0; r != m_varNum; r++)
            {
                for (int gp = 0; gp != m_gpNum; gp++)
                {
                    m_gridFlux[ei][ej].bottomFlux[r][gp] = Ugp[gp][0].vector[r];
                    m_gridFlux[ei][ej].topFlux[r][gp] = Ugp[gp][m_gpNum - 1].vector[r];
                    m_gridFlux[ei][ej].leftFlux[r][gp] = Ugp[0][gp].vector[r];
                    m_gridFlux[ei][ej].rightFlux[r][gp] = Ugp[m_gpNum - 1][gp].vector[r];
                }
            }
        }
    }
}
void CWENOFV::getFlux_primitive3(void)
{
    ///////////////////////////////////////////////////////////////////////////////////////
    /////// Implement reconstructing the primitive variables /////////
    ///////////////////////////////////////////////////////////////////////////////////////

    // primitive variables: z1, prssure, U, V

    m_mainTimer.pause();
    m_wenoTimer.pause();
    exchangeGhostCellsValue();
    m_wenoTimer.start();
    m_mainTimer.pause();

    m_totalLambdaY.setZero();
    m_totalLambdaX.setZero();

    const int tempNum = 7; // Number of

    Array1D<double> loc_Uh(m_varNum);

    Array2D<Cvector> primitiveVariablesAve(m_totalElemNumX, m_totalElemNumY);
    for (int ei = 0; ei != m_totalElemNumX; ei++)
    {
        for (int ej = 0; ej != m_totalElemNumY; ej++)
        {
            primitiveVariablesAve[ei][ej].vector.Resize(m_varNum);

            loc_Uh = m_Uh[ei][ej].vector;

            const double rho = loc_Uh[0];
            const double u = loc_Uh[1] / rho;
            const double v = loc_Uh[2] / rho;
            const double p = equation->getPressure(loc_Uh);

            primitiveVariablesAve[ei][ej].vector[0] = rho;
            primitiveVariablesAve[ei][ej].vector[1] = p;
            primitiveVariablesAve[ei][ej].vector[2] = u;
            primitiveVariablesAve[ei][ej].vector[3] = v;
        }
    }

    Array2D<Cvector> Utemple(tempNum, m_gpNum);
    for (int tempIndex = 0; tempIndex != tempNum; tempIndex++)
        for (int gp = 0; gp != m_gpNum; gp++)
            Utemple[tempIndex][gp].vector.Resize(m_varNum);

    Array2D<Cvector> templeAve(tempNum, tempNum);
    for (int ei = 0; ei != tempNum; ei++)
        for (int ej = 0; ej != tempNum; ej++)
            templeAve[ei][ej].vector.Resize(m_varNum);

    Array2D<Cvector> Ugp(m_gpNum, m_gpNum);
    Array2D<Cvector> conservativeVariablesGP(m_gpNum, m_gpNum);

    for (int gpi = 0; gpi != m_gpNum; gpi++)
    {
        for (int gpj = 0; gpj != m_gpNum; gpj++)
        {
            Ugp[gpi][gpj].vector.Resize(m_varNum);
            conservativeVariablesGP[gpi][gpj].vector.Resize(m_varNum);
        }
    }

    // use WENO limiter for every cell
    for (int ei = m_startElemX; ei != m_endElemX; ei++)
    {
        for (int ej = m_startElemY; ej != m_endElemY; ej++)
        {
            //(1)Step-1: set stencil
            for (int r = 0; r != m_varNum; ++r)
                for (int eii = 0; eii != tempNum; eii++)
                    for (int ejj = 0; ejj != tempNum; ejj++)
                        templeAve[eii][ejj].vector[r] = primitiveVariablesAve[ei + eii - 3][ej + ejj - 3].vector[r];

            //(3)Step-3: weno restruction in y-direction
            for (int tempIndex = 0; tempIndex != tempNum; tempIndex++)
            {
                for (int gp = 0; gp != m_gpNum; ++gp)
                {
                    for (int r = 0; r != m_varNum; ++r)
                    {
                        double uavemmm = templeAve[tempIndex][0].vector[r];
                        double uavemm = templeAve[tempIndex][1].vector[r];
                        double uavem = templeAve[tempIndex][2].vector[r];
                        double uavec = templeAve[tempIndex][3].vector[r];
                        double uavep = templeAve[tempIndex][4].vector[r];
                        double uavepp = templeAve[tempIndex][5].vector[r];
                        double uaveppp = templeAve[tempIndex][6].vector[r];

                        // Utemple[tempIndex][gp].vector[r] = useWENO(uavemmm, uavemm, uavem, uavec, uavep, uavepp, uaveppp, gp);
                        if (r == 0)
                            Utemple[tempIndex][gp].vector[r] = useWENO(uavemmm, uavemm, uavem, uavec, uavep, uavepp, uaveppp, gp, m_totalLambdaY[ei][ej]);
                        else
                            Utemple[tempIndex][gp].vector[r] = WENO5threconstruction(uavemm, uavem, uavec, uavep, uavepp, gp);
                    }
                }
            }
            m_totalLambdaY[ei][ej] /= m_gpNum * tempNum;

            //(4)Step-4: weno restruction in x-direction
            for (int gpj = 0; gpj != m_gpNum; ++gpj) // y
            {
                for (int gpi = 0; gpi != m_gpNum; ++gpi) // x
                {
                    if (gpi == 0 || gpi == m_gpNum - 1 || gpj == 0 || gpj == m_gpNum - 1)
                    {
                        for (int r = 0; r != m_varNum; ++r)
                        {
                            double uavemmm = Utemple[0][gpj].vector[r];
                            double uavemm = Utemple[1][gpj].vector[r];
                            double uavem = Utemple[2][gpj].vector[r];
                            double uavec = Utemple[3][gpj].vector[r];
                            double uavep = Utemple[4][gpj].vector[r];
                            double uavepp = Utemple[5][gpj].vector[r];
                            double uaveppp = Utemple[6][gpj].vector[r];

                            // Ugp[gpi][gpj].vector[r] = useWENO(uavemmm, uavemm, uavem, uavec, uavep, uavepp, uaveppp, gpi);

                            if (r == 0)
                                Ugp[gpi][gpj].vector[r] = useWENO(uavemmm, uavemm, uavem, uavec, uavep, uavepp, uaveppp, gpi, m_totalLambdaX[ei][ej]);
                            else
                                Ugp[gpi][gpj].vector[r] = WENO5threconstruction(uavemm, uavem, uavec, uavep, uavepp, gpi);
                        }
                    }
                }
            }
            m_totalLambdaX[ei][ej] /= 12.0;

            // Step-5: primitiveVariablesAve to conservativeVariablesAve
            for (int gpi = 0; gpi != m_gpNum; gpi++)
            {
                for (int gpj = 0; gpj != m_gpNum; gpj++)
                {
                    const double rho = Ugp[gpi][gpj].vector[0];
                    const double p   = Ugp[gpi][gpj].vector[1];
                    const double u   = Ugp[gpi][gpj].vector[2];
                    const double v   = Ugp[gpi][gpj].vector[3];
                    const double E   = p / (equation->euler_gamma - 1.0) + 0.5 * rho * (u * u + v * v);

                    conservativeVariablesGP[gpi][gpj].vector[0] = rho;
                    conservativeVariablesGP[gpi][gpj].vector[1] = rho * u;
                    conservativeVariablesGP[gpi][gpj].vector[2] = rho * v;
                    conservativeVariablesGP[gpi][gpj].vector[3] = E;
                }
            }

            // Step-6: get flux
            for (int r = 0; r != m_varNum; r++)
            {
                for (int gp = 0; gp != m_gpNum; gp++)
                {
                    m_gridFlux[ei][ej].bottomFlux[r][gp] = conservativeVariablesGP[gp][0].vector[r];
                    m_gridFlux[ei][ej].topFlux[r][gp] = conservativeVariablesGP[gp][m_gpNum - 1].vector[r];
                    m_gridFlux[ei][ej].leftFlux[r][gp] = conservativeVariablesGP[0][gp].vector[r];
                    m_gridFlux[ei][ej].rightFlux[r][gp] = conservativeVariablesGP[m_gpNum - 1][gp].vector[r];
                }
            }
        }
    }
}

// 一维分解专用的边界条件设置函数
void CWENOFV::setBoundaryGPs1D()
{
    switch (equation->boundaryCondition)
    {
    case PERIOD:
        // Y方向
        for (int ei = m_startElemX; ei != m_endElemX; ei++)
        {
            for (int r = 0; r != m_varNum; ++r)
            {
                for (int gp = 0; gp != m_gpNum; ++gp)
                {
                    m_gridFlux[ei][m_startElemY - 1].topFlux[r][gp] = m_gridFlux[ei][m_endElemY - 1].topFlux[r][gp]; // bottom
                    m_gridFlux[ei][m_endElemY].bottomFlux[r][gp] = m_gridFlux[ei][m_startElemY].bottomFlux[r][gp];   // top
                }
            }
        }

        // X方向已经处理好了
        break;
    case NEUMANN:
        // Y方向
        for (int ei = m_startElemX; ei != m_endElemX; ei++)
        {
            for (int r = 0; r != m_varNum; ++r)
            {
                for (int gp = 0; gp != m_gpNum; ++gp)
                {
                    m_gridFlux[ei][m_startElemY - 1].topFlux[r][gp] = m_gridFlux[ei][m_startElemY].bottomFlux[r][gp]; // bottom
                    m_gridFlux[ei][m_endElemY].bottomFlux[r][gp] = m_gridFlux[ei][m_endElemY - 1].topFlux[r][gp];     // top
                }
            }

            for (int gp = 0; gp != m_gpNum; ++gp)
            {
                m_gridFlux[ei][m_startElemY - 1].topFlux[2][gp] *= -1; // bottom: flip ρv
                m_gridFlux[ei][m_endElemY].bottomFlux[2][gp] *= -1;    // top: flip ρv
            }
        }

        // X 方向
        // left
        if (m_rank == 0)
        {
            for (int ej = m_startElemY; ej != m_endElemY; ej++)
            {
                for (int r = 0; r != m_varNum; ++r)
                {
                    for (int gp = 0; gp != m_gpNum; ++gp)
                    {
                        m_gridFlux[m_startElemX - 1][ej].rightFlux[r][gp] = m_gridFlux[m_startElemX][ej].leftFlux[r][gp]; // left
                    }
                }

                for (int gp = 0; gp != m_gpNum; ++gp)
                {
                    m_gridFlux[m_startElemX - 1][ej].rightFlux[1][gp] *= -1; // flip ρu
                }
            }
        }

        // right
        if (m_rank == m_size - 1)
        {
            for (int ej = m_startElemY; ej != m_endElemY; ej++)
            {
                for (int r = 0; r != m_varNum; ++r)
                {
                    for (int gp = 0; gp != m_gpNum; ++gp)
                    {
                        m_gridFlux[m_endElemX][ej].leftFlux[r][gp] = m_gridFlux[m_endElemX - 1][ej].rightFlux[r][gp]; // right
                    }
                }

                for (int gp = 0; gp != m_gpNum; ++gp)
                {
                    m_gridFlux[m_endElemX][ej].leftFlux[1][gp] *= -1; // flip ρu
                }
            }
        }

        break;
    default:
        std::cerr << "Error: Unknown boundary condition type in setBoundaryGPs1D()" << std::endl;
        MPI_Abort(MPI_COMM_WORLD, -1);
    }
}

void CWENOFV::exchangeGhostCellsGridFlux()
{
    m_MPITimer.start();
    // 沿X方向与相邻进程交换ghost单元的GridFlux数据
    MPI_Barrier(MPI_COMM_WORLD);

    const int MLENGTH = m_varNum * m_ghostCellNum * m_elemNumY * 4 * m_gpNum; // 4个方向的flux
    std::vector<double> sendBufLeft(MLENGTH), sendBufRight(MLENGTH);
    std::vector<double> recvBufLeft(MLENGTH), recvBufRight(MLENGTH);

    // Fill sendBufLeft - 发送左边界GridFlux数据给左邻居
    int index = 0;
    for (int i = 0; i < m_ghostCellNum; ++i)
    {
        int ei = m_ghostCellNum + i; // 实际计算域的最左边单元
        for (int ej = 0; ej < m_elemNumY; ++ej)
        {
            for (int r = 0; r < m_varNum; ++r)
            {
                for (int gp = 0; gp < m_gpNum; ++gp)
                {
                    sendBufLeft[index++] = m_gridFlux[ei][ej + m_ghostCellNum].bottomFlux[r][gp];
                    sendBufLeft[index++] = m_gridFlux[ei][ej + m_ghostCellNum].topFlux[r][gp];
                    sendBufLeft[index++] = m_gridFlux[ei][ej + m_ghostCellNum].leftFlux[r][gp];
                    sendBufLeft[index++] = m_gridFlux[ei][ej + m_ghostCellNum].rightFlux[r][gp];
                }
            }
        }
    }

    // Fill sendBufRight - 发送右边界GridFlux数据给右邻居
    index = 0;
    for (int i = 0; i < m_ghostCellNum; ++i)
    {
        int ei = m_elemNumX + m_ghostCellNum - m_ghostCellNum + i; // 实际计算域的最右边单元
        for (int ej = 0; ej < m_elemNumY; ++ej)
        {
            for (int r = 0; r < m_varNum; ++r)
            {
                for (int gp = 0; gp < m_gpNum; ++gp)
                {
                    sendBufRight[index++] = m_gridFlux[ei][ej + m_ghostCellNum].bottomFlux[r][gp];
                    sendBufRight[index++] = m_gridFlux[ei][ej + m_ghostCellNum].topFlux[r][gp];
                    sendBufRight[index++] = m_gridFlux[ei][ej + m_ghostCellNum].leftFlux[r][gp];
                    sendBufRight[index++] = m_gridFlux[ei][ej + m_ghostCellNum].rightFlux[r][gp];
                }
            }
        }
    }

    MPI_Request requests[4];
    MPI_Status statuses[4];

    // Define neighbors - 周期性边界条件
    const int leftRank = (m_rank == 0) ? m_size - 1 : m_rank - 1;
    const int rightRank = (m_rank == m_size - 1) ? 0 : m_rank + 1;

    // Post receives
    MPI_Irecv(recvBufLeft.data(), MLENGTH, MPI_DOUBLE, leftRank, 1, MPI_COMM_WORLD, &requests[0]);
    MPI_Irecv(recvBufRight.data(), MLENGTH, MPI_DOUBLE, rightRank, 2, MPI_COMM_WORLD, &requests[1]);

    // Send buffers
    MPI_Isend(sendBufRight.data(), MLENGTH, MPI_DOUBLE, rightRank, 1, MPI_COMM_WORLD, &requests[2]);
    MPI_Isend(sendBufLeft.data(), MLENGTH, MPI_DOUBLE, leftRank, 2, MPI_COMM_WORLD, &requests[3]);

    // Wait for completion
    MPI_Waitall(4, requests, statuses);

    // Unpack recvBufLeft into m_gridFlux[ei < m_ghostCellNum] (左侧ghost cells)
    index = 0;
    for (int i = 0; i < m_ghostCellNum; ++i)
    {
        int ei = i; // 左侧ghost单元位置
        for (int ej = 0; ej < m_elemNumY; ++ej)
        {
            for (int r = 0; r < m_varNum; ++r)
            {
                for (int gp = 0; gp < m_gpNum; ++gp)
                {
                    m_gridFlux[ei][ej + m_ghostCellNum].bottomFlux[r][gp] = recvBufLeft[index++];
                    m_gridFlux[ei][ej + m_ghostCellNum].topFlux[r][gp] = recvBufLeft[index++];
                    m_gridFlux[ei][ej + m_ghostCellNum].leftFlux[r][gp] = recvBufLeft[index++];
                    m_gridFlux[ei][ej + m_ghostCellNum].rightFlux[r][gp] = recvBufLeft[index++];
                }
            }
        }
    }

    // Unpack recvBufRight into m_gridFlux[ei >= m_elemNumX + m_ghostCellNum] (右侧ghost cells)
    index = 0;
    for (int i = 0; i < m_ghostCellNum; ++i)
    {
        int ei = m_elemNumX + m_ghostCellNum + i; // 右侧ghost单元位置
        for (int ej = 0; ej < m_elemNumY; ++ej)
        {
            for (int r = 0; r < m_varNum; ++r)
            {
                for (int gp = 0; gp < m_gpNum; ++gp)
                {
                    m_gridFlux[ei][ej + m_ghostCellNum].bottomFlux[r][gp] = recvBufRight[index++];
                    m_gridFlux[ei][ej + m_ghostCellNum].topFlux[r][gp] = recvBufRight[index++];
                    m_gridFlux[ei][ej + m_ghostCellNum].leftFlux[r][gp] = recvBufRight[index++];
                    m_gridFlux[ei][ej + m_ghostCellNum].rightFlux[r][gp] = recvBufRight[index++];
                }
            }
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    m_MPITimer.pause();
}

void CWENOFV::assembleBoundaryFaceTerm(void)
{
    double gWeightX, gWeightY;

    Array1D<double> flux_right(m_varNum);
    Array1D<double> flux_top(m_varNum);

    Array1D<double> u_right_minus(m_varNum);
    Array1D<double> u_right_plus(m_varNum);
    Array1D<double> u_top_minus(m_varNum);
    Array1D<double> u_top_plus(m_varNum);

    m_mainTimer.pause();
    // getWorldGridFlux();
    // worldToProcGridFlux();

    exchangeGhostCellsGridFlux();
    setBoundaryGPs1D();

    // getFlux_WENOEXPandTHINCzhiMPI(m_gridFlux);

    m_mainTimer.start();

    // 创建通量缓存
    std::vector<std::vector<std::vector<Array1D<double>>>> flux_right_all(
        m_endElemX - m_startElemX + 1,
        std::vector<std::vector<Array1D<double>>>(m_endElemY - m_startElemY,
                                                  std::vector<Array1D<double>>(m_gpNum, Array1D<double>(m_varNum))));

    std::vector<std::vector<std::vector<Array1D<double>>>> flux_top_all(
        m_endElemX - m_startElemX,
        std::vector<std::vector<Array1D<double>>>(m_endElemY - m_startElemY + 1,
                                                  std::vector<Array1D<double>>(m_gpNum, Array1D<double>(m_varNum))));

    m_riemannTimer.start();
    // === 第一步：计算所有边上的黎曼通量 ===
    // x-direction
    for (int ei = m_startElemX - 1; ei != m_endElemX; ei++)
    {
        for (int ej = m_startElemY; ej != m_endElemY; ej++)
        {
            for (int gp = 0; gp != m_gpNum; gp++)
            {
                for (int r = 0; r != m_varNum; r++)
                {
                    u_right_minus[r] = m_gridFlux[ei][ej].rightFlux[r][gp];
                    u_right_plus[r] = m_gridFlux[ei + 1][ej].leftFlux[r][gp];
                }

                equation->getRiemannFlux(u_right_minus, u_right_plus, flux_right, 1, 0, m_riemannFluxType);

                // 存储通量
                flux_right_all[ei - (m_startElemX - 1)][ej - m_startElemY][gp] = flux_right;
            }
        }
    }

    // y-direction
    for (int ei = m_startElemX; ei != m_endElemX; ei++)
    {
        for (int ej = m_startElemY - 1; ej != m_endElemY; ej++)
        {
            for (int gp = 0; gp != m_gpNum; gp++)
            {
                for (int r = 0; r != m_varNum; r++)
                {
                    u_top_minus[r] = m_gridFlux[ei][ej].topFlux[r][gp];
                    u_top_plus[r] = m_gridFlux[ei][ej + 1].bottomFlux[r][gp];
                }

                equation->getRiemannFlux(u_top_minus, u_top_plus, flux_top, 0, 1, m_riemannFluxType);

                // 存储通量
                flux_top_all[ei - m_startElemX][ej - (m_startElemY - 1)][gp] = flux_top;
            }
        }
    }
    m_riemannTimer.pause();

    m_FVTimer.start();

    // 在 flux_right_all/flux_top_all 之后增加
    // x 方向每条边上的平均通量
    std::vector<std::vector<Array1D<double>>> flux_right_avg(
        m_endElemX - m_startElemX + 1,
        std::vector<Array1D<double>>(m_endElemY - m_startElemY, Array1D<double>(m_varNum)));

    // y 方向每条边上的平均通量
    std::vector<std::vector<Array1D<double>>> flux_top_avg(
        m_endElemX - m_startElemX,
        std::vector<Array1D<double>>(m_endElemY - m_startElemY + 1, Array1D<double>(m_varNum)));

    // === 第二步：统一更新 RHS ===
    // x-direction 平均值存储
    for (int ei = m_startElemX - 1; ei != m_endElemX; ei++)
    {
        for (int ej = m_startElemY; ej != m_endElemY; ej++)
        {
            // 计算每条边（ei,ej）上各物理量的平均通量
            for (int r = 0; r < m_varNum; r++)
            {
                double ave = 0.0;
                for (int gp = 0; gp != m_gpNum; gp++)
                {
                    gWeightY = m_gweights_ref[gp] * m_grids[ei][ej].m_yDistance / 2.0;
                    ave += flux_right_all[ei - (m_startElemX - 1)][ej - m_startElemY][gp][r] * gWeightY;
                }
                // 存储平均值
                flux_right_avg[ei - (m_startElemX - 1)][ej - m_startElemY][r] = ave;
            }
        }
    }

    // y-direction 平均值存储
    for (int ei = m_startElemX; ei != m_endElemX; ei++)
    {
        for (int ej = m_startElemY - 1; ej != m_endElemY; ej++)
        {
            for (int r = 0; r < m_varNum; r++)
            {
                double ave = 0.0;
                for (int gp = 0; gp != m_gpNum; gp++)
                {
                    gWeightX = m_gweights_ref[gp] * m_grids[ei][ej].m_xDistance / 2.0;
                    ave += flux_top_all[ei - m_startElemX][ej - (m_startElemY - 1)][gp][r] * gWeightX;
                }
                flux_top_avg[ei - m_startElemX][ej - (m_startElemY - 1)][r] = ave;
            }
        }
    }

    // x-direction 更新 RHS
    for (int ei = m_startElemX - 1; ei != m_endElemX; ei++)
    {
        for (int ej = m_startElemY; ej != m_endElemY; ej++)
        {
            for (int r = 0; r < m_varNum; r++)
            {
                double ave = flux_right_avg[ei - (m_startElemX - 1)][ej - m_startElemY][r];
                m_rhs[ei][ej].vector[r] += -ave / m_grids[ei][ej].m_xDistance / m_grids[ei][ej].m_yDistance;
                m_rhs[ei + 1][ej].vector[r] += ave / m_grids[ei][ej].m_xDistance / m_grids[ei][ej].m_yDistance;
            }
        }
    }

    // y-direction 更新 RHS
    for (int ei = m_startElemX; ei != m_endElemX; ei++)
    {
        for (int ej = m_startElemY - 1; ej != m_endElemY; ej++)
        {
            for (int r = 0; r < m_varNum; r++)
            {
                double ave = flux_top_avg[ei - m_startElemX][ej - (m_startElemY - 1)][r];
                m_rhs[ei][ej].vector[r] -= ave / m_grids[ei][ej].m_xDistance / m_grids[ei][ej].m_yDistance;
                m_rhs[ei][ej + 1].vector[r] += ave / m_grids[ei][ej].m_xDistance / m_grids[ei][ej + 1].m_yDistance;
            }
        }
    }
    m_FVTimer.pause();
}

void CWENOFV::assembleSourceTerm(void)
{
    switch (m_testcase)
    {
    case RTI:
    {
        const double g_g0 = 1.0;
        for (int ei = m_startElemX; ei != m_endElemX; ei++)
        {
            for (int ej = m_startElemY; ej != m_endElemY; ej++)
            {
                m_rhs[ei][ej].vector[2] += m_Uh[ei][ej].vector[0] * g_g0; // y-momentum: ρ·g
                m_rhs[ei][ej].vector[3] += m_Uh[ei][ej].vector[2] * g_g0; // energy: ρv·g
            }
        }
        break;
    }
    default:
        break;
    }
}
double CWENOFV::useWENO(double uavemmm, double uavemm, double uavem, double uave, double uavep, double uavepp, double uaveppp, int gp, double &pr)
{
    double u_hat(0);
    switch (m_scheme)
    {
    case WENO: // 0
        u_hat = WENO5threconstruction(uavemm, uavem, uave, uavep, uavepp, gp);
        break;
    case WENOZ: // 1
        u_hat = WENO5Zthreconstruction(uavemm, uavem, uave, uavep, uavepp, gp);
        break;
    case WENOEXP: // 2
        u_hat = wenoExpthreconstruction(uavemmm, uavemm, uavem, uave, uavep, uavepp, uaveppp, gp, m_deltaX);
        break;
    // case WENO3POL: // 3
    //     u_hat = wenoPol3threconstruction(uavemmm, uavemm, uavem, uave, uavep, uavepp, uaveppp, gp);
    //     break;
    // case WENO3TANH: // 4
    //     u_hat = wenoExp3threconstruction(uavemmm, uavemm, uavem, uave, uavep, uavepp, uaveppp, gp);
    //     break;
    case WENO5EXPADAP: // 5
        u_hat = wenoExp5Adap1(uavemmm, uavemm, uavem, uave, uavep, uavepp, uaveppp, gp, m_deltaX, pr);
        break;
    default:
        std::cerr << "the scheme is not supported" << std::endl;
        break;
    }

    return u_hat;
}

void CWENOFV::useBoundPreservingLimiter(void)
{
    double theta(1.0);

    // loop over each cell
    for (int ei = m_startElemX; ei != m_endElemX; ei++)
    {
        for (int ej = m_startElemY; ej != m_endElemY; ej++)
        {
            // positivity-preserving limiting for partial density
            theta = getPositivityPreservingTheta(ei, ej);
            if (theta < 1 - 1e-8)
                m_totalTheta[ei][ej] = 1;
            else
                m_totalTheta[ei][ej] = 0;

            if (theta >= 0.0 && theta <= 1.0)
            {
                // if (theta < 1.0)
                //     std::cout << "111" << std::endl;

                for (int r = 0; r != m_varNum; ++r)
                {
                    for (int gp = 0; gp != m_gpNum; ++gp)
                    {
                        m_gridFlux[ei][ej].rightFlux[r][gp] = theta * (m_gridFlux[ei][ej].rightFlux[r][gp] - m_Uh[ei][ej].vector[r]) + m_Uh[ei][ej].vector[r];
                        m_gridFlux[ei][ej].leftFlux[r][gp] = theta * (m_gridFlux[ei][ej].leftFlux[r][gp] - m_Uh[ei][ej].vector[r]) + m_Uh[ei][ej].vector[r];
                        m_gridFlux[ei][ej].topFlux[r][gp] = theta * (m_gridFlux[ei][ej].topFlux[r][gp] - m_Uh[ei][ej].vector[r]) + m_Uh[ei][ej].vector[r];
                        m_gridFlux[ei][ej].bottomFlux[r][gp] = theta * (m_gridFlux[ei][ej].bottomFlux[r][gp] - m_Uh[ei][ej].vector[r]) + m_Uh[ei][ej].vector[r];
                    }
                }
            }
            else
            {
                std::cout << "Error: illegal theta in PP limiting..." << std::endl;
                std::cout << "Theta=" << theta << std::endl;
                std::cin.get();
            }
        }
    }
}
double CWENOFV::getPositivityPreservingTheta(int ei, int ej)
{
    //////////////////////////////////////////////////////////////////
    /////// warning: only for two-phase three equation model. ///////
    //////////////////////////////////////////////////////////////////

    // Positivity-preserving limiter for partial density
    double zkrhok_mloc(0);
    const double zeps = 1e-13;
    const double omega1 = 0.1;
    // const double omega1 = 0.2;
    const double omegaR = 1.0 - 2 * omega1;

    Array1D<double> loc_Uh(m_varNum);
    for (int r = 0; r != m_varNum; r++)
        loc_Uh[r] = m_Uh[ei][ej].vector[r];

    Array1D<double> thetazkrhok(2);
    const double a1 = equation->getMaxEigenValue(loc_Uh, 1, 0);
    const double a2 = equation->getMaxEigenValue(loc_Uh, 0, 1);
    const double mu1 = (a1 / m_deltaX) / (a1 / m_deltaX + a2 / m_deltaY);
    const double mu2 = (a2 / m_deltaY) / (a1 / m_deltaX + a2 / m_deltaY);

    double zkrhokRomaining(0);
    double uave;
    double eps;

    // use positivity-preserving limiter for density
    for (int r = 0; r != 1; r++)
    {
        thetazkrhok[r] = 1.0;

        uave = loc_Uh[r];
        // find loc minimum of rho1z1

        eps = min(zeps, uave);

        // getPR
        zkrhokRomaining = uave;
        for (int gp = 0; gp != m_gpNum; gp++)
        {
            zkrhokRomaining -= omega1 * m_gweights_ref[gp] / 2 * mu2 * m_gridFlux[ei][ej].bottomFlux[r][gp];
            zkrhokRomaining -= omega1 * m_gweights_ref[gp] / 2 * mu2 * m_gridFlux[ei][ej].topFlux[r][gp];
            zkrhokRomaining -= omega1 * m_gweights_ref[gp] / 2 * mu1 * m_gridFlux[ei][ej].leftFlux[r][gp];
            zkrhokRomaining -= omega1 * m_gweights_ref[gp] / 2 * mu1 * m_gridFlux[ei][ej].rightFlux[r][gp];
        }
        zkrhokRomaining /= omegaR;

        // get loc min
        zkrhok_mloc = zkrhokRomaining;
        for (int gp = 0; gp != m_gpNum; gp++)
        {
            zkrhok_mloc = sc_math::Min(zkrhok_mloc, m_gridFlux[ei][ej].bottomFlux[r][gp]);
            zkrhok_mloc = sc_math::Min(zkrhok_mloc, m_gridFlux[ei][ej].topFlux[r][gp]);
            zkrhok_mloc = sc_math::Min(zkrhok_mloc, m_gridFlux[ei][ej].leftFlux[r][gp]);
            zkrhok_mloc = sc_math::Min(zkrhok_mloc, m_gridFlux[ei][ej].rightFlux[r][gp]);
        }

        // find scalling factor for zk_rhok
        thetazkrhok[r] = sc_math::Min(fabs((uave - eps) / (uave - zkrhok_mloc)), thetazkrhok[r]);
    }

    return thetazkrhok[0];
}

void CWENOFV::useFVLimiter()
{
    bool isLimiter = false;
    for (int ei = m_startElemX; ei != m_endElemX; ei++)
    {
        for (int ej = m_startElemY; ej != m_endElemY; ej++)
        {
            for (int gp = 0; gp != m_gpNum; gp++)
            {
                // rightFlux
                isLimiter = false;
                for (int r = 0; r != 1; r++)
                    if (fabs(m_gridFlux[ei][ej].rightFlux[r][gp] - m_Uh[ei][ej].vector[r]) > 0.9 * m_Uh[ei][ej].vector[r])
                        isLimiter = true;
                // if (isLimiter)
                //     for (int r = 0; r != m_varNum; r++)
                //         m_gridFlux[ei][ej].rightFlux[r][gp] = m_Uh[ei][ej].vector[r];
                if (isLimiter)
                {
                    // debug output
                    for (int r = 0; r != m_varNum; r++)
                        std::cout << scientific << "rightFlux: " << m_gridFlux[ei][ej].rightFlux[r][gp] << " Uh: " << m_Uh[ei][ej].vector[r] << std::endl;

                    std::cin.get();
                }

                // leftFlux
                isLimiter = false;
                for (int r = 0; r != 1; r++)
                    if (fabs(m_gridFlux[ei][ej].leftFlux[r][gp] - m_Uh[ei][ej].vector[r]) > 0.9 * m_Uh[ei][ej].vector[r])
                        isLimiter = true;
                if (isLimiter)
                    for (int r = 0; r != m_varNum; r++)
                        m_gridFlux[ei][ej].leftFlux[r][gp] = m_Uh[ei][ej].vector[r];

                // topFlux
                isLimiter = false;
                for (int r = 0; r != 1; r++)
                    if (fabs(m_gridFlux[ei][ej].topFlux[r][gp] - m_Uh[ei][ej].vector[r]) > 0.9 * m_Uh[ei][ej].vector[r])
                        isLimiter = true;
                if (isLimiter)
                    for (int r = 0; r != m_varNum; r++)
                        m_gridFlux[ei][ej].topFlux[r][gp] = m_Uh[ei][ej].vector[r];

                // bottomFlux
                isLimiter = false;
                for (int r = 0; r != 1; r++)
                    if (fabs(m_gridFlux[ei][ej].bottomFlux[r][gp] - m_Uh[ei][ej].vector[r]) > 0.9 * m_Uh[ei][ej].vector[r])
                        isLimiter = true;
                if (isLimiter)
                    for (int r = 0; r != m_varNum; r++)
                        m_gridFlux[ei][ej].bottomFlux[r][gp] = m_Uh[ei][ej].vector[r];
                isLimiter = false;
            }
        }
    }
}
void CWENOFV::getWorldUh()
{
    m_MPITimer.start();
    MPI_Barrier(MPI_COMM_WORLD);
    if (m_rank == 0)
    {
        // Receive data from other processes
        for (int src_rank = 1; src_rank < m_size; ++src_rank)
        {
            MPI_Status status;
            std::vector<double> recvBuffer(m_elemNumX * m_elemNumY * m_varNum);
            MPI_Recv(recvBuffer.data(), m_elemNumX * m_elemNumY * m_varNum, MPI_DOUBLE, src_rank, 0, MPI_COMM_WORLD, &status);

            // Calculate the position of the data in worldUh
            const int offsetX = src_rank % m_numProcessorsX * m_elemNumX;

            // Store the received data in worldUh
            for (int ei = 0; ei < m_elemNumX; ++ei)
            {
                for (int ej = 0; ej < m_elemNumY; ++ej)
                {
                    for (int r = 0; r < m_varNum; ++r)
                    {
                        int index = (ei * m_elemNumY * m_varNum) + (ej * m_varNum) + r;
                        m_worldUh[ei + offsetX + m_ghostCellNum][ej + m_ghostCellNum].vector[r] = recvBuffer[index];
                    }
                }
            }
        }

        // Handle data for rank 0 itself
        for (int ei = 0; ei != m_elemNumX; ei++)
            for (int ej = 0; ej != m_elemNumY; ej++)
                for (int r = 0; r != m_varNum; r++)
                    m_worldUh[ei + m_ghostCellNum][ej + m_ghostCellNum].vector[r] = m_Uh[ei + m_ghostCellNum][ej + m_ghostCellNum].vector[r];
    }
    else
    {
        // Serialize m_Uh data into a 1D array
        std::vector<double> sendBuffer(m_elemNumX * m_elemNumY * m_varNum);
        for (int ei = 0; ei < m_elemNumX; ++ei)
        {
            for (int ej = 0; ej < m_elemNumY; ++ej)
            {
                for (int r = 0; r < m_varNum; ++r)
                {
                    int index = (ei * m_elemNumY * m_varNum) + (ej * m_varNum) + r;
                    sendBuffer[index] = m_Uh[ei + m_ghostCellNum][ej + m_ghostCellNum].vector[r];
                }
            }
        }

        // Send data to rank 0
        MPI_Send(sendBuffer.data(), m_elemNumX * m_elemNumY * m_varNum, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
    }

    // setBoundaryAverages();
    m_MPITimer.pause();
}

void CWENOFV::exchangeGhostCellsValue(void)
{
    m_MPITimer.start();
    // 沿X方向与相邻进程交换ghost单元数据，用于后续WENO计算
    MPI_Barrier(MPI_COMM_WORLD);

    const int MLENGTH = m_varNum * m_ghostCellNum * m_elemNumY;
    std::vector<double> sendBufLeft(MLENGTH), sendBufRight(MLENGTH);
    std::vector<double> recvBufLeft(MLENGTH), recvBufRight(MLENGTH);

    // Fill sendBufLeft - 发送左边界数据给左邻居
    int index = 0;
    for (int i = 0; i < m_ghostCellNum; ++i)
    {
        int ei = m_ghostCellNum + i; // 实际计算域的最左边ghost单元数
        for (int ej = 0; ej < m_elemNumY; ++ej)
            for (int r = 0; r < m_varNum; ++r)
                sendBufLeft[index++] = m_Uh[ei][ej + m_ghostCellNum].vector[r];
    }

    // Fill sendBufRight - 发送右边界数据给右邻居
    index = 0;
    for (int i = 0; i < m_ghostCellNum; ++i)
    {
        int ei = m_elemNumX + m_ghostCellNum - m_ghostCellNum + i; // 实际计算域的最右边ghost单元数
        for (int ej = 0; ej < m_elemNumY; ++ej)
            for (int r = 0; r < m_varNum; ++r)
                sendBufRight[index++] = m_Uh[ei][ej + m_ghostCellNum].vector[r];
    }

    MPI_Request requests[4];
    MPI_Status statuses[4];

    // Define neighbors - 周期性边界条件
    const int leftRank = (m_rank == 0) ? m_size - 1 : m_rank - 1;
    const int rightRank = (m_rank == m_size - 1) ? 0 : m_rank + 1;

    // Post receives
    MPI_Irecv(recvBufLeft.data(), MLENGTH, MPI_DOUBLE, leftRank, 1, MPI_COMM_WORLD, &requests[0]);
    MPI_Irecv(recvBufRight.data(), MLENGTH, MPI_DOUBLE, rightRank, 2, MPI_COMM_WORLD, &requests[1]);

    // Send buffers
    MPI_Isend(sendBufRight.data(), MLENGTH, MPI_DOUBLE, rightRank, 1, MPI_COMM_WORLD, &requests[2]);
    MPI_Isend(sendBufLeft.data(), MLENGTH, MPI_DOUBLE, leftRank, 2, MPI_COMM_WORLD, &requests[3]);

    // Wait for completion
    MPI_Waitall(4, requests, statuses);

    // Unpack recvBufLeft into m_Uh[ei < m_ghostCellNum] (左侧ghost cells)
    index = 0;
    for (int i = 0; i < m_ghostCellNum; ++i)
    {
        int ei = i; // 左侧ghost单元位置
        for (int ej = 0; ej < m_elemNumY; ++ej)
            for (int r = 0; r < m_varNum; ++r)
                m_Uh[ei][ej + m_ghostCellNum].vector[r] = recvBufLeft[index++];
    }

    // Unpack recvBufRight into m_Uh[ei >= m_elemNumX + m_ghostCellNum] (右侧ghost cells)
    index = 0;
    for (int i = 0; i < m_ghostCellNum; ++i)
    {
        int ei = m_elemNumX + m_ghostCellNum + i; // 右侧ghost单元位置
        for (int ej = 0; ej < m_elemNumY; ++ej)
            for (int r = 0; r < m_varNum; ++r)
                m_Uh[ei][ej + m_ghostCellNum].vector[r] = recvBufRight[index++];
    }

    MPI_Barrier(MPI_COMM_WORLD);

    setBoundaryAverages2();

    m_MPITimer.pause();
}
void CWENOFV::setBoundaryAverages2(void)
{
    MPI_Barrier(MPI_COMM_WORLD);

    // set the value of ghost cells by using boundary condition
    switch (equation->boundaryCondition)
    {
    case PERIOD: // Periodic boundary
        // bottom and top
        for (int ei = 0; ei != m_totalElemNumX; ei++)
        {
            for (int e = 0; e != m_ghostCellNum; ++e)
            {
                int e1 = e + 1;
                for (int r = 0; r != m_varNum; ++r)
                {
                    m_Uh[ei][m_worldStartElemY - e1].vector[r] = m_Uh[ei][m_worldEndElemY - e1].vector[r];
                    m_Uh[ei][m_worldEndElemY + e].vector[r] = m_Uh[ei][m_worldStartElemY + e].vector[r];
                }
            }
        }

        // left and right
        // 这一部分已经在 exchangeGhostCellsValue() 完成了

        break;

    case NEUMANN:
        // bottom and top
        for (int ei = 0; ei != m_totalElemNumX; ei++)
        {
            for (int e = 0; e != m_ghostCellNum; ++e)
            {
                int e1 = e + 1;
                for (int r = 0; r != m_varNum; ++r)
                {
                    m_Uh[ei][m_startElemY - e1].vector[r] = m_Uh[ei][m_startElemY].vector[r]; // bottom
                    m_Uh[ei][m_endElemY + e].vector[r] = m_Uh[ei][m_endElemY - 1].vector[r];  // top
                }

                m_Uh[ei][m_startElemY - e1].vector[2] *= -1; // bottom: flip ρv
                m_Uh[ei][m_endElemY + e].vector[2] *= -1;    // top: flip ρv
            }
        }

        // left
        if (m_rank == 0)
        {
            for (int ej = 0; ej != m_elemNumY + 2 * m_ghostCellNum; ej++)
            {
                for (int e = 0; e != m_ghostCellNum; ++e)
                {
                    int e1 = e + 1;
                    for (int r = 0; r != m_varNum; ++r)
                    {
                        m_Uh[m_startElemX - e1][ej].vector[r] = m_Uh[m_startElemX][ej].vector[r];
                    }

                    m_Uh[m_startElemX - e1][ej].vector[1] *= -1; // left: flip ρu
                }
            }
        }
        // right
        if (m_rank == m_size - 1)
        {
            for (int ej = 0; ej != m_elemNumY + 2 * m_ghostCellNum; ej++)
            {
                for (int e = 0; e != m_ghostCellNum; ++e)
                {
                    // int e1 = e + 1;
                    for (int r = 0; r != m_varNum; ++r)
                    {
                        m_Uh[m_endElemX + e][ej].vector[r] = m_Uh[m_endElemX - 1][ej].vector[r];
                    }

                    m_Uh[m_endElemX + e][ej].vector[1] *= -1; // right: flip ρu
                }
            }
        }
        break;
    default:
        std::cout << "Error: Test case is not supported when set boundary..." << std::endl;
        std::cout << "File: " << __FILE__ << ", Line: " << __LINE__ << std::endl;
        std::cin.get();
        exit(1);
        break;
    }
    MPI_Barrier(MPI_COMM_WORLD);
}

void CWENOFV::getWorldTheta(void)
{
    MPI_Barrier(MPI_COMM_WORLD);
    if (m_rank == 0)
    {
        // Receive data from other processes
        for (int src_rank = 1; src_rank < m_size; ++src_rank)
        {
            MPI_Status status;
            std::vector<double> recvBuffer(m_elemNumX * m_elemNumY);
            MPI_Recv(recvBuffer.data(), m_elemNumX * m_elemNumY, MPI_DOUBLE, src_rank, 0, MPI_COMM_WORLD, &status);

            // Calculate the position of the data in worldUh
            const int offsetX = src_rank % m_numProcessorsX * m_elemNumX;
            const int offsetY = src_rank / m_numProcessorsX * m_elemNumY;

            // Store the received data in worldUh
            for (int ei = 0; ei < m_elemNumX; ++ei)
            {
                for (int ej = 0; ej < m_elemNumY; ++ej)
                {
                    int index = (ei * m_elemNumY) + ej;
                    m_worldTotalTheta[ei + offsetX + m_ghostCellNum][ej + offsetY + m_ghostCellNum] = recvBuffer[index];
                }
            }
        }

        // Handle data for rank 0 itself
        for (int ei = 0; ei != m_elemNumX; ei++)
            for (int ej = 0; ej != m_elemNumY; ej++)
                m_worldTotalTheta[ei + m_ghostCellNum][ej + m_ghostCellNum] = m_totalTheta[ei + m_ghostCellNum][ej + m_ghostCellNum];
    }
    else
    {
        // Serialize m_Uh data into a 1D array
        std::vector<double> sendBuffer(m_elemNumX * m_elemNumY);
        for (int ei = 0; ei < m_elemNumX; ++ei)
        {
            for (int ej = 0; ej < m_elemNumY; ++ej)
            {
                int index = (ei * m_elemNumY) + ej;
                sendBuffer[index] = m_totalTheta[ei + m_ghostCellNum][ej + m_ghostCellNum];
            }
        }

        // Send data to rank 0
        MPI_Send(sendBuffer.data(), m_elemNumX * m_elemNumY, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
    }
    MPI_Barrier(MPI_COMM_WORLD);
}
void CWENOFV::getWorld2DMatrix(const Array2D<double> &localMatrix, Array2D<double> &worldMatrix)
{
    MPI_Barrier(MPI_COMM_WORLD);
    if (m_rank == 0)
    {
        // Receive data from other processes
        for (int src_rank = 1; src_rank < m_size; ++src_rank)
        {
            MPI_Status status;
            std::vector<double> recvBuffer(m_elemNumX * m_elemNumY);
            MPI_Recv(recvBuffer.data(), m_elemNumX * m_elemNumY, MPI_DOUBLE, src_rank, 0, MPI_COMM_WORLD, &status);

            // Calculate the position of the data in worldUh
            const int offsetX = src_rank % m_numProcessorsX * m_elemNumX;
            const int offsetY = src_rank / m_numProcessorsX * m_elemNumY;

            // Store the received data in worldUh
            for (int ei = 0; ei < m_elemNumX; ++ei)
            {
                for (int ej = 0; ej < m_elemNumY; ++ej)
                {
                    int index = (ei * m_elemNumY) + ej;
                    worldMatrix[ei + offsetX + m_ghostCellNum][ej + offsetY + m_ghostCellNum] = recvBuffer[index];
                }
            }
        }

        // Handle data for rank 0 itself
        for (int ei = 0; ei != m_elemNumX; ei++)
            for (int ej = 0; ej != m_elemNumY; ej++)
                worldMatrix[ei + m_ghostCellNum][ej + m_ghostCellNum] = localMatrix[ei + m_ghostCellNum][ej + m_ghostCellNum];
    }
    else
    {
        // Serialize m_Uh data into a 1D array
        std::vector<double> sendBuffer(m_elemNumX * m_elemNumY);
        for (int ei = 0; ei < m_elemNumX; ++ei)
        {
            for (int ej = 0; ej < m_elemNumY; ++ej)
            {
                int index = (ei * m_elemNumY) + ej;
                sendBuffer[index] = localMatrix[ei + m_ghostCellNum][ej + m_ghostCellNum];
            }
        }

        // Send data to rank 0
        MPI_Send(sendBuffer.data(), m_elemNumX * m_elemNumY, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
    }
    MPI_Barrier(MPI_COMM_WORLD);
}
void CWENOFV::getWorldDeltaT(void)
{
    MPI_Barrier(MPI_COMM_WORLD);
    if (m_rank == 0)
    {
        // Receive data from other processes
        for (int src_rank = 1; src_rank < m_size; ++src_rank)
        {
            MPI_Status status;
            std::vector<double> recvBuffer(m_elemNumX * m_elemNumY);
            MPI_Recv(recvBuffer.data(), m_elemNumX * m_elemNumY, MPI_DOUBLE, src_rank, 0, MPI_COMM_WORLD, &status);

            // Calculate the position of the data in worldUh
            const int offsetX = src_rank % m_numProcessorsX * m_elemNumX;
            const int offsetY = src_rank / m_numProcessorsX * m_elemNumY;

            // Store the received data in worldUh
            for (int ei = 0; ei < m_elemNumX; ++ei)
            {
                for (int ej = 0; ej < m_elemNumY; ++ej)
                {
                    int index = (ei * m_elemNumY) + ej;
                    m_worldTotalDeltaT[ei + offsetX + m_ghostCellNum][ej + offsetY + m_ghostCellNum] = recvBuffer[index];
                }
            }
        }

        // Handle data for rank 0 itself
        for (int ei = 0; ei != m_elemNumX; ei++)
            for (int ej = 0; ej != m_elemNumY; ej++)
                m_worldTotalDeltaT[ei + m_ghostCellNum][ej + m_ghostCellNum] = m_totalDeltaT[ei + m_ghostCellNum][ej + m_ghostCellNum];
    }
    else
    {
        // Serialize data into a 1D array
        std::vector<double> sendBuffer(m_elemNumX * m_elemNumY);
        for (int ei = 0; ei < m_elemNumX; ++ei)
        {
            for (int ej = 0; ej < m_elemNumY; ++ej)
            {
                int index = (ei * m_elemNumY) + ej;
                sendBuffer[index] = m_totalDeltaT[ei + m_ghostCellNum][ej + m_ghostCellNum];
            }
        }

        // Send data to rank 0
        MPI_Send(sendBuffer.data(), m_elemNumX * m_elemNumY, MPI_DOUBLE, 0, 0, MPI_COMM_WORLD);
    }
}

void CWENOFV::outputResults(int count, double now, std::string specialCase)
{
    MPI_Barrier(MPI_COMM_WORLD);

    if (specialCase == "initial")
    {
        if (m_rank == 0)
            std::cout << "Start iteration..." << std::endl;

        outputAve("initial");
        if (m_testcase == SMOOTH)
        {
            outputAccuracy("initial", now);
            outputAccuracyAve("initial", now);
        }
    }
    else if (specialCase == "final")
    {
        if (m_rank == 0)
            std::cout << "\nTotal iterations completed. " << "Total iterations: " << count << std::endl;

        outputAve("final");
        if (m_testcase == SMOOTH)
        {
            outputAccuracy("final", now);
            outputAccuracyAve("final", now);
        }

        outputSpecialTestCasebyCell("final");
    }
    else if (specialCase == "intermediate")
    {
        if (m_rank == 0)
            std::cout << "\nTotal iterations completed. " << "Total iterations: " << count << std::endl;

        outputAve(sc_common::doubleToString(now) + "_intermediate");
    }
    else if (count == 1)
    {
        outputSpecialTestCasebyTime(now);
        outputAve(sc_common::intToString(count) + "_" + sc_common::doubleToString(now));

        if (m_testcase == SMOOTH)
            outputAccuracy(sc_common::intToString(count), now);
    }
    else
    {
        if (count % 200 == 0)
            outputSpecialTestCasebyTime(now);

        if (count % 1000 == 0)
        {
            outputAve(sc_common::intToString(count) + "_" + sc_common::doubleToString(now));
            // outputPerRankAveWithGhost(sc_common::intToString(count) + "_" + sc_common::doubleToString(now));
        }

        // if (count % 1000 == 0)
        //     outputDeltaT(sc_common::intToString(count) + "_" + sc_common::doubleToString(now));

        // if (count % 100 == 0 && m_testcase == SHARP)
        //     outputUPoscillation(sc_common::intToString(count) + "_" + sc_common::doubleToString(now));

        // if (fabs(now - m_timeMoments.front()) < 1e-10)
        // {
        //     outputAve(sc_common::intToString(count) + "_" + sc_common::doubleToString(now));
        //     m_timeMoments.erase(m_timeMoments.begin());
        // }
    }

    MPI_Barrier(MPI_COMM_WORLD);
}
void CWENOFV::outputAve(string prefix)
{
    getWorldTheta();

    m_outputTimer.pause();
    getWorldUh();
    m_outputTimer.start();

    getWorld2DMatrix(m_totalLambdaY, m_worldTotalLambdaY);
    getWorld2DMatrix(m_totalLambdaX, m_worldTotalLambdaX);

    // output
    if (m_rank == 0)
    {
        std::cout << "\noutputing average solution..." << std::endl;

        int VitalVarNum = equation->getVitalVarNum();
        Array1D<double> VitalVar(VitalVarNum);
        Array1D<double> VitalVarAve(VitalVarNum);

        // Names of variables to be output
        Array1D<std::string> VitalVarName(VitalVarNum);
        equation->getVitalVarName(VitalVarName);

        // Output file name
        string filename = m_outputDir + "average_" + prefix + ".plt";
        std::ofstream outputFile(filename);

        if (outputFile.is_open())
        {
            outputFile << "TITLE=FvSolution" << std::endl;
            outputFile << "VARIABLES=";
            outputFile << "X ";
            outputFile << "Y ";
            for (int k = 0; k != VitalVarNum; k++)
                outputFile << VitalVarName[k] << " ";
            outputFile << "theta" << " ";
            outputFile << "lambdaX" << " ";
            outputFile << "lambdaY" << " ";
            outputFile << std::endl;

            outputFile << "ZONE T=TA, ";
            outputFile << "I="; // Y - direction
            outputFile << m_worldElemNumY << ", ";
            outputFile << "J="; // X - direction
            outputFile << m_worldElemNumX << ", ";
            outputFile << "DATAPACKING = POINT" << std::endl;

            for (int ei = m_ghostCellNum; ei != m_worldElemNumX + m_ghostCellNum; ei++)
            {
                for (int ej = m_ghostCellNum; ej != m_worldElemNumY + m_ghostCellNum; ej++)
                {
                    Array1D<double> Uhh(m_varNum);
                    for (int r = 0; r != m_varNum; r++)
                        Uhh[r] = m_worldUh[ei][ej].vector[r];

                    // Output the values of the required variables one by one
                    equation->getVitalVarVal(Uhh, VitalVar);

                    outputFile << m_worldGrids[ei][ej].m_xCenter << " ";
                    outputFile << m_worldGrids[ei][ej].m_yCenter << " ";

                    for (int k = 0; k != VitalVarNum; k++)
                        outputFile << VitalVar[k] << " ";
                    outputFile << m_worldTotalTheta[ei][ej] << " ";
                    outputFile << m_worldTotalLambdaX[ei][ej] << " ";
                    outputFile << m_worldTotalLambdaY[ei][ej] << " ";
                    outputFile << std::endl;
                }
            }

            outputFile.close();
        }
        else
        {
            std::cout << "Unable to open file" << std::endl;
        }
        std::cout << "The file " << filename << " has been output successfully..." << std::endl;
    }
}

void CWENOFV::outputSliceAve(string prefix)
{
    m_outputTimer.pause();
    getWorldTheta();
    getWorldUh();
    getWorld2DMatrix(m_totalLambdaY, m_worldTotalLambdaY);

    m_outputTimer.start();

    // output
    if (m_rank == 0)
    {
        std::cout << "outputing slice solution..." << std::endl;

        int VitalVarNum = equation->getVitalVarNum();
        Array1D<double> VitalVar(VitalVarNum);
        Array1D<double> VitalVarAve(VitalVarNum);

        // Names of variables to be output
        Array1D<std::string> VitalVarName(VitalVarNum);
        equation->getVitalVarName(VitalVarName);

        // Output file name
        string filename = m_outputDir + "slice_" + prefix + ".plt";
        std::ofstream outputFile(filename);

        if (outputFile.is_open())
        {
            outputFile << "TITLE=FvSolution_Slice" << std::endl;
            outputFile << "VARIABLES=";
            outputFile << "X ";
            for (int k = 0; k != VitalVarNum; k++)
                outputFile << VitalVarName[k] << " ";
            outputFile << "theta" << " ";
            outputFile << "Pr" << " ";

            outputFile << std::endl;
            outputFile << "ZONE T=TA, ";
            outputFile << "I="; // X - direction
            outputFile << m_worldElemNumX << ", ";
            outputFile << "DATAPACKING = POINT" << std::endl;

            // 固定 ej = 1
            const int ej = m_ghostCellNum + 1; // ej = 1 对应的实际索引

            for (int ei = m_ghostCellNum; ei != m_worldElemNumX + m_ghostCellNum; ei++)
            {
                Array1D<double> Uhh(m_varNum);
                for (int r = 0; r != m_varNum; r++)
                    Uhh[r] = m_worldUh[ei][ej].vector[r];

                // Output the values of the required variables one by one
                equation->getVitalVarVal(Uhh, VitalVar);

                outputFile << m_worldGrids[ei][ej].m_xCenter << " ";

                for (int k = 0; k != VitalVarNum; k++)
                    outputFile << VitalVar[k] << " ";
                outputFile << m_worldTotalTheta[ei][ej] << " ";
                outputFile << m_worldTotalLambdaY[ei][ej] << " ";
                outputFile << std::endl;
            }

            outputFile.close();
            std::cout << "The slice file " << filename << " has been output successfully..." << std::endl;
        }
        else
        {
            std::cout << "Unable to open file" << std::endl;
        }
    }
}
void CWENOFV::outputUPoscillation(string prefix)
{
    (void)prefix;
}
void CWENOFV::outputDeltaT(string prefix)
{
    getWorldDeltaT();

    // output
    if (m_rank == 0)
    {
        std::cout << "\noutputing DeltaT..." << std::endl;

        // Output file name
        string filename = m_outputDir + "DeltaT_" + prefix + ".plt";
        std::ofstream outputFile(filename);

        if (outputFile.is_open())
        {
            outputFile << "TITLE=FvSolution" << std::endl;
            outputFile << "VARIABLES=";
            outputFile << "X ";
            outputFile << "Y ";
            outputFile << "DeltaT" << " ";
            outputFile << "nanDeltaT" << " ";
            outputFile << std::endl;

            outputFile << "ZONE T=TA, ";
            outputFile << "I="; // Y - direction
            outputFile << m_worldElemNumY << ", ";
            outputFile << "J="; // X - direction
            outputFile << m_worldElemNumX << ", ";
            outputFile << "DATAPACKING = POINT" << std::endl;

            for (int ei = m_ghostCellNum; ei != m_worldElemNumX + m_ghostCellNum; ei++)
            {
                for (int ej = m_ghostCellNum; ej != m_worldElemNumY + m_ghostCellNum; ej++)
                {

                    outputFile << m_worldGrids[ei][ej].m_xCenter << " ";
                    outputFile << m_worldGrids[ei][ej].m_yCenter << " ";

                    if (isnan(m_worldTotalDeltaT[ei][ej]))
                        outputFile << 0 << " ";
                    else
                        outputFile << m_worldTotalDeltaT[ei][ej] << " ";

                    outputFile << isnan(m_worldTotalDeltaT[ei][ej]) << " ";

                    outputFile << std::endl;
                }
            }

            outputFile.close();
        }
        else
        {
            std::cout << "Unable to open file" << std::endl;
        }
        std::cout << "The file " << filename << " has been output successfully..." << std::endl;
    }
}

void CWENOFV::outputUPoscillationByTime(double now)
{
    (void)now;
}

void CWENOFV::outputPressureByTime(double now)
{
    (void)now;
}
void CWENOFV::outputThincknessByTime(double now)
{
    (void)now; // not applicable for Euler equations
}
void CWENOFV::outputHighestZ1ByTime(double now)
{
    (void)now; // not applicable for Euler equations
}

void CWENOFV::outputSymmetryErr(double now)
{
    m_outputTimer.pause();
    getWorldUh();
    m_outputTimer.start();

    Array1D<double> uave(m_varNum), uave_st(m_varNum);
    double z1, z1_st, err; // z1/z1_st repurposed as density for symmetry check

    double maxErr(0);

    if (m_rank == 0)
    {
        std::cout << "\noutputting symmetry err..." << std::endl;

        // 创建一个输出文件流
        std::ofstream outputFile(m_outputDir + "symmetry_err.plt", std::ios::app);
        if (!outputFile.is_open())
        {
            std::cerr << "Failed to open output file." << std::endl;
            return; // 或者其他错误处理
        }

        for (int ei = m_ghostCellNum; ei != m_worldElemNumX / 2 + m_ghostCellNum; ei++)
        {
            for (int ej = m_ghostCellNum; ej != m_worldElemNumY + m_ghostCellNum; ej++)
            {
                uave = m_worldUh[ei][ej].vector;
                uave_st = m_worldUh[m_worldElemNumX + 2 * m_ghostCellNum - 1 - ei][ej].vector;

                z1 = uave[0];    // density
                z1_st = uave_st[0];

                err = fabs(z1 - z1_st);

                maxErr = max(err, maxErr);
            }
        }
        // 将误差写入文件
        outputFile << now << " " << maxErr << std::endl;
    }
}

void CWENOFV::outputAccuracy(string prefix, double now)
{
    m_outputTimer.pause();
    getWorldUh();
    m_outputTimer.start();

    if (m_rank == 0)
    {
        std::cout << "Verifying accuracy..." << std::endl;

        // Gauss-Legendre points and weights
        const int loc_gpNum = 4;
        double gPointX, gWeightX;
        double gPointY, gWeightY;
        Array1D<double> loc_gpoints_ref(loc_gpNum), loc_gweights_ref(loc_gpNum);
        sc_math::GaussLegendre_ref(loc_gpNum, loc_gpoints_ref, loc_gweights_ref);

        // Arrays to store exact solution and error
        Array2D<double> Uexact(m_worldElemNumX + 2 * m_ghostCellNum, m_worldElemNumY + 2 * m_ghostCellNum);
        Array2D<double> Uerr(m_worldElemNumX + 2 * m_ghostCellNum, m_worldElemNumY + 2 * m_ghostCellNum);

        double Uref(0);
        double err_1(0), err_2(0), err_inf(0);

        // Compute exact solution averages over each cell
        Uexact.setZero();
        for (int ei = m_worldStartElemX; ei != m_worldEndElemX; ei++)
        {
            for (int ej = m_worldStartElemY; ej != m_worldEndElemY; ej++)
            {
                for (int gpi = 0; gpi != loc_gpNum; ++gpi)
                {
                    for (int gpj = 0; gpj != loc_gpNum; ++gpj)
                    {
                        gPointX = m_worldGrids[ei][ej].m_xCenter + 0.5 * m_deltaX * loc_gpoints_ref[gpi];
                        gPointY = m_worldGrids[ei][ej].m_yCenter + 0.5 * m_deltaY * loc_gpoints_ref[gpj];

                        gWeightX = 0.5 * m_deltaX * loc_gweights_ref[gpi];
                        gWeightY = 0.5 * m_deltaY * loc_gweights_ref[gpj];

                        Uref = equation->theVarExact(gPointX, gPointY, now);
                        Uexact[ei][ej] += Uref * gWeightX * gWeightY / m_deltaX / m_deltaY;
                    }
                }
            }
        }

        // Compute error norms
        Array1D<double> Uave(m_varNum);
        for (int ei = m_worldStartElemX; ei != m_worldEndElemX; ei++)
        {
            for (int ej = m_worldStartElemY; ej != m_worldEndElemY; ej++)
            {
                for (int r = 0; r != m_varNum; ++r)
                    Uave[r] = m_worldUh[ei][ej].vector[r];

                // Calculate error at each cell
                Uerr[ei][ej] = fabs(Uexact[ei][ej] - equation->theVarUh(Uave));

                // Update error norms
                err_1 += Uerr[ei][ej];
                err_2 += pow(Uerr[ei][ej], 2);
                if (Uerr[ei][ej] > err_inf)
                    err_inf = Uerr[ei][ej];
            }
        }

        // Calculate average error norms
        err_1 = err_1 / m_worldElemNumX / m_worldElemNumY;
        err_2 = sqrt(err_2 / m_worldElemNumX / m_worldElemNumY);

        // Output to file
        std::fstream fileout;
        string filename = m_outputDir + "accuracy_" + prefix + ".csv";

        // Open file for writing
        std::ifstream fileExists(filename.c_str());
        if (fileExists)
        {
            // File exists, append data
            fileout.open(filename.c_str(), ios::out | ios::app);
        }
        else
        {
            // File doesn't exist, create a new file and write header
            fileout.open(filename.c_str(), ios::out);
            fileout << "Cell Number, Linf-norm, L1-norm, L2-norm" << std::endl;
        }

        const string elemNum = sc_common::intToString(m_elemNumX);
        fileout << m_worldElemNumX << ", ";
        fileout << setprecision(15) << setw(20) << setiosflags(ios::scientific) << err_inf << ", ";
        fileout << setprecision(15) << setw(20) << setiosflags(ios::scientific) << err_1 << ", ";
        fileout << setprecision(15) << setw(20) << setiosflags(ios::scientific) << err_2;

        fileout << std::endl;
        fileout.close();
        std::cout << "Accuracy verification completed..." << std::endl;
    }
}
void CWENOFV::outputAccuracyAve(string prefix, double now)
{
    m_outputTimer.pause();
    getWorldUh();
    m_outputTimer.start();

    if (m_rank == 0)
    {
        std::cout << "Verifying accuracy..." << std::endl;

        // Gauss-Legendre points and weights
        const int loc_gpNum = 4;

        Array1D<double> loc_gpoints_ref(loc_gpNum), loc_gweights_ref(loc_gpNum);
        sc_math::GaussLegendre_ref(loc_gpNum, loc_gpoints_ref, loc_gweights_ref);

        // Arrays to store exact solution and error
        Array2D<double> Uexact(m_worldElemNumX + 2 * m_ghostCellNum, m_worldElemNumY + 2 * m_ghostCellNum);
        Array2D<double> Uerr(m_worldElemNumX + 2 * m_ghostCellNum, m_worldElemNumY + 2 * m_ghostCellNum);

        // Compute exact solution averages over each cell
        Uexact.setZero();
        for (int ei = m_worldStartElemX; ei != m_worldEndElemX; ei++)
        {
            for (int ej = m_worldStartElemY; ej != m_worldEndElemY; ej++)
            {
                for (int gpi = 0; gpi != loc_gpNum; ++gpi)
                {
                    for (int gpj = 0; gpj != loc_gpNum; ++gpj)
                    {
                        const double gPointX = m_worldGrids[ei][ej].m_xCenter + 0.5 * m_deltaX * loc_gpoints_ref[gpi];
                        const double gPointY = m_worldGrids[ei][ej].m_yCenter + 0.5 * m_deltaY * loc_gpoints_ref[gpj];

                        const double gWeightX = 0.5 * m_deltaX * loc_gweights_ref[gpi];
                        const double gWeightY = 0.5 * m_deltaY * loc_gweights_ref[gpj];

                        const double Uref = equation->theVarExact(gPointX, gPointY, now);
                        Uexact[ei][ej] += Uref * gWeightX * gWeightY / m_deltaX / m_deltaY;
                    }
                }
            }
        }

        // Compute error norms
        Array1D<double> Uave(m_varNum);
        for (int ei = m_worldStartElemX; ei != m_worldEndElemX; ei++)
        {
            for (int ej = m_worldStartElemY; ej != m_worldEndElemY; ej++)
            {
                for (int r = 0; r != m_varNum; ++r)
                    Uave[r] = m_worldUh[ei][ej].vector[r];

                // Calculate error at each cell
                Uerr[ei][ej] = fabs(Uexact[ei][ej] - equation->theVarUh(Uave));
            }
        }

        ////////

        std::cout << "\noutputing average solution for yanzheng accuracy..." << std::endl;

        // Output file name
        string filename = m_outputDir + "average_accuracy_" + prefix + ".plt";
        std::ofstream outputFile(filename);

        if (outputFile.is_open())
        {
            outputFile << "TITLE=FvSolution" << std::endl;
            outputFile << "VARIABLES=";
            outputFile << "X ";
            outputFile << "Y ";
            outputFile << "num" << " ";
            outputFile << "real" << " ";
            outputFile << "err" << " ";

            outputFile << std::endl;
            outputFile << "ZONE T=TA, ";
            outputFile << "I="; // Y - direction
            outputFile << m_worldElemNumY << ", ";
            outputFile << "J="; // X - direction
            outputFile << m_worldElemNumX << ", ";
            outputFile << "DATAPACKING = POINT" << std::endl;

            for (int ei = m_ghostCellNum; ei != m_worldElemNumX + m_ghostCellNum; ei++)
            {
                for (int ej = m_ghostCellNum; ej != m_worldElemNumY + m_ghostCellNum; ej++)
                {
                    outputFile << m_worldGrids[ei][ej].m_xCenter << " ";
                    outputFile << m_worldGrids[ei][ej].m_yCenter << " ";

                    for (int r = 0; r != m_varNum; ++r)
                        Uave[r] = m_worldUh[ei][ej].vector[r];
                    // Calculate error at each cell
                    Uerr[ei][ej] = fabs(Uexact[ei][ej] - equation->theVarUh(Uave));

                    outputFile << equation->theVarUh(Uave) << " ";
                    outputFile << Uexact[ei][ej] << " ";
                    outputFile << fabs(equation->theVarUh(Uave) - Uexact[ei][ej]) << " ";
                    outputFile << std::endl;
                }
            }

            outputFile.close();
        }
        else
        {
            std::cout << "Unable to open file" << std::endl;
        }
        std::cout << "The file " << filename << " has been output successfully..." << std::endl;
    }
}
void CWENOFV::outputSpecialTestCasebyTime(double now)
{
    (void)now;
}
void CWENOFV::outputSpecialTestCasebyCell(string prefix)
{
    (void)prefix;
}
void CWENOFV::backupProjectFiles()
{
    // 创建时间戳目录
    std::filesystem::path codeOutputDir = m_outputDir + "sourceCode/";
    std::filesystem::create_directories(codeOutputDir);
    std::filesystem::create_directories(codeOutputDir / "output/");

    // 需要复制的目录列表
    const std::vector<std::pair<std::filesystem::path, std::filesystem::path>> dirsToCopy = {
        {"./bin", codeOutputDir / "bin"},
        {"./build", codeOutputDir / "build"},
        {"./config", codeOutputDir / "config"},
        {"./docs", codeOutputDir / "docs"},
        {"./include", codeOutputDir / "include"},
        {"./src", codeOutputDir / "src"},
        {"./makefile", codeOutputDir / "makefile"},
        {"./third_party", codeOutputDir / "third_party"}};

    // 执行复制操作
    for (const auto &[src, dst] : dirsToCopy)
    {
        if (std::filesystem::exists(src))
        {
            sc_common::copyDirectory(src, dst);
        }
        else
        {
            std::cerr << "警告: 源目录不存在 " << src << std::endl;
        }
    }
}