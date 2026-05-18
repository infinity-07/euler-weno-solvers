#ifndef __EQUATIONS__HPP__
#define __EQUATIONS__HPP__

#include "../third_party/scTools/scTools.h"

enum RIEMANNFLUXTYPE
{
	LLF = 0,
};

enum TESTCASETYPE
{
	SMOOTH = 0,
	Riemann1 = 1,
	Riemann2 = 2,
	RTI = 3,
};

enum BOUNDARYTYPE
{
	PERIOD = 0,
	NEUMANN = 1,  // 反射滑移边界条件
	NoSlip = 2,   // reserved
	NEUMANN2 = 3, // reserved
	FREESLIP = 4  // 自由滑移边界条件
};

inline const std::string RIEMANNFLUXTYPE_STRINGS[] = {
	"LLF"
};

inline const std::string TESTCASETYPE_STRINGS[] = {
	"SMOOTH",
	"Riemann1",
	"Riemann2",
	"RTI"
};

class EulerEquation
{
public:
	double xL, xR, yL, yR;
	std::vector<double> outputTimes;
	BOUNDARYTYPE boundaryCondition;
	std::function<double(Array1D<double>)> theVarUh;
	std::function<double(double, double, double)> theVarExact;
	bool u_exact_exist;

	double euler_gamma;

	std::function<double(double, double)> rho0;
	std::function<double(double, double)> u0;
	std::function<double(double, double)> v0;
	std::function<double(double, double)> pre0;

	inline int getVarNum()
	{
		return 4;
	}

	// ------------- 基本物理量 ------------- //

	inline double getPressure(const Array1D<double> &U)
	{
		const double rho = U[0];
		const double u = U[1] / rho;
		const double v = U[2] / rho;
		const double E = U[3];
		return (euler_gamma - 1.0) * (E - 0.5 * rho * (u * u + v * v));
	}

	inline double getSoundSpeed(const Array1D<double> &U)
	{
		const double rho = U[0];
		const double p = getPressure(U);
		return sqrt(euler_gamma * p / rho);
	}

	inline double getMaxEigenValue(const Array1D<double> &U, double nx, double ny)
	{
		const double u = U[1] / U[0];
		const double v = U[2] / U[0];
		const double c = getSoundSpeed(U);
		return fabs(u * nx + v * ny) + c;
	}

	inline void getPhyFlux(const Array1D<double> &Uh, Array1D<double> &Flux, double nx, double ny)
	{
		const double rho = Uh[0];
		const double u = Uh[1] / rho;
		const double v = Uh[2] / rho;
		const double E = Uh[3];
		const double p = (euler_gamma - 1.0) * (E - 0.5 * rho * (u * u + v * v));

		if (fabs(nx) > fabs(ny))
		{
			Flux[0] = rho * u;
			Flux[1] = rho * u * u + p;
			Flux[2] = rho * u * v;
			Flux[3] = (E + p) * u;
		}
		else
		{
			Flux[0] = rho * v;
			Flux[1] = rho * u * v;
			Flux[2] = rho * v * v + p;
			Flux[3] = (E + p) * v;
		}
	}

	// ------------- 右特征矩阵 ------------- //
	// eigMatrix[row][col], col = 特征向量编号
	inline void getREigenMatrix(const Array1D<double> &U, double nx, double ny, Array2D<double> &eigMatrix)
	{
		const double rho = U[0];
		const double u = U[1] / rho;
		const double v = U[2] / rho;
		const double E = U[3];
		const double p = (euler_gamma - 1.0) * (E - 0.5 * rho * (u * u + v * v));
		const double c = sqrt(euler_gamma * p / rho);
		const double H = (E + p) / rho;

		if (fabs(nx) > fabs(ny)) // x 方向：特征值 {u-c, u, u, u+c}
		{
			eigMatrix[0][0] = 1;       eigMatrix[0][1] = 0;   eigMatrix[0][2] = 1;                   eigMatrix[0][3] = 1;
			eigMatrix[1][0] = u - c;   eigMatrix[1][1] = 0;   eigMatrix[1][2] = u;                   eigMatrix[1][3] = u + c;
			eigMatrix[2][0] = v;       eigMatrix[2][1] = -1;  eigMatrix[2][2] = v;                   eigMatrix[2][3] = v;
			eigMatrix[3][0] = H - c*u; eigMatrix[3][1] = -v;  eigMatrix[3][2] = (u*u + v*v) / 2.0;  eigMatrix[3][3] = H + c * u;
		}
		else // y 方向：特征值 {v-c, v, v, v+c}
		{
			eigMatrix[0][0] = 1;       eigMatrix[0][1] = 0;   eigMatrix[0][2] = 1;                   eigMatrix[0][3] = 1;
			eigMatrix[1][0] = u;       eigMatrix[1][1] = 1;   eigMatrix[1][2] = u;                   eigMatrix[1][3] = u;
			eigMatrix[2][0] = v - c;   eigMatrix[2][1] = 0;   eigMatrix[2][2] = v;                   eigMatrix[2][3] = v + c;
			eigMatrix[3][0] = H - c*v; eigMatrix[3][1] = u;   eigMatrix[3][2] = (u*u + v*v) / 2.0;  eigMatrix[3][3] = H + c * v;
		}
	}

	// ------------- 左特征矩阵 ------------- //
	// eigMatrix[row][col], row = 特征向量编号
	inline void getLEigenMatrix(const Array1D<double> &U, double nx, double ny, Array2D<double> &eigMatrix)
	{
		const double rho = U[0];
		const double u = U[1] / rho;
		const double v = U[2] / rho;
		const double E = U[3];
		const double p = (euler_gamma - 1.0) * (E - 0.5 * rho * (u * u + v * v));
		const double c = sqrt(euler_gamma * p / rho);
		const double B1 = (euler_gamma - 1.0) / (c * c);
		const double B2 = B1 * (u * u + v * v) / 2.0;

		if (fabs(nx) > fabs(ny)) // x 方向
		{
			eigMatrix[0][0] = (B2 + u / c) / 2.0;
			eigMatrix[1][0] = v;
			eigMatrix[2][0] = 1.0 - B2;
			eigMatrix[3][0] = (B2 - u / c) / 2.0;

			eigMatrix[0][1] = -(B1 * u + 1.0 / c) / 2.0;
			eigMatrix[1][1] = 0.0;
			eigMatrix[2][1] = B1 * u;
			eigMatrix[3][1] = -(B1 * u - 1.0 / c) / 2.0;

			eigMatrix[0][2] = -(B1 * v) / 2.0;
			eigMatrix[1][2] = -1.0;
			eigMatrix[2][2] = B1 * v;
			eigMatrix[3][2] = -B1 * v / 2.0;

			eigMatrix[0][3] = B1 / 2.0;
			eigMatrix[1][3] = 0.0;
			eigMatrix[2][3] = -B1;
			eigMatrix[3][3] = B1 / 2.0;
		}
		else // y 方向
		{
			eigMatrix[0][0] = (B2 + v / c) / 2.0;
			eigMatrix[1][0] = -u;
			eigMatrix[2][0] = 1.0 - B2;
			eigMatrix[3][0] = (B2 - v / c) / 2.0;

			eigMatrix[0][1] = -(B1 * u) / 2.0;
			eigMatrix[1][1] = 1.0;
			eigMatrix[2][1] = B1 * u;
			eigMatrix[3][1] = -(B1 * u) / 2.0;

			eigMatrix[0][2] = -(B1 * v + 1.0 / c) / 2.0;
			eigMatrix[1][2] = 0.0;
			eigMatrix[2][2] = B1 * v;
			eigMatrix[3][2] = -(B1 * v - 1.0 / c) / 2.0;

			eigMatrix[0][3] = B1 / 2.0;
			eigMatrix[1][3] = 0.0;
			eigMatrix[2][3] = -B1;
			eigMatrix[3][3] = B1 / 2.0;
		}
	}

	// ------------- Riemann 通量 ------------- //
	inline void getRiemannFlux(const Array1D<double> UL, const Array1D<double> UR, Array1D<double> &Flux, double nx, double ny, int riemannFluxType)
	{
		getLLFRiemannFlux(UL, UR, Flux, nx, ny);

		for (int r = 0; r != getVarNum(); r++)
		{
			if (isnan(Flux[r]))
			{
				std::cerr << "Riemann flux is nan." << std::endl;
				std::cerr << "UL: " << UL << std::endl;
				std::cerr << "UR: " << UR << std::endl;
				std::cerr << "nx: " << nx << ", ny: " << ny << std::endl;
				std::cin.get();
			}
		}
	}

	inline void getLLFRiemannFlux(const Array1D<double> UL, const Array1D<double> UR, Array1D<double> &Flux, double nx, double ny)
	{
		const int varNum = getVarNum();
		const double ws = max(getMaxEigenValue(UL, nx, ny), getMaxEigenValue(UR, nx, ny));

		Array1D<double> FUL(varNum, 0.0), FUR(varNum, 0.0);
		getPhyFlux(UL, FUL, nx, ny);
		getPhyFlux(UR, FUR, nx, ny);

		for (int r = 0; r != varNum; ++r)
			Flux[r] = 0.5 * (FUL[r] + FUR[r] - ws * (UR[r] - UL[r]));
	}

	// ------------- 初边值 ------------- //
	inline void setEquationParameters(TESTCASETYPE type)
	{
		switch (type)
		{
		case SMOOTH:
			// Qiu, J., & Shu, C.-W. (2005).
			// Runge-Kutta Discontinuous Galerkin Method Using WENO Limiters.
			// SIAM Journal on Scientific Computing, 26(3), 907-929.
			xL = 0.0; xR = 2.0;
			yL = 0.0; yR = 2.0;
			outputTimes = {0.0, 1.0};
			boundaryCondition = PERIOD;
			euler_gamma = 1.4;

			rho0 = [](double x, double y) { return 1.0 + 0.2 * sin(M_PI * (x + y)); };
			u0   = [](double x, double y) { return 0.7; };
			v0   = [](double x, double y) { return 0.3; };
			pre0 = [](double x, double y) { return 1.0; };

			this->u_exact_exist = true;
			this->theVarExact = [](double x, double y, double t)
			{ return 1.0 + 0.2 * sin(M_PI * (x + y - t)); };
			this->theVarUh = [](Array1D<double> Uh) { return Uh[0]; };
			break;

		case Riemann1:
			// Fan, C., & Wu, K. (2024).
			// High-order oscillation-eliminating Hermite WENO method for hyperbolic conservation laws.
			// Journal of Computational Physics, 519.
			xL = 0.0; xR = 2.0;
			yL = 0.0; yR = 2.0;
			outputTimes = {0.0, 0.52};
			boundaryCondition = NEUMANN;
			euler_gamma = 1.4;

			rho0 = [](double x, double y) -> double {
				if (x < 1.0 && y < 1.0) return 0.8;
				if (x < 1.0 && y >= 1.0) return 1.0;
				if (x >= 1.0 && y < 1.0) return 1.0;
				return 0.5313;
			};
			u0 = [](double x, double y) -> double {
				if (x < 1.0 && y >= 1.0) return 0.7276;
				return 0.0;
			};
			v0 = [](double x, double y) -> double {
				if (x >= 1.0 && y < 1.0) return 0.7276;
				return 0.0;
			};
			pre0 = [](double x, double y) -> double {
				if (x >= 1.0 && y >= 1.0) return 0.4;
				return 1.0;
			};

			this->u_exact_exist = false;
			this->theVarExact = [](double x, double y, double t) { return 0.0; };
			this->theVarUh = [](Array1D<double> Uh) { return Uh[0]; };
			break;

		case Riemann2:
			// Luo, X., & Wu, S.-p. (2021).
			// Improvement of the WENO-Z+ scheme.
			// Computers & Fluids, 218.
			xL = 0.0; xR = 1.0;
			yL = 0.0; yR = 1.0;
			outputTimes = {0.0, 0.8};
			boundaryCondition = NEUMANN;
			euler_gamma = 1.4;

			rho0 = [](double x, double y) -> double {
				if (x < 0.8 && y < 0.8) return 0.138;
				if (x < 0.8 && y >= 0.8) return 0.5323;
				if (x >= 0.8 && y < 0.8) return 0.5323;
				return 1.5;
			};
			u0 = [](double x, double y) -> double {
				return (x < 0.8) ? 1.206 : 0.0;
			};
			v0 = [](double x, double y) -> double {
				return (y < 0.8) ? 1.206 : 0.0;
			};
			pre0 = [](double x, double y) -> double {
				if (x < 0.8 && y < 0.8) return 0.029;
				if (x < 0.8 && y >= 0.8) return 0.3;
				if (x >= 0.8 && y < 0.8) return 0.3;
				return 1.5;
			};

			this->u_exact_exist = false;
			this->theVarExact = [](double x, double y, double t) { return 0.0; };
			this->theVarUh = [](Array1D<double> Uh) { return Uh[0]; };
			break;

		case RTI:
			// Fleischmann, N., Adami, S., & Adams, N. A. (2019).
			// Numerical symmetry-preserving techniques for low-dissipation shock-capturing schemes.
			// Computers & Fluids, 189, 94-107.
			xL = 0.0; xR = 0.25;
			yL = 0.0; yR = 1.0;
			outputTimes = {0.0, 1.0, 1.95};
			boundaryCondition = NEUMANN;
			euler_gamma = 5.0 / 3.0;

			rho0 = [](double x, double y) -> double {
				return (y <= 0.5) ? 2.0 : 1.0;
			};
			u0 = [](double x, double y) -> double {
				return 0.0;
			};
			pre0 = [](double x, double y) -> double {
				return (y <= 0.5) ? (1.0 + 2.0 * y) : (y + 1.5);
			};
			v0 = [this](double x, double y) -> double {
				const double p = pre0(x, y);
				const double rho = rho0(x, y);
				const double c = sqrt(euler_gamma * p / rho);
				return -0.025 * c * cos(8.0 * M_PI * x);
			};

			this->u_exact_exist = false;
			this->theVarExact = [](double x, double y, double t) { return 0.0; };
			this->theVarUh = [](Array1D<double> Uh) { return Uh[0]; };
			break;

		default:
			throw std::invalid_argument("Invalid test case");
		}
	}

	inline void getU0(double xP, double yP, Array1D<double> &U)
	{
		const double rho = rho0(xP, yP);
		const double u   = u0(xP, yP);
		const double v   = v0(xP, yP);
		const double pre = pre0(xP, yP);
		const double E   = pre / (euler_gamma - 1.0) + 0.5 * rho * (u * u + v * v);

		U[0] = rho;
		U[1] = rho * u;
		U[2] = rho * v;
		U[3] = E;
	}

	// ------------- 输出 ------------- //
	inline int getVitalVarNum()
	{
		return 6;
	}

	inline void getVitalVarName(Array1D<std::string> &VitalVarName)
	{
		VitalVarName[0] = "rho";
		VitalVarName[1] = "u";
		VitalVarName[2] = "v";
		VitalVarName[3] = "pre";
		VitalVarName[4] = "c";
		VitalVarName[5] = "E";
	}

	inline void getVitalVarVal(const Array1D<double> Uh, Array1D<double> &VitalVar)
	{
		const double rho = Uh[0];
		const double u   = Uh[1] / rho;
		const double v   = Uh[2] / rho;
		const double E   = Uh[3];
		const double pre = (euler_gamma - 1.0) * (E - 0.5 * rho * (u * u + v * v));
		const double c   = sqrt(euler_gamma * pre / rho);

		VitalVar[0] = rho;
		VitalVar[1] = u;
		VitalVar[2] = v;
		VitalVar[3] = pre;
		VitalVar[4] = c;
		VitalVar[5] = E;
	}
};

#endif
