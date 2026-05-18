# 欧拉方程数值求解器

基于 WENO 格式的一维/二维欧拉方程组数值求解程序，包含有限差分（FD）和有限体积（FV）两类方法，支持 MPI 并行计算。

## 仓库结构

```
.
├── FD-WENO-euler1D/           # 一维有限差分 WENO（教学向）
├── FD-WENO-EulerEquation/     # 二维有限差分 WENO + MPI 并行
├── FV-eulerEquation-1D/       # 一维有限体积 WENO
└── eulerEquation-2D-pal-column/   # 二维有限体积 WENO + MPI 并行
```

四个子项目构成递进关系：从一维到二维，从有限差分到有限体积，逐步增加方法复杂度与工程完整性。

---

## 各子项目说明

### 1. `FD-WENO-euler1D` — 一维有限差分 WENO（教学）

面向初学者的教学实现，分三步递进：

| 文件 | 方程 |
|------|------|
| `step1_advection.cpp` | 线性对流方程 |
| `step2_burgers.cpp`   | Burgers 方程（非线性） |
| `step3_euler1d.cpp`   | 一维欧拉方程组 |

**数值方法：** WENO5-JS 有限差分、Lax-Friedrichs 通量分裂、RK3-SSP 时间推进

**测试算例：** 平滑波、Lax、Sod、Shu-Osher、blast wave

**编译运行：**
```bash
cd FD-WENO-euler1D
make
./build/step3_euler1d.exe   # 或对应可执行文件
```

---

### 2. `FD-WENO-EulerEquation` — 二维有限差分 WENO + MPI

二维欧拉方程组的有限差分求解器，支持多种 WENO 格式与 MPI 并行。

**数值方法：**
- 空间离散：WENO5-JS / WENO5-Z / WENO5-Z+，有限差分
- 通量分裂：Lax-Friedrichs 全局分裂
- 时间推进：RK1 / RK2 / RK3（可配置）
- 并行策略：MPI，X 方向一维分区

**测试算例：** 平滑波精度验证、二维 Riemann 问题（两组）、Rayleigh-Taylor 不稳定性（含重力源项）

**编译运行：**
```bash
cd FD-WENO-EulerEquation
make
mpirun -np 4 ./bin/program
```

配置文件：`input/config.cfg`

| 参数 | 含义 |
|------|------|
| `TESTCASE` | 算例编号（0=平滑, 1=Riemann1, 2=Riemann2, 3=RTI） |
| `SCHEME`   | 重构格式（0=WENOJS, 1=WENOZ, ...） |
| `CFL`      | CFL 数 |
| `RKMETH`   | 时间格式（0=RK1, 1=RK2, 2=RK3） |
| `ELEMNUMX` | x 方向网格数 |
| `ELEMNUMY` | y 方向网格数 |

---

### 3. `FV-eulerEquation-1D` — 一维有限体积 WENO

一维欧拉方程组的有限体积求解器，以单元平均值为基本未知量。

**数值方法：**
- 空间离散：WENO5-JS / WENO5-Z，有限体积
- 重构方式：守恒量重构或特征量重构（可选）
- Riemann 求解器：LLF（局部 Lax-Friedrichs）
- 时间推进：RK3-SSP
- 保正限制器：Zhang-Shu 正性保持限制器（可选）
- 初值精度：Gauss-Legendre 4 点积分初始化单元平均值

**测试算例：** 平滑波精度验证、Lax、Sod、Shu-Osher、blast wave

**编译运行：**
```bash
cd FV-eulerEquation-1D
make
./bin/program
```

配置文件：`input/config.cfg`

---

### 4. `eulerEquation-2D-pal-column` — 二维有限体积 WENO + MPI

二维欧拉方程组的有限体积求解器，为最完整的生产级实现。

**数值方法：**
- 空间离散：WENO5（JS / Z / EXP 及三点变体），有限体积
- 重构方式：守恒量、特征量、原始量（5 种可选）
- Riemann 求解器：LLF
- 时间推进：RK1 / RK2 / RK3（可配置）
- 并行策略：MPI，X 方向一维分区
- 保正限制器：Zhang-Shu 正性保持限制器（可选）
- 面通量精度：Gauss-Lobatto 4 点积分

**测试算例：** 平滑波精度验证、二维 Riemann 问题（两组）、Rayleigh-Taylor 不稳定性（γ=5/3）

**编译运行：**
```bash
cd eulerEquation-2D-pal-column
make
mpirun -np 4 ./bin/program
```

配置文件：`config/settings.cfg`

---

## 方法对比

|  | FD-1D | FD-2D | FV-1D | FV-2D |
|--|-------|-------|-------|-------|
| 维度 | 1D | 2D | 1D | 2D |
| 离散方法 | 有限差分 | 有限差分 | 有限体积 | 有限体积 |
| WENO 阶数 | 5 阶 | 5 阶 | 5 阶 | 5 阶 |
| 时间格式 | RK3-SSP | RK1/2/3 | RK3-SSP | RK1/2/3 |
| MPI 并行 | 无 | 有 | 无 | 有 |
| 保正限制器 | 无 | 无 | 有（可选）| 有（可选）|

## 环境依赖

- C++17 及以上
- MPI 库（OpenMPI 或 MPICH，仅 FD-2D 和 FV-2D 需要）
- Tecplot 或兼容软件（用于查看 `.plt` 输出文件）

## 联系方式

邮箱：cauzhangyang@outlook.com
