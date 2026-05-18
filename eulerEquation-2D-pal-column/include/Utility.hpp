#ifndef __UTILITY__HPP__
#define __UTILITY__HPP__
#include "../third_party/scTools/scTools.h"

const double SQRT_5 = sqrt(5.0);

inline double WENO5threconstruction(double uavemm, double uavem, double uave, double uavep, double uavepp, int gp_num)
{
    double d0(0), d1(0), d2(0);
    double w0(0), w1(0), w2(0);
    double h0(0), h1(0), h2(0);

    // use linear weights
    switch (gp_num)
    {
    case 0:
        d0 = 0.3;
        d1 = 0.6;
        d2 = 0.1;
        break;
    case 1:
        d0 = (91.0 - 9.0 * sqrt(5.0)) / 440.0;
        d1 = 129.0 / 220.0;
        d2 = (91.0 + 9.0 * sqrt(5.0)) / 440.0;
        break;
    case 2:
        d0 = (91.0 + 9.0 * sqrt(5.0)) / 440.0;
        d1 = 129.0 / 220.0;
        d2 = (91.0 - 9.0 * sqrt(5.0)) / 440.0;
        break;
    case 3:
        d0 = 0.1;
        d1 = 0.6;
        d2 = 0.3;
        break;
    default:
        std::cout << gp_num << std::endl;
        std::cout << "check the gauss points for weno reconstruction!" << std::endl;
        std::cin.get();
        exit(1);
    }

    // use nonlinear weights
    // smooth indicator for current component

    // Jiang, G.-S., & Shu, C.-W. (1996).
    // Efficient Implementation of Weighted ENO Schemes.
    // Journal of Computational Physics, 126(1), 202-228. https://doi.org/10.1006/jcph.1996.0130

    const double beta0 = 0.25 * pow(uavemm - 4 * uavem + 3.0 * uave, 2) + 13.0 / 12.0 * pow(uavemm - 2 * uavem + uave, 2);
    const double beta1 = 0.25 * pow(uavem - uavep, 2) + 13.0 / 12.0 * pow(uavem - 2 * uave + uavep, 2);
    const double beta2 = 0.25 * pow(3.0 * uave - 4 * uavep + uavepp, 2) + 13.0 / 12.0 * pow(uave - 2 * uavep + uavepp, 2);

    const double eps(1.0e-6);
    w0 = d0 / ((eps + beta0) * (eps + beta0));
    w1 = d1 / ((eps + beta1) * (eps + beta1));
    w2 = d2 / ((eps + beta2) * (eps + beta2));

    const double sum = w0 + w1 + w2;

    w0 = w0 / sum;
    w1 = w1 / sum;
    w2 = w2 / sum;

    // p(x)
    switch (gp_num)
    {
    case 0:
        h0 = -1.0 / 6.0 * uavemm + 5.0 / 6.0 * uavem + 1.0 / 3.0 * uave;
        h1 = 1.0 / 3.0 * uavem + 5.0 / 6.0 * uave - 1.0 / 6.0 * uavep;
        h2 = 11.0 / 6.0 * uave - 7.0 / 6.0 * uavep + 1.0 / 3.0 * uavepp;
        break;
    case 1:
        h0 = (-1.0 / 60.0 - sqrt(5.0) / 20.0) * uavemm + (1.0 / 30.0 + sqrt(5.0) / 5.0) * uavem + (59.0 / 60.0 - 3.0 * sqrt(5.0) / 20.0) * uave;
        h1 = (-1.0 / 60.0 + sqrt(5.0) / 20.0) * uavem + (31.0 / 30.0) * uave + (-1.0 / 60.0 - sqrt(5.0) / 20.0) * uavep;
        h2 = (59.0 / 60.0 + 3.0 * sqrt(5.0) / 20) * uave + (1.0 / 30.0 - sqrt(5.0) / 5.0) * uavep + (-1.0 / 60.0 + sqrt(5.0) / 20.0) * uavepp;
        break;
    case 2:
        h0 = (-1.0 / 60.0 + sqrt(5.0) / 20.0) * uavemm + (1.0 / 30.0 - sqrt(5.0) / 5.0) * uavem + (59.0 / 60.0 + 3.0 * sqrt(5.0) / 20) * uave;
        h1 = (-1.0 / 60.0 - sqrt(5.0) / 20.0) * uavem + (31.0 / 30.0) * uave + (-1.0 / 60.0 + sqrt(5.0) / 20.0) * uavep;
        h2 = (59.0 / 60.0 - 3.0 * sqrt(5.0) / 20.0) * uave + (1.0 / 30.0 + sqrt(5.0) / 5.0) * uavep + (-1.0 / 60.0 - sqrt(5.0) / 20.0) * uavepp;
        break;
    case 3:
        h0 = 1.0 / 3.0 * uavemm - 7.0 / 6.0 * uavem + 11.0 / 6.0 * uave;
        h1 = -1.0 / 6.0 * uavem + 5.0 / 6.0 * uave + 1.0 / 3.0 * uavep;
        h2 = 1.0 / 3.0 * uave + 5.0 / 6.0 * uavep - 1.0 / 6.0 * uavepp;
        break;
    default:
        std::cout << "Check the Gauss points for WENO reconstruction!" << std::endl;
        std::cin.get();
        exit(1);
    }

    const double ph = w0 * h0 + w1 * h1 + w2 * h2;

    return ph;
}
inline double WENO5Zthreconstruction(double uavemm, double uavem, double uave, double uavep, double uavepp, int gp_num)
{
    // Borges, R., Carmona, M., Costa, B., & Don, W. S. (2008).
    // An improved weighted essentially non-oscillatory scheme for hyperbolic conservation laws.
    // Journal of Computational Physics, 227(6), 3191-3211. https://doi.org/10.1016/j.jcp.2007.11.038

    double d0(0), d1(0), d2(0);
    double p0(0), p1(0), p2(0), ph(0);

    // use linear weights
    switch (gp_num)
    {
    case 0:
        d0 = 0.3;
        d1 = 0.6;
        d2 = 0.1;
        break;
    case 1:
        d0 = (91.0 - 9.0 * sqrt(5.0)) / 440.0;
        d1 = 129.0 / 220.0;
        d2 = (91.0 + 9.0 * sqrt(5.0)) / 440.0;
        break;
    case 2:
        d0 = (91.0 + 9.0 * sqrt(5.0)) / 440.0;
        d1 = 129.0 / 220.0;
        d2 = (91.0 - 9.0 * sqrt(5.0)) / 440.0;
        break;
    case 3:
        d0 = 0.1;
        d1 = 0.6;
        d2 = 0.3;
        break;
    default:
        std::cout << gp_num << std::endl;
        std::cout << "check the gauss points for weno reconstruction!" << std::endl;
        std::cin.get();
        exit(1);
    }

    // p(x)
    switch (gp_num)
    {
    case 0:
        p0 = -1.0 / 6.0 * uavemm + 5.0 / 6.0 * uavem + 1.0 / 3.0 * uave;
        p1 = 1.0 / 3.0 * uavem + 5.0 / 6.0 * uave - 1.0 / 6.0 * uavep;
        p2 = 11.0 / 6.0 * uave - 7.0 / 6.0 * uavep + 1.0 / 3.0 * uavepp;
        break;
    case 1:
        p0 = (-1.0 / 60.0 - sqrt(5.0) / 20.0) * uavemm + (1.0 / 30.0 + sqrt(5.0) / 5.0) * uavem + (59.0 / 60.0 - 3.0 * sqrt(5.0) / 20.0) * uave;
        p1 = (-1.0 / 60.0 + sqrt(5.0) / 20.0) * uavem + (31.0 / 30.0) * uave + (-1.0 / 60.0 - sqrt(5.0) / 20.0) * uavep;
        p2 = (59.0 / 60.0 + 3.0 * sqrt(5.0) / 20) * uave + (1.0 / 30.0 - sqrt(5.0) / 5.0) * uavep + (-1.0 / 60.0 + sqrt(5.0) / 20.0) * uavepp;
        break;
    case 2:
        p0 = (-1.0 / 60.0 + sqrt(5.0) / 20.0) * uavemm + (1.0 / 30.0 - sqrt(5.0) / 5.0) * uavem + (59.0 / 60.0 + 3.0 * sqrt(5.0) / 20) * uave;
        p1 = (-1.0 / 60.0 - sqrt(5.0) / 20.0) * uavem + (31.0 / 30.0) * uave + (-1.0 / 60.0 + sqrt(5.0) / 20.0) * uavep;
        p2 = (59.0 / 60.0 - 3.0 * sqrt(5.0) / 20.0) * uave + (1.0 / 30.0 + sqrt(5.0) / 5.0) * uavep + (-1.0 / 60.0 - sqrt(5.0) / 20.0) * uavepp;
        break;
    case 3:
        p0 = 1.0 / 3.0 * uavemm - 7.0 / 6.0 * uavem + 11.0 / 6.0 * uave;
        p1 = -1.0 / 6.0 * uavem + 5.0 / 6.0 * uave + 1.0 / 3.0 * uavep;
        p2 = 1.0 / 3.0 * uave + 5.0 / 6.0 * uavep - 1.0 / 6.0 * uavepp;
        break;
    default:
        std::cout << "Check the Gauss points for WENO reconstruction!" << std::endl;
        std::cin.get();
        exit(1);
    }

    const double uave_max = std::max(std::max(std::max(uavemm, uavem), std::max(uavepp, uavep)), uave);
    const double uave_min = std::min(std::min(std::min(uavemm, uavem), std::min(uavepp, uavep)), uave);
    // dimentionless
    uavemm = (uavemm - uave_min) / (uave_max - uave_min + 1e-20);
    uavem = (uavem - uave_min) / (uave_max - uave_min + 1e-20);
    uave = (uave - uave_min) / (uave_max - uave_min + 1e-20);
    uavep = (uavep - uave_min) / (uave_max - uave_min + 1e-20);
    uavepp = (uavepp - uave_min) / (uave_max - uave_min + 1e-20);

    // wenoz
    const double beta0 = 0.25 * pow(uavemm - 4 * uavem + 3.0 * uave, 2) + 13.0 / 12.0 * pow(uavemm - 2 * uavem + uave, 2);
    const double beta1 = 0.25 * pow(uavem - uavep, 2) + 13.0 / 12.0 * pow(uavem - 2 * uave + uavep, 2);
    const double beta2 = 0.25 * pow(3.0 * uave - 4 * uavep + uavepp, 2) + 13.0 / 12.0 * pow(uave - 2 * uavep + uavepp, 2);

    const double eps(1.0e-10);
    double tau = fabs(beta0 - beta2);
    double w0 = d0 * (1 + tau / (beta0 + eps));
    double w1 = d1 * (1 + tau / (beta1 + eps));
    double w2 = d2 * (1 + tau / (beta2 + eps));

    double sum = w0 + w1 + w2;

    w0 = w0 / sum;
    w1 = w1 / sum;
    w2 = w2 / sum;

    ph = w0 * p0 + w1 * p1 + w2 * p2;

    return ph;
}
inline double wenoExpthreconstruction(double uavemmm, double uavemm, double uavem, double uave, double uavep, double uavepp, double uaveppp, int gp, double m_deltaX)
{
    // 使用lambda参数实现升阶
    // 值得一提的是，在计算矩形波平移时，
    // 由于一开始过于锐利，所以无法准确计算 lambda，因此在前期计算效果很差
    double dif5, dif3;

    if (gp >= 2)
    {
        dif5 = (-uavemm + 5.0 * uavem - 10.0 * uave + 10.0 * uavep - 5.0 * uavepp + uaveppp);
        dif3 = (uavemm - 11.0 * uavem + 28.0 * uave - 28.0 * uavep + 11.0 * uavepp - uaveppp) / 6.0;
    }
    else
    {
        dif5 = (-uavemmm + 5.0 * uavemm - 10.0 * uavem + 10.0 * uave - 5.0 * uavep + uavepp);
        dif3 = (uavemmm - 11.0 * uavemm + 28.0 * uavem - 28.0 * uave + 11.0 * uavep - uavepp) / 6.0;
    }

    double l2h2(0);

    int sw = 0;
    if (fabs(dif3) < pow(m_deltaX, 4))
    // if (fabs(dif3) < 1e-2)
    {
        sw = 1;
        l2h2 = 0;
    }
    else
    {
        l2h2 = dif5 / dif3;
        if (fabs(l2h2) > 1)
            l2h2 = 1;
    }

    // l2h2 = 0.1;

    //  计算每个模板上的重构值
    double h0, h1, h2;

    switch (gp)
    {
    case 0:
        h0 = -1.0 / 6.0 * uavemm + 5.0 / 6.0 * uavem + 1.0 / 3.0 * uave;
        h1 = 1.0 / 3.0 * uavem + 5.0 / 6.0 * uave - 1.0 / 6.0 * uavep;
        h2 = 11.0 / 6.0 * uave - 7.0 / 6.0 * uavep + 1.0 / 3.0 * uavepp;
        break;
    case 1:
        h0 = (-1.0 / 60.0 - sqrt(5.0) / 20.0) * uavemm + (1.0 / 30.0 + sqrt(5.0) / 5.0) * uavem + (59.0 / 60.0 - 3.0 * sqrt(5.0) / 20.0) * uave;
        h1 = (-1.0 / 60.0 + sqrt(5.0) / 20.0) * uavem + (31.0 / 30.0) * uave + (-1.0 / 60.0 - sqrt(5.0) / 20.0) * uavep;
        h2 = (59.0 / 60.0 + 3.0 * sqrt(5.0) / 20) * uave + (1.0 / 30.0 - sqrt(5.0) / 5.0) * uavep + (-1.0 / 60.0 + sqrt(5.0) / 20.0) * uavepp;
        break;
    case 2:
        h0 = (-1.0 / 60.0 + sqrt(5.0) / 20.0) * uavemm + (1.0 / 30.0 - sqrt(5.0) / 5.0) * uavem + (59.0 / 60.0 + 3.0 * sqrt(5.0) / 20) * uave;
        h1 = (-1.0 / 60.0 - sqrt(5.0) / 20.0) * uavem + (31.0 / 30.0) * uave + (-1.0 / 60.0 + sqrt(5.0) / 20.0) * uavep;
        h2 = (59.0 / 60.0 - 3.0 * sqrt(5.0) / 20.0) * uave + (1.0 / 30.0 + sqrt(5.0) / 5.0) * uavep + (-1.0 / 60.0 - sqrt(5.0) / 20.0) * uavepp;
        break;
    case 3:
        h0 = 1.0 / 3.0 * uavemm - 7.0 / 6.0 * uavem + 11.0 / 6.0 * uave;
        h1 = -1.0 / 6.0 * uavem + 5.0 / 6.0 * uave + 1.0 / 3.0 * uavep;
        h2 = 1.0 / 3.0 * uave + 5.0 / 6.0 * uavep - 1.0 / 6.0 * uavepp;
        break;
    default:
        std::cerr << "Check the Gauss points for WENO reconstruction!" << std::endl;
        std::cin.get();
        exit(1);
    }

    /// 线性权重
    double d0, d1, d2;

    switch (gp)
    {
    case 0:
        d0 = 0.3 - 0.057142858 * l2h2 + 0.0071428571 * pow(l2h2, 2) - 0.00077200577 * pow(l2h2, 3);
        d1 = 0.6 + 0.078571429 * l2h2 - 0.0101190476 * pow(l2h2, 2) + 0.00112012987 * pow(l2h2, 3);
        d2 = 0.1 - 0.021428571 * l2h2 + 0.0029761905 * pow(l2h2, 2) - 0.00034812410 * pow(l2h2, 3);

        break;
    case 1:
        d0 = 0.16108042 - 0.035187607 * l2h2 + 0.0049466098 * pow(l2h2, 2) - 0.00058211525 * pow(l2h2, 3);
        d1 = 0.58636364 + 0.087692641 * l2h2 - 0.0120401515 * pow(l2h2, 2) + 0.00139436871 * pow(l2h2, 3);
        d2 = 0.25255594 - 0.052505034 * l2h2 + 0.0070935417 * pow(l2h2, 2) - 0.00081225346 * pow(l2h2, 3);

        break;
    case 2:
        d0 = 0.25255594 - 0.052505034 * l2h2 + 0.0070935417 * pow(l2h2, 2) - 0.00081225346 * pow(l2h2, 3);
        d1 = 0.58636364 + 0.087692641 * l2h2 - 0.0120401515 * pow(l2h2, 2) + 0.00139436871 * pow(l2h2, 3);
        d2 = 0.16108042 - 0.035187607 * l2h2 + 0.0049466098 * pow(l2h2, 2) - 0.00058211525 * pow(l2h2, 3);

        break;
    case 3:
        d0 = 0.1 - 0.021428571 * l2h2 + 0.0029761905 * pow(l2h2, 2) - 0.00034812410 * pow(l2h2, 3);
        d1 = 0.6 + 0.078571429 * l2h2 - 0.0101190476 * pow(l2h2, 2) + 0.00112012987 * pow(l2h2, 3);
        d2 = 0.3 - 0.057142858 * l2h2 + 0.0071428571 * pow(l2h2, 2) - 0.00077200577 * pow(l2h2, 3);

        break;
    default:
        std::cout << gp << std::endl;
        std::cout << "check the gauss points for weno reconstruction!" << std::endl;
        std::cin.get();
        exit(1);
    }

    // round to 8 digits
    // double factor = std::pow(10, 8);
    // d0 = std::round(d0 * factor) / factor;
    // d1 = std::round(d1 * factor) / factor;
    // d2 = std::round(d2 * factor) / factor;

    // double theta = 0.25;
    // double beta0 = theta * abs((1.0 - 0) * uavemm + (2.0 * 0 - 3.0) * uavem + (2.0 - 0) * uave) + abs(uavemm - 2.0 * uavem + uave);
    // double beta1 = theta * abs((1.0 - 1.0) * uavem + (2.0 * 1.0 - 3.0) * uave + (2.0 - 1.0) * uavep) + abs(uavem - 2.0 * uave + uavep);
    // double beta2 = theta * abs((1.0 - 2.0) * uave + (2.0 * 2.0 - 3.0) * uavep + (2.0 - 2.0) * uavepp) + abs(uave - 2.0 * uavep + uavepp);

    // double beta0 = 0.25 * pow(uavemm - 4 * uavem + 3.0 * uave, 2) + 13.0 / 12.0 * pow(uavemm - 2 * uavem + uave, 2);
    // double beta1 = 0.25 * pow(uavem - uavep, 2) + 13.0 / 12.0 * pow(uavem - 2 * uave + uavep, 2);
    // double beta2 = 0.25 * pow(3.0 * uave - 4 * uavep + uavepp, 2) + 13.0 / 12.0 * pow(uave - 2 * uavep + uavepp, 2);

    const double uave_max = std::max(std::max(std::max(uavemm, uavem), std::max(uave, uavep)), uavepp);
    const double uave_min = std::min(std::min(std::min(uavemm, uavem), std::min(uave, uavep)), uavepp);
    // // dimentionless
    uavemm = (uavemm - uave_min) / (uave_max - uave_min + 1e-20);
    uavem = (uavem - uave_min) / (uave_max - uave_min + 1e-20);
    uave = (uave - uave_min) / (uave_max - uave_min + 1e-20);
    uavep = (uavep - uave_min) / (uave_max - uave_min + 1e-20);
    uavepp = (uavepp - uave_min) / (uave_max - uave_min + 1e-20);

    // WENOEXP
    const double theta = 1;
    const double beta0 = theta * 1.0 / 2.0 * abs(uavemm - 4 * uavem + 3.0 * uave) + abs(uavemm - 2 * uavem + uave);
    const double beta1 = theta * 1.0 / 2.0 * abs(uavem - uavep) + abs(uavem - 2 * uave + uavep);
    const double beta2 = theta * 1.0 / 2.0 * abs(3.0 * uave - 4 * uavep + uavepp) + abs(uave - 2 * uavep + uavepp);
    const double tau = uavemm - 4.0 * uavem + 6.0 * uave - 4.0 * uavep + uavepp;
    const double epsilon = 1e-16;
    double w0 = d0 * (1.0 + 2 * pow(tau, 2.0) / (pow(beta0, 2.0) + epsilon));
    double w1 = d1 * (1.0 + 2 * pow(tau, 2.0) / (pow(beta1, 2.0) + epsilon));
    double w2 = d2 * (1.0 + 2 * pow(tau, 2.0) / (pow(beta2, 2.0) + epsilon));

    // wenoz
    // const double beta0 = 0.25 * pow(uavemm - 4 * uavem + 3.0 * uave, 2) + 13.0 / 12.0 * pow(uavemm - 2 * uavem + uave, 2);
    // const double beta1 = 0.25 * pow(uavem - uavep, 2) + 13.0 / 12.0 * pow(uavem - 2 * uave + uavep, 2);
    // const double beta2 = 0.25 * pow(3.0 * uave - 4 * uavep + uavepp, 2) + 13.0 / 12.0 * pow(uave - 2 * uavep + uavepp, 2);
    // const double eps(1.0e-10);
    // double tau = fabs(beta0 - beta2);
    // double w0 = d0 * (1 + tau / (beta0 + eps));
    // double w1 = d1 * (1 + tau / (beta1 + eps));
    // double w2 = d2 * (1 + tau / (beta2 + eps));

    const double S = w0 + w1 + w2;

    w0 /= S;
    w1 /= S;
    w2 /= S;

    // 重构
    double ph = w0 * h0 + w1 * h1 + w2 * h2;

    // if (sw == 1)
    // {
    //     switch (gp)
    //     {
    //     case 0:
    //         ph += -1.0 / 60.0 * dif5 * pow(m_deltaX, 5);
    //         break;
    //     case 1:
    //         ph += -385.0 * sqrt(5.0) / 90000.0 * dif5 * pow(m_deltaX, 5);
    //         break;
    //     case 2:
    //         ph += +385.0 * sqrt(5.0) / 90000.0 * dif5 * pow(m_deltaX, 5);
    //         break;
    //     case 3:
    //         ph += +1.0 / 60.0 * dif5 * pow(m_deltaX, 5);
    //         break;
    //     default:
    //         std::cout << "gp error" << std::endl;
    //         std::cin.get();
    //         break;
    //     }
    // }

    return ph;
}

inline double wenoExp5Adap2(double uavemmm, double uavemm, double uavem, double uave, double uavep, double uavepp, double uaveppp, int gp, double m_deltaX, double &pr)
{
    const double alpha1_ = 0;
    const double alpha2_ = 0.35;
    const double epsilonn = 1e-3;

    // choice 1
    const double beta0 = 13.0 / 12.0 * pow(uavemm - 2.0 * uavem + uave, 2.0) + 1.0 / 4.0 * pow(uavemm - 4.0 * uavem + 3.0 * uave, 2.0);
    const double beta1 = 13.0 / 12.0 * pow(uavem - 2.0 * uave + uavep, 2.0) + 1.0 / 4.0 * pow(uavem - uavep, 2.0);
    const double beta2 = 13.0 / 12.0 * pow(uave - 2.0 * uavep + uavepp, 2.0) + 1.0 / 4.0 * pow(3.0 * uave - 4.0 * uavep + uavepp, 2.0);
    const double alphaa0 = 1.0 / pow((epsilonn + beta0), 2.0);
    const double alphaa1 = 1.0 / pow((epsilonn + beta1), 2.0);
    const double alphaa2 = 1.0 / pow((epsilonn + beta2), 2.0);
    double sum_alphaa = alphaa0 + alphaa1 + alphaa2;
    double m = 1 - (alphaa0 / sum_alphaa) * (alphaa1 / sum_alphaa) * (alphaa2 / sum_alphaa) / pow(1.0 / 3.0, 3);

    const double k = 5;
    const double x0 = 0.1;
    const double g_m = pow(m, k) / (pow(m, k) + pow((x0 / (1 - x0)) * (1 - m), k));

    const double l2h2 = alpha1_ + alpha2_ * g_m;
    pr += l2h2;

    double h0(0), h1(0), h2(0);
    switch (gp)
    {
    case 0:
        h0 = uave / 3.0 + (5.0 * uavem) / 6.0 - uavemm / 6.0 + (l2h2 * uave) / 4.0 - (l2h2 * uavem) / 3.0 + (l2h2 * uavemm) / 12.0 - (271.0 * pow(l2h2, 2) * uave) / 240.0 + (271.0 * pow(l2h2, 2) * uavem) / 180.0 - (271.0 * pow(l2h2, 2) * uavemm) / 720.0;

        h1 = (5.0 * uave) / 6.0 + uavem / 3.0 - uavep / 6.0 + (l2h2 * uavem) / 12.0 - (l2h2 * uavep) / 12.0 - (19.0 * pow(l2h2, 2) * uavem) / 720.0 + (19.0 * pow(l2h2, 2) * uavep) / 720.0;

        h2 = (11.0 * uave) / 6.0 - (7.0 * uavep) / 6.0 + uavepp / 3.0 - (3.0 * l2h2 * uave) / 4.0 + l2h2 * uavep - (l2h2 * uavepp) / 4.0 + (207.0 * pow(l2h2, 2) * uave) / 80.0 - (69.0 * pow(l2h2, 2) * uavep) / 20.0 + (69.0 * pow(l2h2, 2) * uavepp) / 80.0;
        break;

    case 1:
        h0 = (59.0 * uave) / 60.0 + uavem / 30.0 - uavemm / 60.0 - (3.0 * pow(5.0, 0.5) * uave) / 20.0 + (pow(5.0, 0.5) * uavem) / 5.0 - (pow(5.0, 0.5) * uavemm) / 20.0 + (l2h2 * uave) / 20.0 - (l2h2 * uavem) / 15.0 + (l2h2 * uavemm) / 60.0 - (7.0 * pow(l2h2, 2) * uave) / 48.0 + (7.0 * pow(l2h2, 2) * uavem) / 36.0 - (7.0 * pow(l2h2, 2) * uavemm) / 144.0 + (9.0 * pow(5.0, 0.5) * l2h2 * uave) / 100.0 - (3.0 * pow(5.0, 0.5) * l2h2 * uavem) / 25.0 + (3.0 * pow(5.0, 0.5) * l2h2 * uavemm) / 100.0 - (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uave) / 30000.0 + (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavem) / 22500.0 - (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavemm) / 90000.0;

        h1 = (31.0 * uave) / 30.0 - uavem / 60.0 - uavep / 60.0 + (pow(5.0, 0.5) * uavem) / 20.0 - (pow(5.0, 0.5) * uavep) / 20.0 + (pow(5.0, 0.5) * l2h2 * uavem) / 50.0 - (pow(5.0, 0.5) * l2h2 * uavep) / 50.0 - (193.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavem) / 45000.0 + (193.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavep) / 45000.0;

        h2 = (59.0 * uave) / 60.0 + uavep / 30.0 - uavepp / 60.0 + (3.0 * pow(5.0, 0.5) * uave) / 20.0 - (pow(5.0, 0.5) * uavep) / 5.0 + (pow(5.0, 0.5) * uavepp) / 20.0 + (l2h2 * uave) / 20.0 - (l2h2 * uavep) / 15.0 + (l2h2 * uavepp) / 60.0 - (7.0 * pow(l2h2, 2) * uave) / 48.0 + (7.0 * pow(l2h2, 2) * uavep) / 36.0 - (7.0 * pow(l2h2, 2) * uavepp) / 144.0 - (9.0 * pow(5.0, 0.5) * l2h2 * uave) / 100.0 + (3.0 * pow(5.0, 0.5) * l2h2 * uavep) / 25.0 - (3.0 * pow(5.0, 0.5) * l2h2 * uavepp) / 100.0 + (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uave) / 30000.0 - (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavep) / 22500.0 + (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavepp) / 90000.0;
        break;
    case 2:
        h0 = (59.0 * uave) / 60.0 + uavem / 30.0 - uavemm / 60.0 + (3.0 * pow(5.0, 0.5) * uave) / 20.0 - (pow(5.0, 0.5) * uavem) / 5.0 + (pow(5.0, 0.5) * uavemm) / 20.0 + (l2h2 * uave) / 20.0 - (l2h2 * uavem) / 15.0 + (l2h2 * uavemm) / 60.0 - (7.0 * pow(l2h2, 2) * uave) / 48.0 + (7.0 * pow(l2h2, 2) * uavem) / 36.0 - (7.0 * pow(l2h2, 2) * uavemm) / 144.0 - (9.0 * pow(5.0, 0.5) * l2h2 * uave) / 100.0 + (3.0 * pow(5.0, 0.5) * l2h2 * uavem) / 25.0 - (3.0 * pow(5.0, 0.5) * l2h2 * uavemm) / 100.0 + (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uave) / 30000.0 - (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavem) / 22500.0 + (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavemm) / 90000.0;

        h1 = (31.0 * uave) / 30.0 - uavem / 60.0 - uavep / 60.0 - (pow(5.0, 0.5) * uavem) / 20.0 + (pow(5.0, 0.5) * uavep) / 20.0 - (pow(5.0, 0.5) * l2h2 * uavem) / 50.0 + (pow(5.0, 0.5) * l2h2 * uavep) / 50.0 + (193.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavem) / 45000.0 - (193.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavep) / 45000.0;

        h2 = (59.0 * uave) / 60.0 + uavep / 30.0 - uavepp / 60.0 - (3.0 * pow(5.0, 0.5) * uave) / 20.0 + (pow(5.0, 0.5) * uavep) / 5.0 - (pow(5.0, 0.5) * uavepp) / 20.0 + (l2h2 * uave) / 20.0 - (l2h2 * uavep) / 15.0 + (l2h2 * uavepp) / 60.0 - (7.0 * pow(l2h2, 2) * uave) / 48.0 + (7.0 * pow(l2h2, 2) * uavep) / 36.0 - (7.0 * pow(l2h2, 2) * uavepp) / 144.0 + (9.0 * pow(5.0, 0.5) * l2h2 * uave) / 100.0 - (3.0 * pow(5.0, 0.5) * l2h2 * uavep) / 25.0 + (3.0 * pow(5.0, 0.5) * l2h2 * uavepp) / 100.0 - (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uave) / 30000.0 + (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavep) / 22500.0 - (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavepp) / 90000.0;
        break;

    case 3:
        h0 = (11.0 * uave) / 6.0 - (7.0 * uavem) / 6.0 + uavemm / 3.0 - (3.0 * l2h2 * uave) / 4.0 + l2h2 * uavem - (l2h2 * uavemm) / 4.0 + (207.0 * pow(l2h2, 2) * uave) / 80.0 - (69.0 * pow(l2h2, 2) * uavem) / 20.0 + (69.0 * pow(l2h2, 2) * uavemm) / 80.0;

        h1 = (5.0 * uave) / 6.0 - uavem / 6.0 + uavep / 3.0 - (l2h2 * uavem) / 12.0 + (l2h2 * uavep) / 12.0 + (19.0 * pow(l2h2, 2) * uavem) / 720.0 - (19.0 * pow(l2h2, 2) * uavep) / 720.0;

        h2 = uave / 3.0 + (5.0 * uavep) / 6.0 - uavepp / 6.0 + (l2h2 * uave) / 4.0 - (l2h2 * uavep) / 3.0 + (l2h2 * uavepp) / 12.0 - (271.0 * pow(l2h2, 2) * uave) / 240.0 + (271.0 * pow(l2h2, 2) * uavep) / 180.0 - (271.0 * pow(l2h2, 2) * uavepp) / 720.0;
        break;

    default:
        std::cout << "gp error" << std::endl;
        std::cin.get();
        break;
    }

    double d0(0), d1(0), d2(0);
    switch (gp)
    {
    case 0:
        d0 = (3.0 * l2h2) / 20.0 - (523.0 * pow(l2h2, 2)) / 1200.0 + 3.0 / 10.0;
        d1 = (111.0 * pow(l2h2, 2)) / 200.0 - (9.0 * l2h2) / 40.0 + 3.0 / 5.0;
        d2 = (3.0 * l2h2) / 40.0 - (143.0 * pow(l2h2, 2)) / 1200.0 + 1.0 / 10.0;
        break;

    case 1:
        d0 = (289.0 * l2h2) / 2420.0 - (39.0 * pow(5.0, 0.5) * l2h2) / 6050.0 - (9.0 * pow(5.0, 0.5)) / 440.0 + (3883939.0 * pow(5.0, 0.5) * pow(l2h2, 2)) / 119790000.0 - (1127293.0 * pow(l2h2, 2)) / 3993000.0 + 91.0 / 440.0;
        d1 = (1127293.0 * pow(l2h2, 2)) / 1996500.0 - (289.0 * l2h2) / 1210.0 + 129.0 / 220.0;
        d2 = (289.0 * l2h2) / 2420.0 + (39.0 * pow(5.0, 0.5) * l2h2) / 6050.0 + (9.0 * pow(5.0, 0.5)) / 440.0 - (3883939.0 * pow(5.0, 0.5) * pow(l2h2, 2)) / 119790000.0 - (1127293.0 * pow(l2h2, 2)) / 3993000.0 + 91.0 / 440.0;
        break;

    case 2:
        d0 = (289.0 * l2h2) / 2420.0 + (39.0 * pow(5.0, 0.5) * l2h2) / 6050.0 + (9.0 * pow(5.0, 0.5)) / 440.0 - (3883939.0 * pow(5.0, 0.5) * pow(l2h2, 2)) / 119790000.0 - (1127293.0 * pow(l2h2, 2)) / 3993000.0 + 91.0 / 440.0;
        d1 = (1127293.0 * pow(l2h2, 2)) / 1996500.0 - (289.0 * l2h2) / 1210.0 + 129.0 / 220.0;
        d2 = (289.0 * l2h2) / 2420.0 - (39.0 * pow(5.0, 0.5) * l2h2) / 6050.0 - (9.0 * pow(5.0, 0.5)) / 440.0 + (3883939.0 * pow(5.0, 0.5) * pow(l2h2, 2)) / 119790000.0 - (1127293.0 * pow(l2h2, 2)) / 3993000.0 + 91.0 / 440.0;
        break;

    case 3:
        d0 = (3.0 * l2h2) / 40.0 - (143.0 * pow(l2h2, 2)) / 1200.0 + 1.0 / 10.0;
        d1 = (111.0 * pow(l2h2, 2)) / 200.0 - (9.0 * l2h2) / 40.0 + 3.0 / 5.0;
        d2 = (3.0 * l2h2) / 20.0 - (523.0 * pow(l2h2, 2)) / 1200.0 + 3.0 / 10.0;
        break;

    default:
        std::cout << "gp error" << std::endl;
        std::cin.get();
        break;
    }

    const double epsilon = 1e-6;
    double alpha0 = d0 / pow((epsilon + beta0), 2.0);
    double alpha1 = d1 / pow((epsilon + beta1), 2.0);
    double alpha2 = d2 / pow((epsilon + beta2), 2.0);

    const double sumAlpha = alpha0 + alpha1 + alpha2;
    const double omega0 = alpha0 / sumAlpha;
    const double omega1 = alpha1 / sumAlpha;
    const double omega2 = alpha2 / sumAlpha;

    // final reconstruction
    const double ph = omega0 * h0 + omega1 * h1 + omega2 * h2;

    return ph;

    // return ph * (u_max - u_min) + u_min;
}
inline double wenoExp5Adap1(double uavemmm, double uavemm, double uavem, double uave, double uavep, double uavepp, double uaveppp, int gp, double m_deltaX, double &pr)
{

    const double beta0 = 13.0 / 12.0 * pow(uavemm - 2.0 * uavem + uave, 2.0) + 1.0 / 4.0 * pow(uavemm - 4.0 * uavem + 3.0 * uave, 2.0);
    const double beta1 = 13.0 / 12.0 * pow(uavem - 2.0 * uave + uavep, 2.0) + 1.0 / 4.0 * pow(uavem - uavep, 2.0);
    const double beta2 = 13.0 / 12.0 * pow(uave - 2.0 * uavep + uavepp, 2.0) + 1.0 / 4.0 * pow(3.0 * uave - 4.0 * uavep + uavepp, 2.0);

    const double epsilonn = 1e-3;

    const double alphaa0 = 1.0 / 3.0 / pow((epsilonn + beta0), 2.0);
    const double alphaa1 = 1.0 / 3.0 / pow((epsilonn + beta1), 2.0);
    const double alphaa2 = 1.0 / 3.0 / pow((epsilonn + beta2), 2.0);
    const double eta0 = abs(alphaa0 / (alphaa0 + alphaa1 + alphaa2));
    const double eta1 = abs(alphaa1 / (alphaa0 + alphaa1 + alphaa2));
    const double eta2 = abs(alphaa2 / (alphaa0 + alphaa1 + alphaa2));
    const double theta = 1 - 27 * eta0 * eta1 * eta2;

    const double x0 = 0.1;
    const double k = 10;

    const double g_m = pow(theta, k) / (pow(theta, k) + pow((x0 / (1.0 - x0)) * (1.0 - theta), k));

    double l2h2;

    const double GM = 1e-2;

    if (g_m < GM)
    {
        double dif5 = (-uavemm + 5.0 * uavem - 10.0 * uave + 10.0 * uavep - 5.0 * uavepp + uaveppp) ;
        double dif3 = (uavemm - 11.0 * uavem + 28.0 * uave - 28.0 * uavep + 11.0 * uavepp - uaveppp) / (6.0 * pow(m_deltaX, 3.0));

        if (gp >= 2)
        {
            dif5 = (-uavemm + 5.0 * uavem - 10.0 * uave + 10.0 * uavep - 5.0 * uavepp + uaveppp)/ pow(m_deltaX, 5.0);
            dif3 = (uavemm - 11.0 * uavem + 28.0 * uave - 28.0 * uavep + 11.0 * uavepp - uaveppp) / 6.0/ pow(m_deltaX, 3.0);
        }
        else
        {
            dif5 = (-uavemmm + 5.0 * uavemm - 10.0 * uavem + 10.0 * uave - 5.0 * uavep + uavepp)/ pow(m_deltaX, 5.0);
            dif3 = (uavemmm - 11.0 * uavemm + 28.0 * uavem - 28.0 * uave + 11.0 * uavep - uavepp) / 6.0/ pow(m_deltaX, 3.0);
        }

        double L2H2_improve;
        L2H2_improve = -1.0 / 8.0 * dif5 / dif3 * m_deltaX * m_deltaX;

        // L2H2_improve = -1.0 / 8.0 * (-4 * M_PI * M_PI) * m_deltaX * m_deltaX;

        if ((std::abs(L2H2_improve) > 1e-2) || isnan(L2H2_improve))
            l2h2 = 0;
        else
            l2h2 = L2H2_improve;

        if (isnan(l2h2))
        {
            std::cout << dif3 << std::endl;
            std::cin.get();
        }

        pr += l2h2;
    }
    else
    {
        /* discontinuous region */
        const double alpha1_ = 0.0;
        const double alpha2_ = 0.35;

        l2h2 = alpha1_ + alpha2_ * g_m;
        pr += l2h2;
    }

    double h0(0), h1(0), h2(0);
    switch (gp)
    {
    case 0:
        h0 = uave / 3.0 + (5.0 * uavem) / 6.0 - uavemm / 6.0 + (l2h2 * uave) / 4.0 - (l2h2 * uavem) / 3.0 + (l2h2 * uavemm) / 12.0 - (271.0 * pow(l2h2, 2) * uave) / 240.0 + (271.0 * pow(l2h2, 2) * uavem) / 180.0 - (271.0 * pow(l2h2, 2) * uavemm) / 720.0;

        h1 = (5.0 * uave) / 6.0 + uavem / 3.0 - uavep / 6.0 + (l2h2 * uavem) / 12.0 - (l2h2 * uavep) / 12.0 - (19.0 * pow(l2h2, 2) * uavem) / 720.0 + (19.0 * pow(l2h2, 2) * uavep) / 720.0;

        h2 = (11.0 * uave) / 6.0 - (7.0 * uavep) / 6.0 + uavepp / 3.0 - (3.0 * l2h2 * uave) / 4.0 + l2h2 * uavep - (l2h2 * uavepp) / 4.0 + (207.0 * pow(l2h2, 2) * uave) / 80.0 - (69.0 * pow(l2h2, 2) * uavep) / 20.0 + (69.0 * pow(l2h2, 2) * uavepp) / 80.0;
        break;

    case 1:
        h0 = (59.0 * uave) / 60.0 + uavem / 30.0 - uavemm / 60.0 - (3.0 * pow(5.0, 0.5) * uave) / 20.0 + (pow(5.0, 0.5) * uavem) / 5.0 - (pow(5.0, 0.5) * uavemm) / 20.0 + (l2h2 * uave) / 20.0 - (l2h2 * uavem) / 15.0 + (l2h2 * uavemm) / 60.0 - (7.0 * pow(l2h2, 2) * uave) / 48.0 + (7.0 * pow(l2h2, 2) * uavem) / 36.0 - (7.0 * pow(l2h2, 2) * uavemm) / 144.0 + (9.0 * pow(5.0, 0.5) * l2h2 * uave) / 100.0 - (3.0 * pow(5.0, 0.5) * l2h2 * uavem) / 25.0 + (3.0 * pow(5.0, 0.5) * l2h2 * uavemm) / 100.0 - (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uave) / 30000.0 + (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavem) / 22500.0 - (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavemm) / 90000.0;

        h1 = (31.0 * uave) / 30.0 - uavem / 60.0 - uavep / 60.0 + (pow(5.0, 0.5) * uavem) / 20.0 - (pow(5.0, 0.5) * uavep) / 20.0 + (pow(5.0, 0.5) * l2h2 * uavem) / 50.0 - (pow(5.0, 0.5) * l2h2 * uavep) / 50.0 - (193.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavem) / 45000.0 + (193.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavep) / 45000.0;

        h2 = (59.0 * uave) / 60.0 + uavep / 30.0 - uavepp / 60.0 + (3.0 * pow(5.0, 0.5) * uave) / 20.0 - (pow(5.0, 0.5) * uavep) / 5.0 + (pow(5.0, 0.5) * uavepp) / 20.0 + (l2h2 * uave) / 20.0 - (l2h2 * uavep) / 15.0 + (l2h2 * uavepp) / 60.0 - (7.0 * pow(l2h2, 2) * uave) / 48.0 + (7.0 * pow(l2h2, 2) * uavep) / 36.0 - (7.0 * pow(l2h2, 2) * uavepp) / 144.0 - (9.0 * pow(5.0, 0.5) * l2h2 * uave) / 100.0 + (3.0 * pow(5.0, 0.5) * l2h2 * uavep) / 25.0 - (3.0 * pow(5.0, 0.5) * l2h2 * uavepp) / 100.0 + (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uave) / 30000.0 - (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavep) / 22500.0 + (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavepp) / 90000.0;
        break;
    case 2:
        h0 = (59.0 * uave) / 60.0 + uavem / 30.0 - uavemm / 60.0 + (3.0 * pow(5.0, 0.5) * uave) / 20.0 - (pow(5.0, 0.5) * uavem) / 5.0 + (pow(5.0, 0.5) * uavemm) / 20.0 + (l2h2 * uave) / 20.0 - (l2h2 * uavem) / 15.0 + (l2h2 * uavemm) / 60.0 - (7.0 * pow(l2h2, 2) * uave) / 48.0 + (7.0 * pow(l2h2, 2) * uavem) / 36.0 - (7.0 * pow(l2h2, 2) * uavemm) / 144.0 - (9.0 * pow(5.0, 0.5) * l2h2 * uave) / 100.0 + (3.0 * pow(5.0, 0.5) * l2h2 * uavem) / 25.0 - (3.0 * pow(5.0, 0.5) * l2h2 * uavemm) / 100.0 + (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uave) / 30000.0 - (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavem) / 22500.0 + (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavemm) / 90000.0;

        h1 = (31.0 * uave) / 30.0 - uavem / 60.0 - uavep / 60.0 - (pow(5.0, 0.5) * uavem) / 20.0 + (pow(5.0, 0.5) * uavep) / 20.0 - (pow(5.0, 0.5) * l2h2 * uavem) / 50.0 + (pow(5.0, 0.5) * l2h2 * uavep) / 50.0 + (193.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavem) / 45000.0 - (193.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavep) / 45000.0;

        h2 = (59.0 * uave) / 60.0 + uavep / 30.0 - uavepp / 60.0 - (3.0 * pow(5.0, 0.5) * uave) / 20.0 + (pow(5.0, 0.5) * uavep) / 5.0 - (pow(5.0, 0.5) * uavepp) / 20.0 + (l2h2 * uave) / 20.0 - (l2h2 * uavep) / 15.0 + (l2h2 * uavepp) / 60.0 - (7.0 * pow(l2h2, 2) * uave) / 48.0 + (7.0 * pow(l2h2, 2) * uavep) / 36.0 - (7.0 * pow(l2h2, 2) * uavepp) / 144.0 + (9.0 * pow(5.0, 0.5) * l2h2 * uave) / 100.0 - (3.0 * pow(5.0, 0.5) * l2h2 * uavep) / 25.0 + (3.0 * pow(5.0, 0.5) * l2h2 * uavepp) / 100.0 - (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uave) / 30000.0 + (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavep) / 22500.0 - (10939.0 * pow(5.0, 0.5) * pow(l2h2, 2) * uavepp) / 90000.0;
        break;

    case 3:
        h0 = (11.0 * uave) / 6.0 - (7.0 * uavem) / 6.0 + uavemm / 3.0 - (3.0 * l2h2 * uave) / 4.0 + l2h2 * uavem - (l2h2 * uavemm) / 4.0 + (207.0 * pow(l2h2, 2) * uave) / 80.0 - (69.0 * pow(l2h2, 2) * uavem) / 20.0 + (69.0 * pow(l2h2, 2) * uavemm) / 80.0;

        h1 = (5.0 * uave) / 6.0 - uavem / 6.0 + uavep / 3.0 - (l2h2 * uavem) / 12.0 + (l2h2 * uavep) / 12.0 + (19.0 * pow(l2h2, 2) * uavem) / 720.0 - (19.0 * pow(l2h2, 2) * uavep) / 720.0;

        h2 = uave / 3.0 + (5.0 * uavep) / 6.0 - uavepp / 6.0 + (l2h2 * uave) / 4.0 - (l2h2 * uavep) / 3.0 + (l2h2 * uavepp) / 12.0 - (271.0 * pow(l2h2, 2) * uave) / 240.0 + (271.0 * pow(l2h2, 2) * uavep) / 180.0 - (271.0 * pow(l2h2, 2) * uavepp) / 720.0;
        break;

    default:
        std::cout << "gp error" << std::endl;
        std::cin.get();
        break;
    }

    double d0(0), d1(0), d2(0);
    switch (gp)
    {
    case 0:
        d0 = - (4721.0*pow(l2h2,2))/8400.0 + (11.0*l2h2)/20.0 + 3.0/10.0;
        d1 = (243.0*pow(l2h2,2))/350.0 - (33.0*l2h2)/40.0 + 3.0/5.0;
        d2 = - (1111.0*pow(l2h2,2))/8400.0 + (11.0*l2h2)/40.0 + 1.0/10.0;
        break;

    case 1:
        d0 = (2829.0*l2h2)/6050.0 - (9.0*sqrt(5.0))/440.0 - (12064089.0*pow(l2h2,2))/37268000.0 - (5383.0*sqrt(5.0)*l2h2)/181500.0 + (74574457.0*sqrt(5.0)*pow(l2h2,2))/1677060000.0 + 91.0/440.0;
        d1 = (12064089.0*pow(l2h2,2))/18634000.0 - (2829.0*l2h2)/3025.0 + 129.0/220.0;
        d2 = (9.0*sqrt(5.0))/440.0 + (2829.0*l2h2)/6050.0 - (12064089.0*pow(l2h2,2))/37268000.0 + (5383.0*sqrt(5.0)*l2h2)/181500.0 - (74574457.0*sqrt(5.0)*pow(l2h2,2))/1677060000.0 + 91.0/440.0;
        break;

    case 2:
        d0 =(9.0*sqrt(5.0))/440.0 + (2829.0*l2h2)/6050.0 - (12064089.0*pow(l2h2,2))/37268000.0 + (5383.0*sqrt(5.0)*l2h2)/181500.0 - (74574457.0*sqrt(5.0)*pow(l2h2,2))/1677060000.0 + 91.0/440.0;
        d1 = (12064089.0*pow(l2h2,2))/18634000.0 - (2829.0*l2h2)/3025.0 + 129.0/220.0;
        d2 = (2829.0*l2h2)/6050.0 - (9.0*sqrt(5.0))/440.0 - (12064089.0*pow(l2h2,2))/37268000.0 - (5383.0*sqrt(5.0)*l2h2)/181500.0 + (74574457.0*sqrt(5.0)*pow(l2h2,2))/1677060000.0 + 91.0/440.0;
        break;

    case 3:
        d0 = - (1111.0*pow(l2h2,2))/8400.0 + (11.0*l2h2)/40.0 + 1.0/10.0;
        d1 = (243.0*pow(l2h2,2))/350.0 - (33.0*l2h2)/40.0 + 3.0/5.0;
        d2 = - (4721.0*pow(l2h2,2))/8400.0 + (11.0*l2h2)/20.0 + 3.0/10.0;
        break;

    default:
        std::cout << "gp error" << std::endl;
        std::cin.get();
        break;
    }

    double alpha0, alpha1, alpha2;

    if (g_m < GM)
    {
        const double theta_new = 0.25;
        const double beta0_new = theta_new * 0.5 * std::abs(uavemm - 4.0 * uavem + 3.0 * uave) + std::abs(uavemm - 2.0 * uavem + uave);
        const double beta1_new = theta_new * 0.5 * std::abs(uavem - uavep) + std::abs(uavem - 2.0 * uave + uavep);
        const double beta2_new = theta_new * 0.5 * std::abs(3.0 * uave - 4.0 * uavep + uavepp) + std::abs(uave - 2.0 * uavep + uavepp);
        const double tau = uavemm - 4.0 * uavem + 6.0 * uave - 4.0 * uavep + uavepp;
        const double epsilon = 1e-20;

        alpha0 = d0 * (1.0 + pow(tau, 2.0) / (pow(beta0_new, 2.0) + epsilon));
        alpha1 = d1 * (1.0 + pow(tau, 2.0) / (pow(beta1_new, 2.0) + epsilon));
        alpha2 = d2 * (1.0 + pow(tau, 2.0) / (pow(beta2_new, 2.0) + epsilon));
    }
    else
    {
        const double epsilon = 1e-6;
        alpha0 = d0 / pow(epsilon + beta0, 2.0);
        alpha1 = d1 / pow(epsilon + beta1, 2.0);
        alpha2 = d2 / pow(epsilon + beta2, 2.0);
    }

    const double sumAlpha = alpha0 + alpha1 + alpha2;
    const double omega0 = alpha0 / sumAlpha;
    const double omega1 = alpha1 / sumAlpha;
    const double omega2 = alpha2 / sumAlpha;

    // final reconstruction
    const double ph = omega0 * h0 + omega1 * h1 + omega2 * h2;

    // const double ph = alpha0 * h0 + alpha1 * h1 + alpha2 * h2;

    return ph;

    // return ph * (u_max - u_min) + u_min;
}

#endif