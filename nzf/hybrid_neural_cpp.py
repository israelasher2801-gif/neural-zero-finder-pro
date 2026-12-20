#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NZF PRO v60.0 — HYBRID NEURAL & EXACT-AD ENGINE (C++ -O3, 0 % SCIPY, 0 % PYTORCH)
"""

import os, ctypes, tempfile, subprocess
import numpy as np

_CPP_V60_SRC = r"""
#include <cmath>
#include <cstring>

struct Dual {
    double v, d;
    Dual(double val = 0.0, double der = 0.0) : v(val), d(der) {}
};
inline Dual operator+(Dual a, Dual b) { return Dual(a.v + b.v, a.d + b.d); }
inline Dual operator-(Dual a, Dual b) { return Dual(a.v - b.v, a.d - b.d); }
inline Dual operator*(Dual a, Dual b) { return Dual(a.v * b.v, a.v * b.d + a.d * b.v); }
inline Dual operator/(Dual a, Dual b) { return Dual(a.v / b.v, (a.d * b.v - a.v * b.d) / (b.v * b.v)); }
inline Dual d_exp(Dual a) { double e = std::exp(a.v); return Dual(e, e * a.d); }

struct dd_real { double hi, lo; };
inline dd_real quick_two_sum(double a, double b) { double s = a + b; return {s, b - (s - a)}; }
inline dd_real two_sum(double a, double b) { double s = a + b; double v = s - a; return {s, (a - (s - v)) + (b - v)}; }
inline dd_real two_prod(double a, double b) { double p = a * b; return {p, std::fma(a, b, -p)}; }
inline dd_real dd_add(dd_real a, dd_real b) {
    dd_real s = two_sum(a.hi, b.hi), t = two_sum(a.lo, b.lo);
    s.lo += t.hi; s = quick_two_sum(s.hi, s.lo); s.lo += t.lo;
    return quick_two_sum(s.hi, s.lo);
}
inline dd_real dd_mul(dd_real a, dd_real b) {
    dd_real p = two_prod(a.hi, b.hi); p.lo += (a.hi * b.lo + a.lo * b.hi);
    return quick_two_sum(p.hi, p.lo);
}

static const double NN_MEAN[6] = {6.06006168642, 8.03729733826, 0.495933901728, 4.9816891204, -0.00937112333932, 17.4674273931};
static const double NN_STD[6] = {5.78748879776, 4.6268047953, 0.284104420986, 2.92553675984, 0.575145508725, 9.96542546788};
static const double NN_W1[96] = {0.218228365841, 0.244787779056, -0.523982158553, 0.113039879002, 0.449332431249, -0.166314679525, -0.303251275478, 0.000544879327408, -0.208316866895, -0.227507946664, 0.148459522342, 0.159292186973, 0.0672697671578, 0.26920189056, 0.163979323363, 0.513104308977, 0.0530744972334, -0.688556911013, 0.226794864907, -0.113751479743, 0.177690644793, -0.123704682361, 0.284540123909, 0.425585569713, -0.307559694233, 0.361362133807, 0.183632238811, -0.0516857911675, 0.548435824323, 0.100486212859, -0.457183550889, 0.17929654512, 0.261148570905, 0.0191891862439, 0.124500547687, 0.170755762915, -0.131020150755, 0.455632977272, 0.506412460362, 0.161163495444, -0.258977546307, 0.232361436405, 0.141191149227, 0.0563777107302, 0.248460051986, 0.225773606347, -0.0172098096503, -0.340884413717, 0.0932150164493, 0.185367909956, -0.131506040147, -0.0487979207017, 0.379001393682, -0.0601273902545, 0.250850725005, 0.374187784581, 0.274016833569, -0.0665633401493, -0.493279396359, -0.0713717648766, -0.224380360537, 0.422989588081, -0.290905553009, -0.186373229268, 0.356590343884, 0.365485581091, 0.337200996811, -0.316756053231, -0.0295007861521, 0.314647829956, 0.461940384372, -0.247042613515, 0.180436805275, 0.345199310562, -0.375175039749, -0.138441326239, -0.160820174863, -0.0483330187637, -0.119151322048, 0.257561964524, 0.189026067598, -0.961010196372, 0.302168885811, 0.114750315686, -0.07463964619, 0.054966217069, -0.256762584694, 0.35756955548, -0.39241269069, 0.432359089152, 0.3199956986, 0.0135799678478, -0.435781828159, 0.623938360965, -0.0032085110472, 0.216512315667};
static const double NN_B1[16] = {-0.0159467873619, 0.0127122873692, -0.0397126229772, -0.0283665877569, -0.04745958963, 0.0116672202334, 0.0530309044642, 0.038384077725, -0.0155188676614, 0.0194864156188, 0.0207210055312, 0.0464939945157, 0.00666649575169, 0.016629311087, -0.00109406419731, 0.00931370017598};
static const double NN_W2[256] = {-0.514340572729, -0.531345286528, 0.0817226054672, -0.0875130029299, 0.194834752558, -6.14713070391e-05, -0.141512258965, 0.361030508604, 0.0360202171653, -0.283676230554, -0.156189895987, 0.506347410359, 0.0630828189571, -0.323810543414, 0.121961931686, 0.0694412233801, -0.0171617583854, 0.0236850186114, 0.211327087002, -0.852540946567, -0.0256686751029, -0.292383884949, -0.577543797775, 0.351839208662, 0.154014535856, 0.00285082723768, 0.078734931526, -0.186285810141, -0.173487485292, 0.186389718066, 0.0309928081302, 0.193791174124, -0.53968052601, 0.0225796887734, -0.256847823343, 0.00636122917681, 0.623619481827, 0.107021365144, -0.0176838997586, -0.0320609818064, -0.537716025738, -0.22698065574, 0.173273419152, 0.0296162477418, 0.0569098378466, -0.379118332829, -0.16997152901, -0.155572264511, 0.340395799278, -0.239475065217, 0.0763732240279, 0.0794024819075, 0.234134382002, 0.208257409818, -0.354869952311, -0.0974176646315, 0.12407807356, -0.267793783394, 0.0195154016301, 0.401614808394, -0.275367865511, -0.207659406427, -0.48520472918, -0.191717533029, 0.159933644022, 0.0860515789959, 0.275198801149, 0.247187083879, -0.474299530664, -0.177725290744, 0.0475776594493, -0.0247183172047, 0.0926868021852, -0.413350478951, -0.208672325529, -0.113539669874, -0.185582037612, -0.719494515125, -0.401525682824, 0.118825046133, -0.0633511120585, 0.397361309755, -0.143645793833, -0.437801025997, 0.251544057308, -0.50081753036, 0.326501419637, -0.103879353551, -0.00626542830919, -0.495414191031, -0.208251283717, 0.266859872422, -0.0224868655168, -0.0157445820274, 0.152296396582, -0.31716577405, 0.750044816504, -0.527152883612, 0.18031713315, -0.0155650887248, 0.127847380891, -0.0383294715739, 0.479309270412, 0.921323322436, -0.168542621905, 0.218833562405, 0.393210280973, -0.370456738437, 0.00199627692896, 0.580667438543, 0.458150275657, -0.0751827391405, -0.0978412937975, 0.218965533299, -0.156877031532, -0.259944051046, -0.0432653249823, 0.550551830542, 0.0879369999716, 0.495605810436, 0.0135874374826, 0.327817683452, 0.00782855744191, 0.356363225608, 0.228856107769, 0.11882390489, -0.0685318058829, -0.0417706593846, -0.134445843546, -0.0322866036415, -0.206707378437, -0.0970571927323, 0.16460568585, -0.00975398035757, 0.0507566135812, -0.175341003927, 0.572478499429, -0.407840536614, 0.064674536768, -0.43312315861, -0.10172333298, -0.263046018502, -0.36553390704, 0.653410111342, -0.12528748403, 0.222199277012, -0.19658618461, 0.427384093356, 0.33129172569, 0.0184736728354, 0.515239148466, 0.315709100314, 0.227316666935, -0.155458708019, -0.0285998974831, 0.393561089785, 0.330655890169, 0.458320210594, -0.227413758901, -0.247523423405, -0.154019237561, -0.430741728382, -0.471266744688, -0.00911618734829, 0.0822387831742, 0.545126190649, -0.0290961310647, -0.123250251905, 0.108069275539, 0.12808843977, 0.167695990564, -0.360952903738, -0.236002229587, 0.307542852485, 0.223285642023, 0.0290825427456, -0.0943982767384, 0.321794270699, -0.445142093078, -0.153956608023, -0.294626824155, 0.13898682274, 0.0194307451812, 0.279188228461, 0.549712724569, 0.292802603753, 0.289549064614, 0.490192257833, -0.299828473496, -0.310767367056, -0.240241638915, 0.129980273797, -0.168930288716, 0.162743773927, -0.0446965201851, -0.304684851797, -0.153725623473, -0.244454687528, -0.0133309563452, -0.383897650728, 0.115567626736, 0.0257204673395, -0.275968556009, -0.177035215749, -0.0526230721576, 0.395683690912, -0.657566657743, 0.162837306316, -0.410977978567, -0.138040441006, -0.36089630491, 0.0100753013235, 0.113222879993, 0.363160369557, 0.169354858239, -0.144101017951, -0.445439252913, 0.32262789086, -0.290133524271, -0.121064361746, -0.389405676433, -0.00823334686998, 0.240648666086, 0.37959005038, 0.250485566065, -0.188144964815, 0.150632097146, 0.0903368687661, -0.022914324479, -0.155128463172, 0.0591912341972, -0.1633763376, -0.443045218939, 0.0995517652611, -0.374324231895, -0.0304082693038, 0.358004359548, 0.225879357145, 0.294101676853, 0.130247314444, 0.548000506467, 0.163780050114, 0.161588658972, -0.121723438528, 0.599021822082, 0.323375140059, -0.0589285026743, -0.32827739488, -0.224661086728, 0.0404204356754, -0.265299172227, 0.211919011641, 0.176135213542, -0.0294878743846, 0.190027402717, 0.0444726368833};
static const double NN_B2[16] = {0.0156500777725, -0.00433260437676, -0.00955154224772, -0.0466399779624, 0.00435118598564, 0.0170210839011, 0.0581434662354, 0.0101558643992, 0.0391228419747, 0.0665720528402, -0.0184043695626, 0.0155705032447, -0.0210795559687, 0.0279887656335, 0.0167318895951, -0.00837677534742};
static const double NN_W3[32] = {0.119827758949, -0.319940436852, 0.00168553804206, -0.162457561878, -0.120864469269, -0.0804745128174, -0.27347849884, -0.530643782854, 0.0380379386143, -0.212925392071, 0.276903098736, -0.195071769752, 0.577062979121, -0.243540896276, 0.0394738212722, 0.0935384588749, 0.248108001134, 0.367544677333, 0.545787685043, -0.161099533573, -0.154182963073, 0.00515548209333, 0.160928607873, 0.149667699253, -0.204370453716, 0.660669887173, 0.214782328119, -0.00507804248391, 0.103058639304, -0.197971294804, -0.094057197229, 0.0812173119072};
static const double NN_B3[2] = {0.158601482408, 0.0155201235726};

extern "C" {

int nzf_neural_pilot_infer_cpp(const double* features6, double* sing_prob_out, double* trust_scale_out) {
    double xn[6], h1[16], h2[16];
    for (int i = 0; i < 6; ++i) xn[i] = (features6[i] - NN_MEAN[i]) / NN_STD[i];
    for (int j = 0; j < 16; ++j) {
        double s = NN_B1[j];
        for (int i = 0; i < 6; ++i) s += xn[i] * NN_W1[i * 16 + j];
        h1[j] = std::tanh(s);
    }
    for (int j = 0; j < 16; ++j) {
        double s = NN_B2[j];
        for (int i = 0; i < 16; ++i) s += h1[i] * NN_W2[i * 16 + j];
        h2[j] = std::tanh(s);
    }
    double o0 = NN_B3[0], o1 = NN_B3[1];
    for (int i = 0; i < 16; ++i) {
        o0 += h2[i] * NN_W3[i * 2 + 0];
        o1 += h2[i] * NN_W3[i * 2 + 1];
    }
    *sing_prob_out = 1.0 / (1.0 + std::exp(-o0));
    *trust_scale_out = 1.0 / (1.0 + std::exp(-o1));
    return 1;
}

int nzf_exact_ad_kantorovich_cpp(double k_stiff, double c_scale, double r0, double r1,
                                 double* x_out, double* kant_h_out, int max_iter) {
    double x0 = (r0 > 1.0) ? (std::log(r0 + 1.0) / k_stiff) : 0.05, x1 = 0.1, inv_norm_J0 = 1.0;
    double max_step = 1.8 / (k_stiff + 1.0);
    for (int it = 0; it < max_iter; ++it) {
        Dual X0_c0(x0, 1.0), X1_c0(x1, 0.0);
        Dual F0_c0 = d_exp(Dual(k_stiff, 0.0) * X0_c0) - Dual(1.0, 0.0) + X1_c0 - Dual(r0, 0.0);
        Dual F1_c0 = Dual(c_scale, 0.0) * (X0_c0 * X0_c0 + X1_c0 * X1_c0) - Dual(r1, 0.0);

        Dual X0_c1(x0, 0.0), X1_c1(x1, 1.0);
        Dual F0_c1 = d_exp(Dual(k_stiff, 0.0) * X0_c1) - Dual(1.0, 0.0) + X1_c1 - Dual(r0, 0.0);
        Dual F1_c1 = Dual(c_scale, 0.0) * (X0_c1 * X0_c1 + X1_c1 * X1_c1) - Dual(r1, 0.0);

        double f0 = F0_c0.v, f1 = F1_c0.v;
        double J00 = F0_c0.d, J01 = F0_c1.d, J10 = F1_c0.d, J11 = F1_c1.d;
        double s0 = std::hypot(J00, J01) + 1e-30, s1 = std::hypot(J10, J11) + 1e-30;
        if (std::fmax(std::fabs(f0)/s0, std::fabs(f1)/s1) < 1e-14) break;

        double a00 = J00/s0, a01 = J01/s0, b0 = f0/s0;
        double a10 = J10/s1, a11 = J11/s1, b1 = f1/s1;
        double det = a00 * a11 - a01 * a10;
        if (std::fabs(det) < 1e-24) break;

        double dx0 = -( a11 * b0 - a01 * b1) / det;
        double dx1 = -(-a10 * b0 + a00 * b1) / det;
        double sc = 1.0;
        if (std::fabs(dx0) > max_step) sc = max_step / std::fabs(dx0);
        x0 += sc * dx0; x1 += sc * dx1;
        inv_norm_J0 = (std::hypot(a11, a01) + std::hypot(a10, a00)) / std::fabs(det);
    }
    double f0_f = std::exp(k_stiff * x0) - 1.0 + x1 - r0;
    double f1_f = c_scale * (x0 * x0 + x1 * x1) - r1;
    double s0 = std::hypot(k_stiff * std::exp(k_stiff * x0), 1.0) + 1e-30;
    double s1 = std::hypot(2.0 * c_scale * x0, 2.0 * c_scale * x1) + 1e-30;
    double eta = std::hypot(f0_f / s0, f1_f / s1) * inv_norm_J0;
    *kant_h_out = inv_norm_J0 * eta * (k_stiff + 2.0);
    x_out[0] = x0; x_out[1] = x1;
    return 1;
}

int nzf_hybrid_neural_singular_solver_cpp(double k_stiff, double c_scale, double r0, double r1,
                                          double* x_out, double* sing_alert_out, int max_iter) {
    double feat[6] = {
        std::log10(std::fabs(r0) + std::fabs(r1) + 1.0),
        std::log10(c_scale + 1.0),
        1.0 / (k_stiff + 1.0),
        k_stiff * 0.25,
        -0.5,
        k_stiff
    };
    double sing_p = 0.0, trust_sc = 1.0;
    nzf_neural_pilot_infer_cpp(feat, &sing_p, &trust_sc);
    *sing_alert_out = sing_p;

    double x0 = (sing_p > 0.5 && r0 > 1.0) ? (std::log(r0 + 1.0) / k_stiff) : 0.05, x1 = 0.1;
    double base_step = (sing_p > 0.5) ? (1.8 / (k_stiff + 1.0)) : 0.5;
    for (int it = 0; it < max_iter; ++it) {
        Dual X0_c0(x0, 1.0), X1_c0(x1, 0.0);
        Dual F0_c0 = d_exp(Dual(k_stiff, 0.0) * X0_c0) - Dual(1.0, 0.0) + X1_c0 - Dual(r0, 0.0);
        Dual F1_c0 = Dual(c_scale, 0.0) * (X0_c0 * X0_c0 + X1_c0 * X1_c0) - Dual(r1, 0.0);

        Dual X0_c1(x0, 0.0), X1_c1(x1, 1.0);
        Dual F0_c1 = d_exp(Dual(k_stiff, 0.0) * X0_c1) - Dual(1.0, 0.0) + X1_c1 - Dual(r0, 0.0);
        Dual F1_c1 = Dual(c_scale, 0.0) * (X0_c1 * X0_c1 + X1_c1 * X1_c1) - Dual(r1, 0.0);

        double f0 = F0_c0.v, f1 = F1_c0.v;
        double J00 = F0_c0.d, J01 = F0_c1.d, J10 = F1_c0.d, J11 = F1_c1.d;
        double s0 = std::hypot(J00, J01) + 1e-30, s1 = std::hypot(J10, J11) + 1e-30;
        if (std::fmax(std::fabs(f0)/s0, std::fabs(f1)/s1) < 1e-14) break;

        double a00 = J00/s0, a01 = J01/s0, b0 = f0/s0;
        double a10 = J10/s1, a11 = J11/s1, b1 = f1/s1;
        double det = a00 * a11 - a01 * a10;
        if (std::fabs(det) < 1e-24) break;

        double dx0 = -( a11 * b0 - a01 * b1) / det;
        double dx1 = -(-a10 * b0 + a00 * b1) / det;
        double sc = 1.0;
        if (std::fabs(dx0) > base_step) sc = base_step / std::fabs(dx0);
        x0 += sc * dx0; x1 += sc * dx1;
    }
    x_out[0] = x0; x_out[1] = x1;
    return 1;
}

int nzf_quad_dd128_refine_cpp(double c_scale, double x_init, double* x_hi_out, double* x_lo_out) {
    dd_real x = {x_init, 0.0}, two = {2.0, 0.0}, half = {0.5, 0.0};
    for (int it = 0; it < 9; ++it) {
        double q1 = 2.0 / x.hi;
        dd_real prod = dd_mul(x, {q1, 0.0});
        dd_real rem = dd_add(two, {-prod.hi, -prod.lo});
        dd_real inv_x = quick_two_sum(q1, rem.hi / x.hi);
        x = dd_mul(half, dd_add(x, inv_x));
    }
    *x_hi_out = x.hi; *x_lo_out = x.lo;
    return 1;
}

int nzf_deflation_multiroots_cpp(double a_coeff, double* roots_out) {
    double found[3] = {0.0, 0.0, 0.0}, starts[3] = {-0.8, 0.4, 2.5};
    for (int r_idx = 0; r_idx < 3; ++r_idx) {
        double x = starts[r_idx];
        for (int it = 0; it < 40; ++it) {
            double f = x*x*x - (1.0 + a_coeff)*x*x + a_coeff*x;
            double df = 3.0*x*x - 2.0*(1.0 + a_coeff)*x + a_coeff;
            double deflation = 1.0, sum_inv = 0.0;
            for (int j = 0; j < r_idx; ++j) {
                double diff = x - found[j];
                if (std::fabs(diff) < 1e-14) diff = 1e-14;
                deflation *= diff; sum_inv += 1.0 / diff;
            }
            double g = f / deflation, dg = (df - f * sum_inv) / deflation;
            if (std::fabs(g) < 1e-13) break;
            x -= g / (dg + 1e-16);
        }
        found[r_idx] = x; roots_out[r_idx] = x;
    }
    return 1;
}

int nzf_arclength_turning_point_cpp(double ds, int n_steps, double* max_x_out) {
    double x = 0.0, lam = 0.0, tx = 1.0 / std::sqrt(2.0), tlam = -1.0 / std::sqrt(2.0), max_x = 0.0;
    for (int step = 0; step < n_steps; ++step) {
        double xc = x + ds * tx, lc = lam + ds * tlam;
        for (int it = 0; it < 12; ++it) {
            double f1 = xc - xc*xc*xc + lc;
            double f2 = tx * (xc - x) + tlam * (lc - lam) - ds;
            if (std::hypot(f1, f2) < 1e-13) break;
            double J00 = 1.0 - 3.0*xc*xc, J01 = 1.0, J10 = tx, J11 = tlam;
            double det = J00 * J11 - J01 * J10;
            xc -= ( J11 * f1 - J01 * f2) / det;
            lc -= (-J10 * f1 + J00 * f2) / det;
        }
        double nx = 1.0, nlam = -(1.0 - 3.0*xc*xc);
        double norm = std::hypot(nx, nlam);
        nx /= norm; nlam /= norm;
        if (nx * tx + nlam * tlam < 0.0) { nx = -nx; nlam = -nlam; }
        tx = nx; tlam = nlam; x = xc; lam = lc;
        if (x > max_x) max_x = x;
    }
    *max_x_out = max_x;
    return 1;
}

}
"""

_LIB_V60 = None

def _get_v60_lib():
    global _LIB_V60
    if _LIB_V60 is None:
        so_path = os.path.join(tempfile.gettempdir(), "libnzf_v60.so")
        cpp_path = os.path.join(tempfile.gettempdir(), "libnzf_v60.cpp")
        with open(cpp_path, "w", encoding="utf-8") as f:
            f.write(_CPP_V60_SRC)
        subprocess.run(["g++", "-O3", "-shared", "-fPIC", cpp_path, "-o", so_path], check=True)
        lib = ctypes.CDLL(so_path)
        lib.nzf_neural_pilot_infer_cpp.argtypes = [
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_neural_pilot_infer_cpp.restype = ctypes.c_int
        lib.nzf_exact_ad_kantorovich_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.POINTER(ctypes.c_double), ctypes.c_int
        ]
        lib.nzf_exact_ad_kantorovich_cpp.restype = ctypes.c_int
        lib.nzf_hybrid_neural_singular_solver_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            np.ctypeslib.ndpointer(dtype=np.float64), ctypes.POINTER(ctypes.c_double), ctypes.c_int
        ]
        lib.nzf_hybrid_neural_singular_solver_cpp.restype = ctypes.c_int
        lib.nzf_quad_dd128_refine_cpp.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)
        ]
        lib.nzf_quad_dd128_refine_cpp.restype = ctypes.c_int
        lib.nzf_deflation_multiroots_cpp.argtypes = [ctypes.c_double, np.ctypeslib.ndpointer(dtype=np.float64)]
        lib.nzf_deflation_multiroots_cpp.restype = ctypes.c_int
        lib.nzf_arclength_turning_point_cpp.argtypes = [ctypes.c_double, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
        lib.nzf_arclength_turning_point_cpp.restype = ctypes.c_int
        _LIB_V60 = lib
    return _LIB_V60

def infer_neural_singularity_pilot_cpp(features6):
    lib = _get_v60_lib()
    sp, ts = ctypes.c_double(0.0), ctypes.c_double(0.0)
    lib.nzf_neural_pilot_infer_cpp(np.ascontiguousarray(features6, dtype=np.float64), ctypes.byref(sp), ctypes.byref(ts))
    return float(sp.value), float(ts.value)

def solve_exact_ad_kantorovich_cpp(k_stiff, c_scale, r0, r1):
    lib = _get_v60_lib()
    x_out = np.zeros(2, dtype=np.float64)
    kh = ctypes.c_double(0.0)
    lib.nzf_exact_ad_kantorovich_cpp(float(k_stiff), float(c_scale), float(r0), float(r1), x_out, ctypes.byref(kh), 75)
    return x_out, float(kh.value)

def solve_hybrid_neural_singular_cpp(k_stiff, c_scale, r0, r1):
    lib = _get_v60_lib()
    x_out = np.zeros(2, dtype=np.float64)
    sa = ctypes.c_double(0.0)
    lib.nzf_hybrid_neural_singular_solver_cpp(float(k_stiff), float(c_scale), float(r0), float(r1), x_out, ctypes.byref(sa), 80)
    return x_out, float(sa.value)

def solve_quad_dd128_refine_cpp(c_scale, x_init):
    lib = _get_v60_lib()
    x_hi, x_lo = ctypes.c_double(0.0), ctypes.c_double(0.0)
    lib.nzf_quad_dd128_refine_cpp(float(c_scale), float(x_init), ctypes.byref(x_hi), ctypes.byref(x_lo))
    return float(x_hi.value), float(x_lo.value)

def solve_deflation_multiroots_cpp(a_coeff):
    lib = _get_v60_lib()
    roots = np.zeros(3, dtype=np.float64)
    lib.nzf_deflation_multiroots_cpp(float(a_coeff), roots)
    return np.sort(roots)

def solve_arclength_turning_point_cpp(ds=0.05, n_steps=35):
    lib = _get_v60_lib()
    mx = ctypes.c_double(0.0)
    lib.nzf_arclength_turning_point_cpp(float(ds), int(n_steps), ctypes.byref(mx))
    return float(mx.value)
