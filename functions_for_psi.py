import numpy as np
from scipy.integrate import simpson


class Orbital:
    def __init__(self, r, theta, phi, n, l, m, lam, mesh_step):
        self.r = r
        self.theta = theta
        self.phi = phi
        self.n = n
        self.l = l
        self.__m = m
        self.lam = lam
        self.mesh_step = mesh_step

    def get_m(self):
        return self.__m

    def legendre_theta(self):
        theta = self.theta
        l = self.l
        m = self.__m

        m = abs(m)
        t = np.cos(theta)
        k_e = l - m
        branch = k_e % 2
        a_curr = 1.0
        ai = [1.0]
        t_sqr = t*t
        for k in range(branch, k_e, 2):
            factor = (k+m-l)*(k+m+l+1)/((k+2)*(k+1))
            a_curr *= factor
            ai.append(a_curr)
        poly = 0
        for i in reversed(ai):
            poly = poly * t_sqr + i

        poly *= t**branch

        poly_scaled = np.log(np.abs(poly)+1e-300)
        poly_sign = np.sign(poly)

        coeff_scaled = m * np.log(np.sin(theta) + 1e-300)

        total_log = poly_scaled + coeff_scaled

        max_log = np.max(total_log)

        result_scaled = poly_sign * np.exp(total_log - max_log)

        return result_scaled

    def lagger_rad(self):
        r = self.r
        n = self.n
        l = self.l
        lambda_no_n = self.lam
        lambda_n = lambda_no_n / n

        k_e = n - l - 1

        b_curr = 0.0
        log_bi = [0.0]
        sign_b_curr = 1.0
        total_signs = [1.0]

        log_abs_r = np.log(r + 1e-300)  # (100,)

        for k in range(0, k_e):
            factor = (2 * lambda_n * (k + l + 1) - 2 * lambda_no_n) / ((k + 1) * (k + 2 * l + 2))
            sign_b_curr *= np.sign(factor)
            factor = np.log(np.abs(factor))
            b_curr += factor
            log_bi.append(b_curr)
            total_signs.append(sign_b_curr)

        exponents = []
        for k in range(len(log_bi)):
            exponents.append(log_bi[k] + k * log_abs_r)

        max_exponent = np.max(exponents)

        poly_sum = 0
        for k in range(len(log_bi)):
            poly_sum += total_signs[k] * np.exp(exponents[k] - max_exponent)

        poly_sum_log = np.log(np.abs(poly_sum)) + max_exponent
        sign_poly = np.sign(poly_sum)

        log_r_l = l * log_abs_r
        log_exp = -lambda_n * r

        total_log = poly_sum_log + log_r_l + log_exp

        total_log_max = np.max(total_log)

        result = sign_poly * np.exp(total_log - total_log_max)

        max_value = np.max(np.abs(result))

        result /= max_value

        return result

    def phi_i(self):
        m = self.__m
        phi = self.phi

        return np.exp(1j * m * phi)

    def shp_harmonic(self):
        result = self.legendre_theta() * self.phi_i()

        return result

    def psi_func(self):
        r_vals = self.lagger_rad()
        t_vals = self.legendre_theta()
        p_vals = self.phi_i()

        func = r_vals* t_vals * p_vals

        func_mod_sqr = np.square(np.abs(func))

        dx = self.mesh_step

        integ1 = simpson(func_mod_sqr, dx=dx, axis=0)
        integ2 = simpson(integ1, dx=dx, axis=0)
        c_norm = simpson(integ2, dx=dx)

        c_norm = c_norm**-.5

        return func * c_norm
