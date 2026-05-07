import casadi as cas
import numpy as np


class ResidualKoopman:
    def __init__(self, nu=2, nx=6, nz=12, dt=0.05) -> None:
        self.nx = nx
        self.nu = nu
        self.nz = nz

        self.dt = dt
        self.N = 10

        self.m_nom, self.Iz_nom = 1500, 3000
        self.lf_nom, self.lr_nom = 1.2, 1.6
        self.Cf_nom, self.Cr_nom = 19500, 33400

    def nominal_model(self, x, u, use="numpy"):

        if use.lower() == "numpy":
            X, Y, psi, vx, vy, r = x
            delta, a = u
            vx_eps = vx + 1e-3

            Fyf = -self.Cf_nom * ((vy + self.lf_nom * r) / vx_eps - delta)
            Fyr = -self.Cr_nom * ((vy - self.lr_nom * r) / vx_eps)

            xdot = np.array(
                [
                    vx * np.cos(psi) - vy * np.sin(psi),
                    vx * np.sin(psi) + vy * np.cos(psi),
                    r,
                    a + r * vy,
                    (Fyf + Fyr) / self.m_nom - r * vx,
                    (self.lf_nom * Fyf - self.lr_nom * Fyr) / self.Iz_nom,
                ]
            )
            return x + self.dt * xdot

        elif use.lower() == "casadi":
            _, _, psi, vx, vy, r = x[0], x[1], x[2], x[3], x[4], x[5]
            delta, a = u[0], u[1]
            vx_eps = vx + 1e-3

            Fyf = -self.Cf_nom * ((vy + self.lf_nom * r) / vx_eps - delta)
            Fyr = -self.Cr_nom * ((vy - self.lr_nom * r) / vx_eps)

            xdot = cas.vertcat(
                vx * cas.cos(psi) - vy * cas.sin(psi),
                vx * cas.sin(psi) + vy * cas.cos(psi),
                r,
                a + r * vy,
                (Fyf + Fyr) / self.m_nom - r * vx,
                (self.lf_nom * Fyf - self.lr_nom * Fyr) / self.Iz_nom,
            )
            return x + self.dt * xdot

        else:
            raise ValueError("Not defined")

    def lift_space(self, x, use="numpy"):
        # Lifting to high dimensional space (numpy and casadi)
        if use.lower() == "numpy":
            return np.hstack(
                [
                    x,
                    x[3] ** 2,
                    x[4] ** 2,
                    x[5] ** 2,
                    x[3] * x[4],
                    np.cos(x[2]),
                    np.sin(x[2]),
                ]
            )
        elif use.lower() == "casadi":
            return cas.vertcat(
                x,
                x[3] ** 2,
                x[4] ** 2,
                x[5] ** 2,
                x[3] * x[4],
                cas.cos(x[2]),
                cas.sin(x[2]),
            )

    def residual_edmd(self, X, U):
        # EDMD and State Residual model
        Z, R = [], []
        for k in range(len(X) - 1):
            xk = X[k]
            uk = U[k]
            xk1 = X[k + 1]

            zk = self.lift_space(xk, use="numpy")
            x_nom = self.nominal_model(xk, uk, use="numpy")
            r = xk1 - x_nom

            Z.append(zk)
            R.append(r)

        Z = np.array(Z).T
        R = np.array(R).T
        eps = 1e-5

        Zadv = Z[:, 1:]
        Zprv = Z[:, :-1]

        _, u_dim = U.shape
        z_dim, _ = Z.shape
        W = np.vstack((Zprv, U[:-2, :].T))
        WW_T = W @ W.T + eps * np.eye(u_dim + z_dim)
        ZnW_T = Zadv @ W.T

        AB = ZnW_T @ np.linalg.pinv(WW_T)
        A = AB[:, :z_dim]
        B = AB[:, z_dim:]

        C = R @ Z.T @ np.linalg.pinv(Z @ Z.T + eps * np.eye(Z.shape[0]))

        return A, B, C

    def mpc(self, Ar, Br, Cr):
        # Model predictive controller

        X = cas.MX.sym("X", self.nx, self.N + 1)
        Z = cas.MX.sym("Z", self.nz, self.N + 1)
        U = cas.MX.sym("U", self.nu, self.N)

        x0 = cas.MX.sym("x0", self.nx)
        xref = cas.MX.sym("xref", self.nx)

        Q = cas.diag([5.0, 8.5, 0.0, 0.0, 0.75, 0])
        R = cas.diag([1, 3e-1])
        # Smoothing cost
        P = cas.diag([0.0, 0.0, 0.0, 0.5, 1.85, 0.05])
        S = cas.diag([10.5, 0.5])

        Ar = cas.DM(Ar)
        Br = cas.DM(Br)
        Cr = cas.DM(Cr)

        cost = 0
        g = []

        g.append(X[:, 0] - x0)
        g.append(Z[:, 0] - self.lift_space(x0, use="casadi"))

        xk_1 = X[:, 0]
        uk_1 = U[:, 0]
        for k in range(self.N):
            xk = X[:, k]
            zk = Z[:, k]
            uk = U[:, k]

            z_next = Ar @ zk + Br @ uk
            x_next = self.nominal_model(xk, uk, use="casadi") + Cr @ zk

            g.append(X[:, k + 1] - x_next)
            g.append(Z[:, k + 1] - z_next)

            x_err = xk - xref
            du = (uk - uk_1) / self.dt
            dx = xk - xk_1
            cost += (
                cas.mtimes([x_err.T, Q, x_err])
                + cas.mtimes([uk.T, R, uk])
                + cas.mtimes([du.T, S, du])
                + cas.mtimes([dx.T, P, dx])
            )
            uk_1 = uk
            xk_1 = xk

        OPT = cas.vertcat(
            cas.reshape(X, -1, 1), cas.reshape(Z, -1, 1), cas.reshape(U, -1, 1)
        )
        g = cas.vertcat(*g)

        solver = cas.nlpsol(
            "solver",
            "ipopt",
            {"x": OPT, "f": cost, "g": g, "p": cas.vertcat(x0, xref)},
            {"ipopt.sb": "yes", "ipopt.print_level": 0, "print_time": 0},
        )

        return solver, OPT, g
