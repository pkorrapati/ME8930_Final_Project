#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 15 09:44:14 2026

@author: hws
"""

import casadi as cas
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from krsm import ResidualKoopman

sns.set_theme()

dt = 0.05
sim_steps = 250


def vehicle_model(x, u, dt=dt):
    m, Iz = 1500 * 1.33, 3000 * 1.3
    lf, lr = 1.2, 1.6
    Cf, Cr = 19000 * 1.5, 33000 * 1.5

    X, Y, psi, vx, vy, r = x
    delta, a = u
    vx_eps = vx + 1e-3
    Fyf = -Cf * ((vy + lf * r) / vx_eps - delta)
    Fyr = -Cr * ((vy - lr * r) / vx_eps)
    xdot = np.array(
        [
            vx * np.cos(psi) - vy * np.sin(psi),
            vx * np.sin(psi) + vy * np.cos(psi),
            r,
            a + r * vy,
            (Fyf + Fyr) / m - r * vx,
            (lf * Fyf - lr * Fyr) / Iz,
        ]
    )

    return x + dt * xdot


def vehicle_sim(x0, Ns=600, dt=dt):
    x = x0
    X, U = [], []
    for k in range(Ns):
        u = np.array([0.3 * np.sin(0.05 * k), 0.4 * np.cos(0.05 * k)])
        x = vehicle_model(x, u, dt)
        X.append(x.copy())
        U.append(u.copy())
    return np.array(X), np.array(U)


def target_point(t, kind="sin"):
    # x_targ, y_targ point wise
    opt = kind.lower()
    if opt == "sin":
        xpts = 5.0 * t
        ypts = 3.5 * np.sin(0.6 * t)
    elif opt == "sqr":
        f, delta = 0.08, 0.4  # Freq_Hz, Smoothing
        ypts = 3.5 * np.arctan(np.sin(2 * np.pi * f * t) / delta)
        xpts = 5.0 * t
    elif opt == "crc":
        xpts = 15 + 15 * np.cos(0.7 * t)
        ypts = 15 + 15 * np.sin(0.7 * t)
    else:
        xpts = 5 * t
        ypts = 5 * t
    z_pts = xpts * 0.0
    return np.asarray((xpts, ypts, z_pts, z_pts, z_pts, z_pts))


def simulate(resk, A, B, C, x0, steps):
    # State upper and lower bounds
    nx = resk.nx
    nu = resk.nu
    nz = resk.nz
    N = resk.N
    x_min = np.array([-1e3, -1e3, -np.pi * 100, 0.0, -30.0, -5.0])
    x_max = np.array([1e3, 1e3, np.pi * 100, 30.0, 30.0, 5.0])

    u_min = np.array([-np.pi / 3, -4.0])
    u_max = np.array([np.pi / 3, 4.0])

    z_min = -1e3 * np.ones(nz)
    z_max = 1e3 * np.ones(nz)

    resk = ResidualKoopman()

    # Simulate MPC controller
    solver, OPT, g = resk.mpc(A, B, C)

    x = x0.copy()
    targ = [x.copy()]
    traj = [x.copy()]
    controls = []
    opt_init = np.zeros(OPT.shape)

    lbx = np.concatenate(
        [np.tile(x_min, N + 1), np.tile(z_min, N + 1), np.tile(u_min, N)]
    )
    ubx = np.concatenate(
        [np.tile(x_max, N + 1), np.tile(z_max, N + 1), np.tile(u_max, N)]
    )

    for k in range(steps):
        xref = target_point(k * dt, "sin")
        sol = solver(
            x0=opt_init,
            p=np.concatenate([x, xref]),
            lbg=np.zeros(g.shape[0]),
            ubg=np.zeros(g.shape[0]),
            lbx=lbx,
            ubx=ubx,
        )

        opt_init = sol["x"].full().flatten()
        u_seq = opt_init[-nu * N :].reshape(N, nu)
        u = u_seq[0]  # Control signal

        x = vehicle_model(x, u)

        controls.append(u)
        targ.append(xref.copy())
        traj.append(x.copy())

    return np.array(traj), np.array(controls), np.array(targ)


if __name__ == "__main__":
    x0 = np.array([0.0, 0.0, 0.0, 5.0, 0.0, 0.0])

    X, U = vehicle_sim(x0, Ns=500, dt=dt)
    resk = ResidualKoopman()

    A, B, C = resk.residual_edmd(X, U)
    traj, controls, targ = simulate(resk, A, B, C, x0=x0, steps=1000)

    n_s, _ = targ.shape
    t = np.arange(n_s) * dt

    # ------------------------------------------------
    plt.figure(figsize=(8, 6))
    plt.subplot(221)
    plt.plot(traj[:, 0], traj[:, 1], label="Trajectory")
    plt.plot(targ[:, 0], targ[:, 1], ".", label="Reference")
    plt.plot(targ[0, 0], targ[0, 1], "o")
    plt.plot(traj[0, 0], traj[0, 1], "o")
    plt.xlabel(r"$X_g$ (m)")
    plt.ylabel(r"$Y_g$ (m)")
    plt.legend()

    plt.subplot(222)
    delta = traj[:, 1] - targ[:, 1]
    plt.plot(traj[:, 0], delta, label="Tracking error")
    plt.xlabel(r"$X_g$ (m)")
    plt.ylabel(r"$Y_g$ (m)")
    plt.legend()

    plt.subplot(223)
    plt.plot(t[:-1], controls[:, 0], label="Steer")
    plt.xlabel(r"$Time$ (s)")
    plt.ylabel(r"$\delta$ (rad) ")
    plt.legend()

    plt.subplot(224)
    plt.plot(t[:-1], controls[:, 1], label="Accel")
    plt.xlabel(r"$Time$ (s)")
    plt.ylabel("ax (m/s2)")
    plt.legend()
    plt.tight_layout()
    plt.savefig('figure1.png', dpi=300)

    # ------------------------------------------------
    plt.figure(figsize=(8, 6))
    plt.subplot(221)
    plt.plot(t, traj[:, 3])
    plt.xlabel("Time(s)")
    plt.ylabel(r"$V_x$(m/s)")
    plt.subplot(222)
    plt.plot(t, traj[:, 4], label="v_x(mps)")
    plt.xlabel("Time(s)")
    plt.ylabel(r"$V_y$(m/s)")
    plt.tight_layout()

    accel_x = np.gradient(traj[:, 3], dt)
    jerk_x = np.gradient(accel_x, dt)

    accel_y = np.gradient(traj[:, 4], dt)

    plt.subplot(223)
    plt.plot(t, accel_x, label="a_x")
    plt.plot(t, accel_y, label="a_y")
    plt.xlabel("Time(s)")
    plt.ylabel(r"$Accel$(m/s^2)")
    plt.legend()
    plt.subplot(224)
    plt.plot(t, jerk_x, label="j_x")
    plt.xlabel("Time(s)")
    plt.ylabel(r"$Jerk$(m/s^3)")
    plt.legend()
    plt.tight_layout()
    plt.savefig('figure2.png', dpi=300)
    plt.show()

