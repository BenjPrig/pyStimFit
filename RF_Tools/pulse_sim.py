#!/usr/bin/env python3
# -*- coding: utf-8 -*- #
# ============================================= #
# py pulse sim
# B. Prigent
# 18-May-2026 (revised 16-Dec-2026)
# ============================================= #
"""
Bloch simulator vectorized over z for RF pulses, without relaxation.

Conventions (SI):
    - rf_waveform : complex B1 in T (uniform sampling over tau)
    - G           : T/m (scalar, or array of the same length as rf_waveform, e.g. VERSE)
    - z           : m
    - derivative  : dM/dt = gamma * M x B  (gamma > 0)

Each time step is an EXACT rotation about B_eff = (B1 cos(phi), B1 sin(phi), G.z + dB0),
instead of the "precession then nutation" splitting (O(dt) error).

Refocusing lobe:
    - m_ref_area (T.s/m): signed area of the lobe, rotation psi(z) = gamma * m_ref_area * z
    - otherwise, if m_RF.ref > 0: lobe = -ref * (gradient area between the |B1| CENTROID and the end of the pulse).
      For a symmetric pulse with constant G, ref = 1 reproduces the former behavior (-1/2 of the total area).
      For a VERSE pulse the |B1| centroid is no longer at the middle: it is the right reference.
    - estimate_rewinder_area(): direct measurement of the Mxy phase slope after the pulse (the most robust).
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)

GAMMA_HZ = 42.575e6               # Hz / T
GAMMA = 2 * np.pi * GAMMA_HZ      # rad / s / T


def _gradient_waveform(m_RF, Nt: int) -> np.ndarray:
    G = m_RF.G
    if G is None:
        return np.zeros(Nt)
    if np.ndim(G) == 0:
        return np.full(Nt, float(G))
    G_t = np.asarray(G, dtype=np.float64)
    if len(G_t) != Nt:
        raise ValueError("The length of the gradient array G must match that of rf_waveform.")
    return G_t


def _rf_centroid_time(rf: np.ndarray, dt: float) -> float:
    """Time of the |B1| centroid (pulse start = 0)."""
    w = np.abs(rf)
    Nt = len(rf)
    if w.sum() == 0:
        return Nt * dt / 2
    return float(np.sum((np.arange(Nt) + 0.5) * dt * w) / w.sum())


def _default_rewinder_area(rf: np.ndarray, G_t: np.ndarray, dt: float, ref: float) -> float:
    """-ref * gradient area between the |B1| centroid and the end of the pulse (T.s/m)."""
    Nt = len(rf)
    tc = _rf_centroid_time(rf, dt)
    edges = np.arange(Nt + 1) * dt
    cum = np.concatenate(([0.0], np.cumsum(G_t) * dt))
    area_after = cum[-1] - np.interp(tc, edges, cum)
    return -ref * area_after


def pulse_sim(m_M0, m_z, m_RF, m_Gbg=0.0, m_df=0.0, m_ref_area=None) -> np.ndarray:
    """
    Simulates the magnetization evolution under an RF pulse (Bloch, without relaxation).

    Args:
        m_M0  : (3, Nz) initial magnetization
        m_z   : (Nz,) positions in m
        m_RF  : RfWaveform object (rf_waveform [T], tau [s], G [T/m], phase [deg], ref)
        m_Gbg : background gradient (T/m)
        m_df  : frequency offset (off-resonance) in Hz
        m_ref_area : signed area of the refocusing lobe (T.s/m). None -> uses m_RF.ref

    Returns:
        (3, Nz) final magnetization
    """
    rf = np.asarray(m_RF.rf_waveform)
    Nt = len(rf)
    M = np.array(m_M0, dtype=np.float64, copy=True)

    if Nt == 0:
        logger.warning("Empty RF waveform provided to simulator. Returning initial magnetization.")
        return M

    z = np.asarray(m_z, dtype=np.float64)
    dt = m_RF.tau / Nt
    G_t = _gradient_waveform(m_RF, Nt)

    b1 = np.abs(rf)
    phase_rf = np.angle(rf) + np.radians(getattr(m_RF, 'phase', 0.0) or 0.0)
    cp, sp = np.cos(phase_rf), np.sin(phase_rf)

    # Static longitudinal field (T): background gradient + off-resonance
    bz_static = m_Gbg * z + m_df / GAMMA_HZ

    Mx, My, Mz = M[0].copy(), M[1].copy(), M[2].copy()
    for i in range(Nt):
        bx = b1[i] * cp[i]
        by = b1[i] * sp[i]
        bz = G_t[i] * z + bz_static
        bn = np.sqrt(bx * bx + by * by + bz * bz)
        safe = np.where(bn > 0, bn, 1.0)
        nx, ny, nz = bx / safe, by / safe, bz / safe

        th = -GAMMA * bn * dt
        c, s = np.cos(th), np.sin(th)
        dot = nx * Mx + ny * My + nz * Mz
        cx = ny * Mz - nz * My
        cy = nz * Mx - nx * Mz
        cz = nx * My - ny * Mx
        k = 1.0 - c
        Mx, My, Mz = (Mx * c + cx * s + nx * dot * k,
                      My * c + cy * s + ny * dot * k,
                      Mz * c + cz * s + nz * dot * k)

    # Refocusing lobe (rotation about z, same sense as the gradient precession)
    if m_ref_area is None:
        ref = getattr(m_RF, 'ref', 0) or 0
        m_ref_area = _default_rewinder_area(rf, G_t, dt, ref) if ref > 0 else 0.0
        if ref > 0:
            logger.info(f"Refocusing lobe from RF centroid (fraction {ref}): area = {m_ref_area:.4e} T.s/m")
    if m_ref_area != 0.0:
        psi = GAMMA * m_ref_area * z
        cps, sps = np.cos(psi), np.sin(psi)
        Mx, My = cps * Mx + sps * My, -sps * Mx + cps * My

    M[0], M[1], M[2] = Mx, My, Mz
    logger.info('Bloch simulation completed successfully.')
    return M


def estimate_rewinder_area(m_RF, m_z, m_Gbg=0.0, m_df=0.0, threshold=0.5) -> float:
    """
    Area of the refocusing lobe (T.s/m, signed) that cancels the phase slope of Mxy
    after the pulse, measured by a |Mxy|-weighted linear regression within the slice.
    Valid for any pulse (VERSE included); for excitation only.
    """
    z = np.asarray(m_z, dtype=np.float64)
    M0 = np.zeros((3, len(z)))
    M0[2, :] = 1.0
    M = pulse_sim(M0, z, m_RF, m_Gbg, m_df, m_ref_area=0.0)
    mxy = M[0] + 1j * M[1]
    w = np.abs(mxy)
    if w.max() == 0:
        return 0.0
    mask = w >= threshold * w.max()
    if mask.sum() < 3:
        logger.warning("Too few in-slice points to estimate the rewinder area.")
        return 0.0
    phase = np.unwrap(np.angle(mxy[mask]))
    kappa = np.polyfit(z[mask], phase, 1, w=w[mask])[0]   # rad / m
    return float(kappa / GAMMA)