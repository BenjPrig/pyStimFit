#!/usr/bin/env python3
# -*- coding: utf-8 -*- #
# ============================================= #
# py RF tools
# B. Prigent
# 18-May-2026 (revised 16-Dec-2026)
# ============================================= #
"""
RF manipulation tools adapted from the StimFit toolbox.

Internal units: B1 in T, gradient in T/m, z in m, tau in s.
The gradient provided by the user in m_RF.G is assumed to be in mT/m (converted via G_INPUT_TO_SI);
a gradient read from a file has already been converted to T/m by rf_constructor.
"""
import logging
from pathlib import Path

import numpy as np

from pyStimFit.rf_tools.class_rf import RfWaveform
from pyStimFit.rf_tools.pulse_sim import pulse_sim, estimate_rewinder_area, GAMMA
import pyStimFit.rf_tools.rf_constructor as rfCons

logger = logging.getLogger(__name__)

G_INPUT_TO_SI = 1e-3   # mT/m -> T/m (set to 1.0 if m_RF.G is already in T/m)


def _has_gradient(G) -> bool:
    return G is not None and bool(np.any(np.asarray(G) != 0))


def read_RF(m_RF):
    """
    Reads an RF file (graphical selector if no path is given).
    Returns:
        RfWaveform (complex rf_waveform, G in T/m or 0.0), or None if no file was selected.
    """
    if not m_RF.path:
        logger.debug('No file provided, opening GUI file selector.')
        import tkinter as tk                      # local import: no GUI dependency in batch mode
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        ftypes = [('Varian RF file', '*.RF'), ('Siemens RF file', '*.pta'), ('GE RF file', '*.rho'),
                  ('Text/Simulation file', '*.txt'), ('All files', '*.*')]
        selected_file = filedialog.askopenfilename(filetypes=ftypes)
        if not selected_file:
            logger.warning('No file selected by the user.')
            return None
        m_RF.path = selected_file

    m_RF.path = Path(m_RF.path)
    logger.info(f'Reading RF file: {m_RF.path}')
    ext = m_RF.path.suffix.lower()

    readers = {'.rf': rfCons._read_rf_varian, '.pta': rfCons._read_rf_siemens,
               '.rho': rfCons._read_rf_ge, '.txt': None}
    if ext not in readers:
        raise ValueError(f"RF file extension '{ext}' is not supported.")
    if ext == '.txt':
        RF, grad = rfCons._read_rf_simulation(m_RF)
    else:
        RF, grad = readers[ext](str(m_RF.path))

    return RfWaveform(path=m_RF.path,
                      rf_waveform=np.asarray(RF).astype(complex),
                      G=grad if grad is not None else 0.0)


def scale_RF(m_RF) -> RfWaveform:
    """
    Scales the waveform (in T) to obtain the nominal angle m_RF.angle (degrees).
    Exact at the slice center (z = 0) for a constant-phase RF, VERSE included
    (at the center only B1 acts). Approximate for a strongly phase-modulated pulse.
    """
    if not m_RF.tau:
        raise ValueError("tau (pulse duration) must be set to scale the RF.")
    logger.info('Starting RF amplitude scaling.')
    dt = m_RF.tau / len(m_RF.rf_waveform)
    alphaC = np.degrees(GAMMA * dt * np.abs(np.sum(m_RF.rf_waveform)))

    if alphaC == 0:
        scaling_factor = 1.0
        logger.warning("RF waveform integral is zero. Forcing scaling factor to 1.0.")
    else:
        scaling_factor = m_RF.angle / alphaC

    m_RF.rf_waveform = m_RF.rf_waveform * scaling_factor
    logger.info(f"RF scaled by {scaling_factor:.6g} (target {m_RF.angle}°, units: T).")
    return m_RF


def calc_FlipRF(m_RF, m_Dz, m_Nz, m_Gbg=0.0, m_df=0.0) -> RfWaveform:
    """
    Flip angle profile alpha(z) in degrees (Bloch, starting from Mz = 1).
    alpha = arctan2(|Mxy|, Mz): insensitive to phase wind-up; covers [0, 180°].

    Args:
        m_Dz  : (z_min, z_max) in m
        m_Nz  : number of points along z
        m_Gbg : background gradient (T/m)
        m_df  : off-resonance (Hz)
    """
    z_axis = np.linspace(m_Dz[0], m_Dz[1], m_Nz)
    M0 = np.zeros((3, len(z_axis)))
    M0[2, :] = 1.0
    M_final = pulse_sim(M0, z_axis, m_RF, m_Gbg, m_df)
    M_perp = np.hypot(M_final[0], M_final[1])
    m_RF.alpha = np.degrees(np.arctan2(M_perp, M_final[2]))
    logger.info("Spatial flip angle distribution (.alpha) successfully evaluated.")
    return m_RF


def calc_rewinder_area(m_RF, m_Dz, m_Nz, m_Gbg=0.0, m_df=0.0) -> float:
    """Area (T.s/m) of the optimal rewinding lobe for an excitation (see estimate_rewinder_area)."""
    z_axis = np.linspace(m_Dz[0], m_Dz[1], m_Nz)
    return estimate_rewinder_area(m_RF, z_axis, m_Gbg, m_df)


def get_RF(m_RF, m_Nrf, m_Dz, m_Nz, m_Gbg=0.0, m_df=0.0):
    """
    Loads, resamples (m_Nrf points), scales and computes the slice profile.
    Returns: complete RfWaveform, or None if no file was loaded.
    """
    tau, angle, G_user = m_RF.tau, m_RF.angle, m_RF.G
    ref, phase = m_RF.ref, m_RF.phase

    loaded_rf = read_RF(m_RF)
    if loaded_rf is None:
        logger.error("Failed to load the RF waveform file.")
        return None

    loaded_rf.tau, loaded_rf.angle = tau, angle
    loaded_rf.ref, loaded_rf.phase = ref, phase

    # Gradient: user value (mT/m -> T/m) takes priority, otherwise the file's (already in T/m)
    if _has_gradient(G_user):
        G = np.asarray(G_user, dtype=float) * G_INPUT_TO_SI
        loaded_rf.G = float(G) if G.ndim == 0 else G
        logger.info("User-provided gradient used (converted to T/m).")
    elif not _has_gradient(loaded_rf.G):
        logger.warning("No gradient provided or read from the file: G = 0 (no slice selection).")
        loaded_rf.G = 0.0

    # Joint resampling of RF + gradient (VERSE) to m_Nrf points
    if m_Nrf and len(loaded_rf.rf_waveform) != m_Nrf:
        loaded_rf.rf_waveform = rfCons._interpolate_rf(loaded_rf.rf_waveform, m_Nrf)
    if np.ndim(loaded_rf.G) > 0 and len(loaded_rf.G) != len(loaded_rf.rf_waveform):
        loaded_rf.G = rfCons._interpolate_rf(np.asarray(loaded_rf.G, dtype=float), len(loaded_rf.rf_waveform))

    logger.debug(f'Sum of rf = {np.sum(loaded_rf.rf_waveform)}')
    loaded_rf = scale_RF(loaded_rf)
    return calc_FlipRF(loaded_rf, m_Dz, m_Nz, m_Gbg=m_Gbg, m_df=m_df)