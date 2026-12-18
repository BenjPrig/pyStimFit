#!/usr/bin/env python3
# -*- coding: utf-8 -*- #
# ============================================= #
# py RF reader
# B. Prigent
# 18-May-2026 (revised 16-Dec-2026)
# ============================================= #
"""
Low-level RF file readers.

Return convention: every reader returns (rf, grad)
    rf   : complex np.ndarray (file units, scaling is done by scale_RF)
    grad : gradient in T/m (np.ndarray) if the file contains one, otherwise None
"""

import logging
import re
from typing import Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _read_rf_varian(m_fname) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Varian/Agilent (.RF): lines 'phase(deg) amplitude repetitions'."""
    logger.info(f'Reading varian RF file: {m_fname}')
    rf_list = []
    with open(m_fname, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            vals = [float(x) for x in line.split()]
            if len(vals) < 3:
                continue
            phase, amp, reps = vals[0], vals[1], int(vals[2])
            rf_list.extend([amp * np.exp(1j * np.radians(phase))] * reps)
    logger.info(f'{m_fname} converted successfully.')
    return np.array(rf_list, dtype=complex), None


def _read_rf_siemens(m_fname) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Siemens (.pta).
    ASSUMPTION TO CHECK ON YOUR FILES: data lines 'amplitude phase(rad) ; comment',
    header lines of the form 'KEY: value'.
    """
    logger.info(f'Reading siemens RF file: {m_fname}')
    amps, phases = [], []
    with open(m_fname, 'r') as f:
        for line in f:
            line = line.split(';')[0].strip()
            if not line or ':' in line:
                continue
            parts = line.split()
            try:
                amps.append(float(parts[0]))
                phases.append(float(parts[1]))
            except (ValueError, IndexError):
                continue
    if not amps:
        raise ValueError(f"No RF data read from {m_fname} (unrecognized .pta format).")
    rf = np.array(amps) * np.exp(1j * np.array(phases))
    logger.info(f'{m_fname} converted successfully ({len(rf)} points).')
    return rf, None


def _read_rf_ge(m_fname) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """GE (.rho): big-endian int16, 32-word header and 2 trailing words."""
    logger.info(f'Reading GE RF file: {m_fname}')
    with open(m_fname, 'rb') as f:
        RF = np.fromfile(f, dtype='>i2')
    RF = RF[32:-2] if len(RF) > 34 else np.array([])
    logger.info(f'{m_fname} converted successfully.')
    return RF.astype(float).astype(complex), None


def _interpolate_rf(m_RF, m_Nrf) -> np.ndarray:
    """Linear interpolation (real or complex) to m_Nrf points."""
    m_RF = np.asarray(m_RF)
    if len(m_RF) <= 1:
        return np.zeros(m_Nrf, dtype=complex if np.iscomplexobj(m_RF) else float)
    t1 = np.arange(len(m_RF))
    t2 = np.linspace(0, len(m_RF) - 1, m_Nrf)
    if np.iscomplexobj(m_RF):
        return np.interp(t2, t1, m_RF.real) + 1j * np.interp(t2, t1, m_RF.imag)
    return np.interp(t2, t1, m_RF)


def _find_col(columns, patterns) -> Optional[str]:
    for pat in patterns:
        for c in columns:
            if re.search(pat, c):
                return c
    return None


def _read_rf_simulation(m_RF) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Simulation .txt/.tsv file (tab-separated).
    Expected columns (case-insensitive, frequency-independent):
        - B1 (µT); otherwise 'amplitude' / 'rf-signal(...)' (arbitrary units, rescaled afterwards)
        - phase in degrees ('rf-signalphase(...)' or 'phase')
        - slice-select gradient in mT/m ('zgradient...' / 'gradient'), optional
    Returns (rf, grad_T_per_m or None).
    """
    logger.info(f"Reading .txt/tsv RF file: {m_RF.path}")
    df = pd.read_csv(m_RF.path, sep='\t', comment='#', engine='python')
    df.columns = [col.strip().lower() for col in df.columns]
    logger.debug(f'Columns: {list(df.columns)}')

    b1_col = _find_col(df.columns, [r'^b1'])
    amp_col = _find_col(df.columns, [r'amplitude', r'^rf-signal\('])
    phase_col = _find_col(df.columns, [r'rf-signalphase\(', r'phase'])
    if phase_col is None or (b1_col is None and amp_col is None):
        raise ValueError(f"B1/amplitude and/or phase columns not found in {m_RF.path}. "
                         f"Available columns: {list(df.columns)}")

    if b1_col is not None:
        amp = df[b1_col].to_numpy(dtype=float) * 1e-6     # µT -> T
    else:
        logger.warning("B1 column missing: using the amplitude (arbitrary units).")
        amp = df[amp_col].to_numpy(dtype=float)
    phase = df[phase_col].to_numpy(dtype=float)           # degrees
    rf_array = amp * np.exp(1j * np.radians(phase))

    time_col = _find_col(df.columns, [r'^time', r'^t$'])
    if time_col is not None:
        dts = np.diff(df[time_col].to_numpy(dtype=float))
        if len(dts) and not np.allclose(dts, dts[0], rtol=1e-3):
            logger.warning("Non-uniform time step detected: the simulation assumes uniform sampling.")

    grad_si = None
    grad_col = _find_col(df.columns, [r'z.?gradient', r'gradient'])
    if grad_col is not None:
        grad_si = df[grad_col].to_numpy(dtype=float) * 1e-3   # mT/m -> T/m
    else:
        logger.info("No gradient column in the file.")

    logger.debug(f'{len(amp)} points; phase sum = {np.sum(phase):.3f}')
    return rf_array, grad_si