#!/usr/bin/env python3
# -*- coding: utf-8 -*- #
# ============================================= #
# py test RF
# B. Prigent
# 18-May-2026
# ============================================= #
"""
    Main validation and testing script for the Python StimFit RF module.
    Loads excitation and refocusing pulses, runs Bloch simulations, and plots profiles.
"""

import os
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import time
import argparse


import pyStimFit.rf_tools.class_rf as rf
import pyStimFit.rf_tools.rf_tools as tool
from utils.base_logger import setup_logging  # Assumed available in your environment

logger = logging.getLogger(__name__)

def export_test_data_to_tsv(m_rf_pulse: rf.RfWaveform, m_z_bounds: tuple,m_output_dir: str = "./results/") -> None:
    """Exports resampled RF waveform data and spatial slice profiles to TSV files.

    Args:
        m_rf_pulse (rf.RfWaveform): The fully populated RF waveform object.
        m_output_dir (str): Directory where the TSV files will be saved.
    """
    os.makedirs(m_output_dir, exist_ok=True)
    m_output_path = Path(m_output_dir)
    
    # 1. EXPORT RESAMPLED RF WAVEFORM (Temporal Dimension: Nrf)
    df_rf = pd.DataFrame({
        'Time_Index': np.arange(1, len(m_rf_pulse.rf_waveform) + 1),
        'RF_Real_G': np.real(m_rf_pulse.rf_waveform),
        'RF_Imag_G': np.imag(m_rf_pulse.rf_waveform),
        'RF_Magnitude_G': np.abs(m_rf_pulse.rf_waveform)
    })
    rf_path = m_output_path / "scaled_rf_waveform.tsv"
    df_rf.to_csv(rf_path, sep='\t', index=False)
    logger.info(f"RF Waveform profile successfully exported to: {rf_path}")
    
    # 2. EXPORT SLICE PROFILE (Spatial Dimension: Nz)
    # Recreate the exact spatial axis used inside calc_FlipRF
    # (Assuming a standard 100-point grid or matching the length of alpha)
    nz_points = len(m_rf_pulse.alpha)
    z_axis = np.linspace(m_z_bounds[0], m_z_bounds[1], nz_points)  # Dummy range placeholder matching test bounds
    
    df_slice = pd.DataFrame({
        'Z_Position_m': z_axis,
        'Flip_Angle_Deg': m_rf_pulse.alpha
    })
    slice_path = m_output_path / "simulated_slice_profile.tsv"
    df_slice.to_csv(slice_path, sep='\t', index=False)
    logger.info(f"Slice profile distribution successfully exported to: {slice_path}")

def plot_rf_and_profile_dynamic(m_rf_pulse: rf.RfWaveform, m_refocus_rf: rf.RfWaveform, m_z_bounds: tuple, m_nz: int, m_save_path: Path) -> None:
    """Generates a matplotlib window to visually check the RF shapes, Bloch flip angle profiles, and Normalized Mt."""
    z_axis = np.linspace(m_z_bounds[0], m_z_bounds[1], m_nz)
    time_exc = np.linspace(0, m_rf_pulse.tau * 1e3, len(m_rf_pulse.rf_waveform)) # ms
    time_ref = np.linspace(0, m_refocus_rf.tau * 1e3, len(m_refocus_rf.rf_waveform)) # ms

    # Création d'une grille 2 lignes x 3 colonnes
    fig, axs = plt.subplots(2, 4, figsize=(18, 8))
    fig.suptitle("StimFit Python RF Module - Validation Plots", fontsize=14, fontweight='bold')

    # --- COLONNE 1 : RF Waveforms ---
    axs[0, 0].plot(time_exc, np.real(m_rf_pulse.rf_waveform), label='Real (I)', color='tab:blue')
    axs[0, 0].plot(time_exc, np.imag(m_rf_pulse.rf_waveform), label='Imag (Q)', color='tab:orange', linestyle='--')
    axs[0, 0].plot(time_exc, np.abs(m_rf_pulse.rf_waveform), label='Magnitude', color='black', alpha=0.5)
    axs[0, 0].set_title(f"Excitation Waveform ({m_rf_pulse.angle}°)")
    axs[0, 0].set_xlabel("Time (ms)")
    axs[0, 0].set_ylabel("Amplitude")
    axs[0, 0].grid(True)
    axs[0, 0].legend()

    axs[1, 0].plot(time_ref, np.real(m_refocus_rf.rf_waveform), label='Real (I)', color='tab:red')
    axs[1, 0].plot(time_ref, np.imag(m_refocus_rf.rf_waveform), label='Imag (Q)', color='tab:orange', linestyle='--')
    axs[1, 0].plot(time_ref, np.abs(m_refocus_rf.rf_waveform), label='Magnitude', color='black', alpha=0.5)
    axs[1, 0].set_title(f"Refocusing Waveform ({m_refocus_rf.angle}°)")
    axs[1, 0].set_xlabel("Time (ms)")
    axs[1, 0].set_ylabel("Amplitude")
    axs[1, 0].grid(True)
    axs[1, 0].legend()

        # --- COLONNE 2 : Gradient ---
    axs[0, 1].plot(time_exc, np.real(m_rf_pulse.G), label='Grad Exc', color='tab:blue')
    axs[0, 1].set_title(f"Gradient")
    axs[0, 1].set_xlabel("Time (ms)")
    axs[0, 1].set_ylabel("Amplitude")
    axs[0, 1].grid(True)
    axs[0, 1].legend()

    axs[1, 1].plot(time_ref, np.real(m_refocus_rf.G), label='Grad Ref', color='tab:red')
    axs[1, 1].set_title(f"Gradient")
    axs[1, 1].set_xlabel("Time (ms)")
    axs[1, 1].set_ylabel("Amplitude")
    axs[1, 1].grid(True)
    axs[1, 1].legend()

    # --- COLONNE 3 : Flip Angle Profiles ---
    axs[0, 2].plot(z_axis*100, m_rf_pulse.alpha, color='tab:blue', lw=2)
    axs[0, 2].set_title("Excitation Profile (Degrees)")
    axs[0, 2].set_xlabel("Position (cm)")
    axs[0, 2].set_ylabel("Flip Angle (Degrees)")
    axs[0, 2].grid(True)

    axs[1, 2].plot(z_axis*100, m_refocus_rf.alpha, color='tab:red', lw=2)
    axs[1, 2].set_title("Refocusing Profile (Degrees)")
    axs[1, 2].set_xlabel("Position (cm)")
    axs[1, 2].set_ylabel("Flip Angle (Degrees)")
    axs[1, 2].grid(True)

    # --- COLONNE 4 : Normalized Mt (au) ---
    # Excitation : Mt = sin(alpha)
    Mt_exc = np.sin(np.radians(m_rf_pulse.alpha))
    axs[0, 3].plot(z_axis*100, Mt_exc, color='tab:blue', lw=2)
    axs[0, 3].set_title("Excitation Profile - Mt (au)")
    axs[0, 3].set_xlabel("Position (cm)")
    axs[0, 3].set_ylabel("Mt (au)")
    axs[0, 3].set_ylim(0, 1.05)
    axs[0, 3].grid(True)

    # Refocalisation : Efficacité = sin^2(alpha/2)
    Mt_ref = np.sin(np.radians(m_refocus_rf.alpha / 2.0))**2
    axs[1, 3].plot(z_axis*100, Mt_ref, color='tab:red', lw=2)
    axs[1, 3].set_title("Refocusing Profile - Mt (au)")
    axs[1, 3].set_xlabel("Position (cm)")
    axs[1, 3].set_ylabel("Mt (au)")
    axs[1, 3].set_ylim(0, 1.05)
    axs[1, 3].grid(True)

    plt.tight_layout()
    plt.savefig(m_save_path)
    plt.close()
    logger.info(f'Figure saved in {m_save_path}')
    return None

def main():
    parser = argparse.ArgumentParser(description="Test RF with variable bounds")
    parser.add_argument('--bound', type=float, default=2.5e-2, help='Symmetric limit for m_z_bounds (m)')
    args = parser.parse_args()
    
    bound_val = args.bound
    sim_bounds_z = (-bound_val, bound_val)
    
    # Définition des dossiers de sortie dynamiques basés sur le bound
    out_base = Path(f"./results/bound_{bound_val}_128_irstea")
    out_exc = out_base / "exc"
    out_ref = out_base / "ref"
    save_fig = out_base / f"result_bound_{bound_val}.png"
    # ----------------------

    log_dir = "./log"
    timestr = time.strftime("%Y%m%d-%H%M%S")
    os.makedirs(log_dir, exist_ok=True)
    setup_logging(log_dir, f"pulseReading_bound{bound_val}_{timestr}.log")
    
    logger.info(f'Starting validation with sim_bounds_z = {sim_bounds_z}')

    excitation_file_normsar = Path('/mnt/c/d/mri_workspace/config/pulses/Simulation_SEMC_3mmSlices/VE11E/excitation_normal_grad.txt')
    refocalisation_file_normsar = Path('/mnt/c/d/mri_workspace/config/pulses/Simulation_SEMC_3mmSlices/VE11E/refocalisation_normal_grad.txt')

    excitation_file_lowsar = Path('/mnt/c/d/mri_workspace/config/pulses/Simulation_SEMC_3mmSlices/VE11E/excitation_lowSAR_Grad.txt')
    refocalisation_file_lowsar = Path('/mnt/c/d/mri_workspace/config/pulses/Simulation_SEMC_3mmSlices/VE11E/refocalisation_lowSAR_Grad.txt')
    
    excitation_file_irstea = Path('/mnt/c/d/mri_workspace/config/pulses/irstea_fast_rf_excitation_grad.txt')
    refocalisation_file_irstea = Path('/mnt/c/d/mri_workspace/config/pulses/irstea_fast_rf_refocalisation_grad.txt')

    pulse_excitation_normal = rf.RfWaveform(tau=3.07e-3, angle=90.0, G=0.0, ref=1.0, phase=0.0, path=excitation_file_normsar)
    pulse_refocus_normal = rf.RfWaveform(tau=2.95e-3, angle=180.0, G=0.0, ref=0.0, phase=90.0, path=refocalisation_file_normsar)

    pulse_excitation_lowsar = rf.RfWaveform(tau=2.56e-3, angle=90.0, G=0.0, ref=1.0, phase=0.0, path=excitation_file_lowsar)
    pulse_refocus_lowsar = rf.RfWaveform(tau=3.84e-3, angle=180.0, G=0.0, ref=0.0, phase=90.0, path=refocalisation_file_lowsar)
    
    pulse_excitation_irstea_fast= rf.RfWaveform(tau=2.77e-3, angle=90.0, G=0.0, ref=1.0, phase=0.0, path=excitation_file_irstea)
    pulse_refocus_lowsar_irstea_fast = rf.RfWaveform(tau=2.84e-3, angle=180.0, G=0.0, ref=0.0, phase=90.0, path=refocalisation_file_irstea)

    sim_points_z = 128

    logger.info("Processing Excitation Pulse...")
    m_excitation_rf = tool.get_RF(m_RF=pulse_excitation_irstea_fast, m_Nrf= 2770, m_Dz=sim_bounds_z, m_Nz=sim_points_z)

    logger.info("Processing Refocusing Pulse...")
    m_refocus_rf = tool.get_RF(m_RF=pulse_refocus_lowsar_irstea_fast, m_Nrf=2840, m_Dz=sim_bounds_z, m_Nz=sim_points_z)
    
    print(f"Gradient moyen Excitation : {np.mean(np.abs(m_excitation_rf.G)*1e3):.3f} mT/m")
    print(f"Gradient moyen Refocalisation : {np.mean(np.abs(m_refocus_rf.G)*1e3):.3f} mT/m")
    if m_excitation_rf is not None and m_refocus_rf is not None:
        logger.info("Exporting analytical data...")
        export_test_data_to_tsv(m_excitation_rf, sim_bounds_z, m_output_dir=str(out_exc))
        export_test_data_to_tsv(m_refocus_rf, sim_bounds_z, m_output_dir=str(out_ref))
        
        # Astuce : on modifie un peu plot_rf_and_profile pour qu'il prenne le chemin de sauvegarde
        plot_rf_and_profile_dynamic(m_excitation_rf, m_refocus_rf, m_z_bounds=sim_bounds_z, m_nz=sim_points_z, m_save_path=save_fig)
    else:
        logger.error("An error occurred. Aborting plot.")


if __name__ == '__main__':
    main()