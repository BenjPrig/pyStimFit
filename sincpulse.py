import numpy as np
import matplotlib.pyplot as plt
import pyStimFit.rf_tools.class_rf as rf
import pyStimFit.rf_tools.rf_tools as tool

# 1. Paramètres physiques du test
gamma = 2 * np.pi * 42.575e6   # rad / (s * T)
tau = 3.0e-3                   # Durée de l'impulsion : 3 ms
Nrf = 512                      # Nombre d'échantillons temporels
tbw = 4.0                      # Time-Bandwidth Product
slice_thickness = 3.0e-3       # Épaisseur de coupe cible : 3 mm

# 2. Calcul de la bande passante (BW) et du gradient constant Gz (en T/m)
bw = tbw / tau
Gz_Tm = (2 * np.pi * bw) / (gamma * slice_thickness)

# 3. Génération de l'impulsion sinc apodisée par une fenêtre de Hanning
t = np.linspace(-tau / 2, tau / 2, Nrf)
sinc_wave = np.sinc(bw * t) * np.hanning(Nrf)

rf_exc = rf.RfWaveform(
    rf_waveform=sinc_wave.astype(complex),
    tau=tau,
    angle=90.0,
    G=Gz_Tm,
    ref=1.0,
    phase=0.0
)

rf_ref = rf.RfWaveform(
    rf_waveform=sinc_wave.astype(complex),
    tau=tau,
    angle=180.0,
    G=Gz_Tm,
    ref=0.0,
    phase=90.0
)

# 4. Mise à l'échelle et simulation de Bloch sur une grille fine
z_bounds = (-1.0e-2, 1.0e-2)   # Fenêtre de -1 cm à +1 cm
Nz = 256
z_mm = np.linspace(z_bounds[0], z_bounds[1], Nz) * 1e3  # Position en mm

rf_exc = tool.scale_RF(rf_exc)
rf_exc = tool.calc_FlipRF(rf_exc, m_Dz=z_bounds, m_Nz=Nz, m_Gbg=0.0)

rf_ref = tool.scale_RF(rf_ref)
rf_ref = tool.calc_FlipRF(rf_ref, m_Dz=z_bounds, m_Nz=Nz, m_Gbg=0.0)

# 5. Tracé visuel de vérification (grille 2x3)
fig, axs = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle("Validation Bloch Simulator - Impulsion Sinc Hanning (Coupe cible = 3 mm)", fontsize=13, fontweight="bold")

time_ms = np.linspace(0, tau * 1e3, Nrf)
half_slice_mm = (slice_thickness * 1e3) / 2.0  # +/- 1.5 mm

# --- Ligne 1 : Excitation 90° ---
axs[0, 0].plot(time_ms, np.real(rf_exc.rf_waveform) * 1e6, color="tab:blue", label="Real (µT)")
axs[0, 0].set_title("RF Excitation (90°)")
axs[0, 0].set_xlabel("Temps (ms)")
axs[0, 0].set_ylabel("B1 (µT)")
axs[0, 0].grid(True)

axs[0, 1].plot(z_mm, rf_exc.alpha, color="tab:blue", lw=2)
axs[0, 1].axhline(90, color="gray", linestyle="--", alpha=0.7, label="Cible 90°")
axs[0, 1].axvspan(-half_slice_mm, half_slice_mm, color="tab:blue", alpha=0.12, label="Coupe 3 mm")
axs[0, 1].set_title("Profil d'angle Excitation (°)")
axs[0, 1].set_xlabel("Position z (mm)")
axs[0, 1].set_ylabel("Angle (degrés)")
axs[0, 1].legend()
axs[0, 1].grid(True)

Mt_exc = np.sin(np.radians(rf_exc.alpha))
axs[0, 2].plot(z_mm, Mt_exc, color="tab:blue", lw=2)
axs[0, 2].axhline(0.5, color="gray", linestyle=":", label="Mi-hauteur (FWHM)")
axs[0, 2].axvspan(-half_slice_mm, half_slice_mm, color="tab:blue", alpha=0.12)
axs[0, 2].set_title("Profil Mt Excitation : sin(α)")
axs[0, 2].set_xlabel("Position z (mm)")
axs[0, 2].set_ylabel("Mt (u.a.)")
axs[0, 2].set_ylim(-0.05, 1.05)
axs[0, 2].legend()
axs[0, 2].grid(True)

# --- Ligne 2 : Refocalisation 180° ---
axs[1, 0].plot(time_ms, np.real(rf_ref.rf_waveform) * 1e6, color="tab:red", label="Real (µT)")
axs[1, 0].set_title("RF Refocalisation (180°)")
axs[1, 0].set_xlabel("Temps (ms)")
axs[1, 0].set_ylabel("B1 (µT)")
axs[1, 0].grid(True)

axs[1, 1].plot(z_mm, rf_ref.alpha, color="tab:red", lw=2)
axs[1, 1].axhline(180, color="gray", linestyle="--", alpha=0.7, label="Cible 180°")
axs[1, 1].axvspan(-half_slice_mm, half_slice_mm, color="tab:red", alpha=0.12, label="Coupe 3 mm")
axs[1, 1].set_title("Profil d'angle Refocalisation (°)")
axs[1, 1].set_xlabel("Position z (mm)")
axs[1, 1].set_ylabel("Angle (degrés)")
axs[1, 1].legend()
axs[1, 1].grid(True)

Mt_ref = np.sin(np.radians(rf_ref.alpha / 2.0)) ** 2
axs[1, 2].plot(z_mm, Mt_ref, color="tab:red", lw=2)
axs[1, 2].axhline(0.5, color="gray", linestyle=":", label="Mi-hauteur (FWHM)")
axs[1, 2].axvspan(-half_slice_mm, half_slice_mm, color="tab:red", alpha=0.12)
axs[1, 2].set_title("Efficacité Refocalisation : sin²(α/2)")
axs[1, 2].set_xlabel("Position z (mm)")
axs[1, 2].set_ylabel("Efficacité (u.a.)")
axs[1, 2].set_ylim(-0.05, 1.05)
axs[1, 2].legend()
axs[1, 2].grid(True)

plt.tight_layout()
plt.savefig("validation_sinc_reference.png", dpi=150)
plt.show()