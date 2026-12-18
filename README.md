# pyStimFit - RF Tools Module

Python module that simulates RF pulses (excitation / refocusing, including VERSE low-SAR pulses) with a
Bloch simulation and returns the **flip angle profile alpha(z)** across the slice, in degrees, ready to be
inserted in an EPG model (RELAXO / MWF-type multi-echo sequences).

Adapted from the MATLAB StimFit toolbox (R. M. Lebel).

## Features

- Bloch simulation **without relaxation**, along a **single axis (z)**, vectorized over positions.
- Exact rotation at each time step (Rodrigues) around B_eff = (B1 cos(phi), B1 sin(phi), Gz·z + dB0),
  instead of the old "precession then nutation" splitting.
- Time-varying slice-select gradient Gz(t) (VERSE pulses supported).
- Readers for Siemens simulation exports (`.txt`, including the full sequence export), Siemens `.pta`,
  Varian `.RF`, GE `.rho`.
- Complex transition terms for an EPG model, **Mxy_out = a·Mxy + b·conj(Mxy) + c·Mz**,
  **Mz_out = g·Mz + Re(conj(e)·Mxy)**, per z position (`calc_transition`).
- Gradient moments before / inside / after the RF window (`gradient_moments`), to apply crushers and
  rewinders as k-shifts in the EPG.
- Timing guard: a warning when tau and the number of rows are inconsistent.
- Validation script with automatic checks, TSV / JSON exports and a diagnostic figure.

## Dependencies

- Python >= 3.9, numpy, pandas, matplotlib
- tkinter (optional; file selector when no path is given)
- `utils.base_logger.setup_logging` is **not** part of this package; `main_slice_profile.py` falls back to a
  basic console + file logger if it is missing.

## Layout

| File | Role |
|---|---|
| `class_rf.py` | `RfWaveform` dataclass (waveform, gradient, timing, results) |
| `rf_constructor.py` | File readers / waveform construction |
| `rf_tools.py` | `read_RF`, `get_RF`, `calc_FlipRF`, `calc_transition`, `gradient_moments`, timing checks |
| `pulse_sim.py` | Bloch solver and `estimate_rewinder_area` |
| `main_slice_profile.py` | Validation / export script |


## Quickstart

```bash
python main_slice_profile.py --pulse-set lowsar --bound 0.025 --nz 513
python main_slice_profile.py --exc-file exc.txt --ref-file ref.txt --dt-us 1.0 --nominal-thickness-mm 3
```

Options: `--pulse-set {normal,lowsar,irstea}`, `--exc-file`, `--ref-file`, `--bound` (m), `--nz` (forced odd),
`--nrf`, `--dt-us`, `--output-dir`, `--nominal-thickness-mm`, `--angle-tol`, `--edge-tol`,
`--thickness-tol`, `--strict` (exit code 2 on any warning). Exit code 1 on a read error.

```python
import pyStimFit.rf_tools.class_rf as rf
import pyStimFit.rf_tools.rf_tools as tool

pulse = rf.RfWaveform(path="refocalisation_lowSAR_Grad.txt", angle=180.0, ref=0.0, phase=90.0)
pulse = tool.get_RF(pulse, m_Nrf=None, m_Dz=(-0.025, 0.025), m_Nz=513, m_dt=1e-6)
alpha_deg, z = pulse.alpha, pulse.z
terms = tool.calc_transition(pulse, (-0.025, 0.025), 513)     # a, b, c, e, g
moments = tool.gradient_moments(pulse, slice_thickness=4.8e-3)
```

## Conventions and units

- SI units internally: B1 in T, G in T/m, z in m, tau in s; gamma = 2π·42.575 MHz/T.
- Siemens `.txt` files: B1 column read in µT, ZGradient in mT/m.
- Bloch convention dM/dt = γ M × B. This is the opposite rotation sense to Hargreaves' `bloch.c`:
  Mz and |Mxy| are identical, Mxy is complex-conjugated. No difference for a real RF (phase 0/180°).
- Starting from Mz = 1, alpha(z) = arctan2(|Mxy|, Mz). It does not depend on the global phase, on `ref`,
  or on gradient lobes before / after the RF.

### tau = duration of the whole file

`tau` must be the duration of **all** rows of the waveform (zero-B1 padding and gradient tails included),
i.e. `tau = N_rows × dt`. Giving the RF duration only (e.g. 2.56 ms for a file of 4220 rows) compresses the
file in time and distorts the slice profile (wrong FWHM, wrong alpha). `get_RF` now takes it from
`m_dt` or the file header (`; Time Step = N SRT`, SRT = 100 ns, inferred), and warns if a user tau conflicts.
Leave `m_Nrf=None` to keep the native resolution.

### Refocusing lobe (`ref`)

`ref` multiplies the (negative) gradient area from the |B1| centroid to the end of the waveform and applies it
as a rewinder. `ref=1` equals the historical −½ total area for a symmetric constant-G pulse. For files that
already contain the rewinding (VERSE / low-SAR exports with a gradient tail), use `ref=0`.
Crushers are not part of alpha(z); handle them with `gradient_moments` and k-shifts in the EPG.

## Supported formats

| Format | Status |
|---|---|
| Siemens simulation `.txt` (cut pulses, full sequence export) | tested |
| Siemens `.pta` | untested, based on an assumed format |
| Varian `.RF`, GE `.rho` | untested |

## RfWaveform fields

`path`, `angle` (deg), `tau` (s, whole waveform), `dt` (s), `G` (scalar or array; a user value passed to
`get_RF` is read as mT/m), `ref`, `phase` (deg), `rf_waveform` (complex, T), `z` (m), `alpha` (deg).

## Outputs (per pulse, in `<output-dir>/<set>_bound_<b>_nz<n>/{exc,ref}/`)

- `scaled_rf_waveform.tsv`: `Time_s`, `RF_Real_uT`, `RF_Imag_uT`, `RF_Magnitude_uT`, `Gz_mT_per_m`
- `simulated_slice_profile.tsv`: `Z_Position_m`, `Flip_Angle_Deg`
- `transition_terms.tsv`: z, Re/Im of a, b, c, e, and g
- `pulse_info.json`: metadata, metrics (alpha(0), FWHM, edge alpha, ...), gradient moments, warnings
- `result_bound_<b>.png`: RF, gradient, alpha(z) and Mt for both pulses

## Limitations

- No relaxation (T1/T2), no off-resonance distribution beyond `m_df`; a single z axis (X/Y gradients not simulated).
- Uniformly sampled waveforms only.
- Use an **odd** Nz (so that z = 0 is sampled). Nz ≈ 129 is enough for slice integrals; phase-sensitive
  outputs (transition terms with crusher moments of ~3 cycles/mm) need Nz ≥ 513.
- Phase convention conjugate to `bloch.c`.

## Validation

- Agreement of ~1e-13 on Mz and |Mxy| with Hargreaves' compiled `bloch.c` (via Woods' ctypes wrapper) on the
  excitation and refocusing lowSAR files. One-off check, not included in the repository.
- Transition terms reproduce a full simulation of a random state to ~1e-13; |a| = cos²(α/2), |b| = sin²(α/2).

## Known issues / TODO

- Unit inconsistency: `G` in `RfWaveform` is commented as T/m, but a user value passed to `get_RF` is read as mT/m
  (`G_INPUT_TO_SI = 1e-3`).
- SRT = 10 µs choose from simulation files.
- B1 map support.

## Credits

- Lebel, R., & Wilman, A. (2010). Transverse relaxometry with stimulated echo compensation. Magnetic Resonance in Medicine, 64, null. https://doi.org/10.1002/mrm.22487


## License

To be defined.
