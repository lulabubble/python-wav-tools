
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for Termux
import matplotlib.pyplot as plt

# ==============================================================================
# CORE FUNCTIONS
# ==============================================================================

def I_k_branchless(t, s_k, df_k):
    """Branchless contribution of a single slope."""
    x = df_k * t
    phase = np.exp(1j * np.pi * s_k * x)
    bracket = np.sinc(x) - 1j * s_k * x * (np.sinc(0.5 - x) + np.sinc(0.5 + x))
    return 0.5 * df_k * phase * bracket

def A_envelope(t, df_L, df_R):
    """Pure envelope A(t) = I_L(t) + I_R(t) without the carrier wave."""
    return I_k_branchless(t, -1, df_L) + I_k_branchless(t, +1, df_R)

def cumulative_trapezoid_np(y, x):
    """Pure NumPy implementation of cumulative trapezoidal integration."""
    dx = np.diff(x)
    integrand = 0.5 * (y[:-1] + y[1:]) * dx
    return np.concatenate(([0.0], np.cumsum(integrand)))

# ==============================================================================
# PARAMETERS
# ==============================================================================
fs = 48000.0
f0_A4 = 440.0
df_R_A4 = f0_A4 * (2**(1/12) - 1)
df_L_A4 = f0_A4 * (1 - 2**(-1/12))
df_avg = (df_L_A4 + df_R_A4) / 2.0  # ~25.43 Hz

f_notes = [
    f0_A4 * 2**(-1/12),  # G#4 (~415.30 Hz)
    f0_A4,               # A4  (440.00 Hz)
    f0_A4 * 2**(1/12)    # A#4 (~466.16 Hz)
]

print("=" * 70)
print("DERIVATIVE, SPECTRAL FLUX, AND COLA TESTS")
print(f"NumPy version: {np.__version__}")
print("=" * 70)

# ==============================================================================
# TEST 1: Antisymmetry of the derivative (Symmetric case)
# ==============================================================================
print("\n[Test 1] Antisymmetry of derivative (symmetric envelope)")
df_sym = 25.0
t_sym = np.linspace(-0.06, 0.06, 10001)
A_sym = np.real(A_envelope(t_sym, df_sym, df_sym)) 
dA_sym_dt = np.gradient(A_sym, t_sym)

center = len(t_sym) // 2
antisym_error = np.max(np.abs(dA_sym_dt[:center] + dA_sym_dt[-1:center:-1]))
print(f"  Max antisymmetry error |dA(t) + dA(-t)|: {antisym_error:.2e}")
assert antisym_error < 1e-8, "Derivative is not antisymmetric"
print("✓ Passed")

# ==============================================================================
# TEST 2: Perfect recovery via integration
# ==============================================================================
print("\n[Test 2] Envelope recovery via numerical integration")
t_int = np.linspace(-0.1, 0.1, 20001)
A_orig = np.real(A_envelope(t_int, df_L_A4, df_R_A4))
dA_dt = np.gradient(A_orig, t_int)

A_recovered_raw = cumulative_trapezoid_np(dA_dt, t_int)
A_recovered = A_recovered_raw + A_orig[0]

main_lobe_mask = np.abs(t_int) < 0.05
recovery_error = np.max(np.abs(A_recovered[main_lobe_mask] - A_orig[main_lobe_mask]))
print(f"  Initial envelope value at t_start: {A_orig[0]:.4e}")
print(f"  Max recovery error in main lobe: {recovery_error:.2e}")
assert recovery_error < 1e-4, "Integration does not recover the original envelope"
print("✓ Passed")

# ==============================================================================
# TEST 3: Spectral Flux (Two humps in BASEBAND envelope derivative)
# ==============================================================================
print("\n[Test 3] Spectral Flux validation (Two humps at +/- df_avg)")
n_fft = 65536
t_fft = (np.arange(n_fft) - n_fft // 2) / fs

A_fft_env = np.real(A_envelope(t_fft, df_L_A4, df_R_A4))
dA_fft_dt = np.gradient(A_fft_env, t_fft)

DFT_dA = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(dA_fft_dt)))
freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, 1/fs))
spectrum_dA = np.abs(DFT_dA) / n_fft

idx_0 = np.argmin(np.abs(freqs - 0.0))
idx_left = np.argmin(np.abs(freqs - (-df_avg)))
idx_right = np.argmin(np.abs(freqs - df_avg))

val_0 = spectrum_dA[idx_0]
val_left = spectrum_dA[idx_left]
val_right = spectrum_dA[idx_right]

print(f"  Spectrum magnitude at 0 Hz (should be ~0): {val_0:.4e}")
print(f"  Spectrum magnitude at -{df_avg:.1f} Hz (left hump): {val_left:.4f}")
print(f"  Spectrum magnitude at +{df_avg:.1f} Hz (right hump): {val_right:.4f}")

assert val_0 < 1e-4, "Spectrum must have a null at 0 Hz"
assert val_left > val_0 * 100, "Left hump must be significantly higher than DC null"
assert val_right > val_0 * 100, "Right hump must be significantly higher than DC null"
print("✓ Passed")

# ==============================================================================
# TEST 4: 3-Note COLA Property (FIXED MASK)
# ==============================================================================
print("\n[Test 4] 3-Note COLA property (Perfect reconstruction)")
freqs_fine = np.linspace(380, 500, 10000)
H_sum = np.zeros_like(freqs_fine)

for f0 in f_notes:
    df_r = f0 * (2**(1/12) - 1)
    df_l = f0 * (1 - 2**(-1/12))
    
    H_note = np.zeros_like(freqs_fine)
    for i, f in enumerate(freqs_fine):
        if f0 - df_l <= f <= f0:
            H_note[i] = 0.5 * (1 + np.cos(np.pi * (f - f0) / df_l))
        elif f0 < f <= f0 + df_r:
            H_note[i] = 0.5 * (1 + np.cos(np.pi * (f - f0) / df_r))
            
    H_sum += H_note

# FIX: The sum of these 3 specific notes is exactly 1.0 ONLY within their 
# combined coverage range [f_notes[0], f_notes[-1]]. Outside this range, 
# adjacent notes (like G4 or B4) are required to maintain the sum of 1.0.
cola_mask = (freqs_fine >= f_notes[0]) & (freqs_fine <= f_notes[-1])
cola_error = np.max(np.abs(H_sum[cola_mask] - 1.0))
print(f"  Max COLA deviation (H1+H2+H3 = 1): {cola_error:.2e}")
assert cola_error < 1e-14, "COLA property violated for 3 adjacent notes"
print("✓ Passed")

print("\n" + "=" * 70)
print("ALL 4 TESTS PASSED SUCCESSFULLY")
print("=" * 70)

# ==============================================================================
# VISUALIZATION BLOCK
# ==============================================================================
print("\nGenerating visualization plots...")

# --- Plot 1: Time Domain ---
t_plot1 = np.linspace(-0.06, 0.06, 5001)
A_plot1 = np.real(A_envelope(t_plot1, df_L_A4, df_R_A4))
dA_plot1 = np.gradient(A_plot1, t_plot1)

fig1, (ax1_top, ax1_bot) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax1_top.plot(t_plot1 * 1000, A_plot1, 'b', lw=2, label='Envelope A(t)')
ax1_top.set_ylabel('Amplitude')
ax1_top.set_title('Time Domain: Envelope and its Derivative (Onset/Offset Detector)')
ax1_top.grid(True, alpha=0.3)
ax1_top.legend()

ax1_bot.plot(t_plot1 * 1000, dA_plot1, 'r', lw=1.5, label="Derivative dA/dt")
ax1_bot.axhline(0, color='k', lw=1, linestyle='--')
ax1_bot.set_xlabel('Time (ms)')
ax1_bot.set_ylabel('Amplitude')
ax1_bot.grid(True, alpha=0.3)
ax1_bot.legend()
ax1_bot.annotate('Onset (Positive Flux)', xy=(-20, 15), xytext=(-35, 25),
                 arrowprops=dict(arrowstyle='->', color='r'), fontsize=9)
ax1_bot.annotate('Offset (Negative Flux)', xy=(20, -15), xytext=(25, -30),
                 arrowprops=dict(arrowstyle='->', color='r'), fontsize=9)

plt.tight_layout()
plt.savefig('plot1_envelope_derivative.png', dpi=150, bbox_inches='tight')
print("✓ Saved: plot1_envelope_derivative.png")
plt.close(fig1)

# --- Plot 2: Frequency Domain (Baseband Spectral Flux) ---
fig2, ax2 = plt.subplots(figsize=(10, 5))
spectrum_A = np.abs(np.fft.fftshift(np.fft.fft(np.fft.ifftshift(A_fft_env)))) / n_fft

ax2.plot(freqs, spectrum_A, 'b', lw=2, label='Envelope Spectrum |F{A(t)}| (Lowpass)')
ax2.plot(freqs, spectrum_dA, 'r', lw=1.5, label='Derivative Spectrum |F{dA/dt}| (Flux)')

ax2.axvline(0, color='k', linestyle=':', label='DC (0 Hz)')
ax2.axvline(-df_avg, color='g', linestyle='--', alpha=0.7, label=f'-df_avg ({-df_avg:.1f} Hz)')
ax2.axvline(df_avg, color='g', linestyle='--', alpha=0.7, label=f'+df_avg ({df_avg:.1f} Hz)')

ax2.set_xlabel('Frequency (Hz)')
ax2.set_ylabel('Magnitude')
ax2.set_title('Frequency Domain: Spectral Flux "Two Humps" (Baseband)')
ax2.set_xlim([-60, 60])
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.savefig('plot2_spectral_flux.png', dpi=150, bbox_inches='tight')
print("✓ Saved: plot2_spectral_flux.png")
plt.close(fig2)

# --- Plot 3: Integration Verification ---
fig3, ax3 = plt.subplots(figsize=(10, 5))
ax3.plot(t_int * 1000, A_orig, 'b', lw=2, label='Original Envelope A(t)')
ax3.plot(t_int * 1000, A_recovered, 'r.', markersize=2, label='Recovered via integral(dA/dt) + C')
ax3.set_xlabel('Time (ms)')
ax3.set_ylabel('Amplitude')
ax3.set_title('Integration Verification: Recovered matches Original')
ax3.set_xlim([-50, 50])
ax3.grid(True, alpha=0.3)
ax3.legend()

plt.tight_layout()
plt.savefig('plot3_integration_recovery.png', dpi=150, bbox_inches='tight')
print("✓ Saved: plot3_integration_recovery.png")
plt.close(fig3)

# --- Plot 4: 3-Note COLA Property ---
fig4, ax4 = plt.subplots(figsize=(10, 5))
colors = ['#ff9999', '#99ff99', '#9999ff']
for idx, f0 in enumerate(f_notes):
    df_r = f0 * (2**(1/12) - 1)
    df_l = f0 * (1 - 2**(-1/12))
    H_note = np.zeros_like(freqs_fine)
    for i, f in enumerate(freqs_fine):
        if f0 - df_l <= f <= f0:
            H_note[i] = 0.5 * (1 + np.cos(np.pi * (f - f0) / df_l))
        elif f0 < f <= f0 + df_r:
            H_note[i] = 0.5 * (1 + np.cos(np.pi * (f - f0) / df_r))
    ax4.fill_between(freqs_fine, 0, H_note, color=colors[idx], alpha=0.5, 
                     label=f'Note {idx+1} (f0={f0:.1f} Hz)')

ax4.plot(freqs_fine, H_sum, 'k-', lw=2.5, label='Sum of all 3 filters (COLA)')
ax4.axhline(1.0, color='k', linestyle='--', alpha=0.5)

ax4.set_xlabel('Frequency (Hz)')
ax4.set_ylabel('Magnitude Response')
ax4.set_title('3-Note COLA Property: Perfect Reconstruction in Overlap')
ax4.set_xlim([390, 490])
ax4.set_ylim([0, 1.2])
ax4.grid(True, alpha=0.3)
ax4.legend()

plt.tight_layout()
plt.savefig('plot4_3note_cola.png', dpi=150, bbox_inches='tight')
print("✓ Saved: plot4_3note_cola.png")
plt.close(fig4)

print("\nDone! All tests passed and plots generated.")

