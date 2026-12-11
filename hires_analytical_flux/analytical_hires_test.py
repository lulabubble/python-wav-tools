
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ==============================================================================
# 1. CORE ANALYTICAL FUNCTIONS
# ==============================================================================
def _sinc_deriv(u):
    p2, p4, p6, p8 = np.pi**2, np.pi**4, np.pi**6, np.pi**8
    u2, u4, u6 = u*u, u**4, u**6
    taylor = -p2*u/3 + p4*u*u2/30 - p6*u*u4/840 + p8*u*u6/45360
    safe_u = np.where(np.abs(u) < 1e-3, 1.0, u)
    direct = (np.cos(np.pi * safe_u) - np.sinc(safe_u)) / safe_u
    return np.where(np.abs(u) < 1e-3, taylor, direct)

def slope_kernel(t, df_k):
    a = float(df_k)
    x = a * np.asarray(t, dtype=np.float64)
    pi = np.pi
    g_x = np.exp(1j*pi*x) * np.sinc(x)
    g_p = np.exp(1j*pi*(x+0.5)) * np.sinc(x+0.5)
    g_m = np.exp(1j*pi*(x-0.5)) * np.sinc(x-0.5)
    return (a / 4.0) * (2.0*g_x + g_p + g_m)

def slope_kernel_deriv(t, df_k):
    a = float(df_k)
    x = a * np.asarray(t, dtype=np.float64)
    pi = np.pi
    s_x, d_x = np.sinc(x), _sinc_deriv(x)
    s_p, d_p = np.sinc(x + 0.5), _sinc_deriv(x + 0.5)
    s_m, d_m = np.sinc(x - 0.5), _sinc_deriv(x - 0.5)
    gp_x = np.exp(1j*pi*x) * (1j*pi*s_x + d_x)
    gp_p = np.exp(1j*pi*(x+0.5)) * (1j*pi*s_p + d_p)
    gp_m = np.exp(1j*pi*(x-0.5)) * (1j*pi*s_m + d_m)
    return (a*a / 4.0) * (2.0*gp_x + gp_p + gp_m)

def A_envelope(t, df_L, df_R):
    return slope_kernel(-t, df_L) + slope_kernel(t, df_R)

def dA_dt_analytical(t, df_L, df_R):
    return -slope_kernel_deriv(-t, df_L) + slope_kernel_deriv(t, df_R)

def h_kernel(t, f0, df_L, df_R):
    return A_envelope(t, df_L, df_R) * np.exp(1j * 2 * np.pi * f0 * t)

def cumulative_trapezoid_np(y, x):
    dx = np.diff(x)
    integrand = 0.5 * (y[:-1] + y[1:]) * dx
    return np.concatenate(([0.0], np.cumsum(integrand)))

# ==============================================================================
# 2. PARAMETERS
# ==============================================================================
fs = 48000.0
f0_A4 = 440.0
df_R_A4 = f0_A4 * (2**(1/12) - 1)
df_L_A4 = f0_A4 * (1 - 2**(-1/12))
df_avg = (df_L_A4 + df_R_A4) / 2.0
f_notes = [f0_A4 * 2**(-1/12), f0_A4, f0_A4 * 2**(1/12)]

print("=" * 72)
print("ANALYTICAL DERIVATIVE + Hi-Res RECONSTRUCTION (ZERO-DELAY OFFLINE)")
print(f"NumPy version: {np.__version__}")
print("=" * 72)

# ==============================================================================
# 3. TESTS 1-6: MATHEMATICAL VALIDATION
# ==============================================================================
print("\n[Test 1] Analytical vs Numerical derivative")
t_cmp = np.linspace(-0.06, 0.06, 10001)
A_cmp = np.real(A_envelope(t_cmp, df_L_A4, df_R_A4))
dA_num = np.gradient(A_cmp, t_cmp)
dA_ana = np.real(dA_dt_analytical(t_cmp, df_L_A4, df_R_A4))
trim = 100
rel_err = np.max(np.abs(dA_num[trim:-trim] - dA_ana[trim:-trim])) / (np.max(np.abs(dA_ana[trim:-trim])) + 1e-30)
assert rel_err < 1e-5
print(f"  Max relative difference: {rel_err:.2e}  [PASS]")

print("\n[Test 2] Envelope recovery via integration")
t_int = np.linspace(-0.1, 0.1, 100001)
A_orig = np.real(A_envelope(t_int, df_L_A4, df_R_A4))
dA_exact = np.real(dA_dt_analytical(t_int, df_L_A4, df_R_A4))
A_rec = cumulative_trapezoid_np(dA_exact, t_int) + A_orig[0]
rec_err = np.max(np.abs(A_rec[np.abs(t_int) < 0.05] - A_orig[np.abs(t_int) < 0.05]))
assert rec_err < 1e-6
print(f"  Max recovery error: {rec_err:.2e}  [PASS]")

print("\n[Test 3] Analytical vs numerical integration")
for t_val in [0.001, 0.005, 0.01, 0.02]:
    f_grid = np.linspace(0, df_R_A4, 20000)
    hann = 0.5 * (1 + np.cos(np.pi * f_grid / df_R_A4))
    int_num = np.trapezoid(hann * (1j * 2 * np.pi * f_grid) * np.exp(1j * 2 * np.pi * f_grid * t_val), f_grid)
    int_ana = slope_kernel_deriv(t_val, df_R_A4)
    assert np.abs(int_num - int_ana) / (np.abs(int_num) + 1e-30) < 1e-6
print("  [PASS]")

print("\n[Test 4] Spectral Flux validation")
n_fft = 65536
t_fft = (np.arange(n_fft) - n_fft // 2) / fs
dA_fft = np.real(dA_dt_analytical(t_fft, df_L_A4, df_R_A4))
spec_dA = np.abs(np.fft.fftshift(np.fft.fft(np.fft.ifftshift(dA_fft)))) / n_fft
freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, 1/fs))
v0 = spec_dA[np.argmin(np.abs(freqs))]
vL = spec_dA[np.argmin(np.abs(freqs - (-df_avg)))]
vR = spec_dA[np.argmin(np.abs(freqs - df_avg))]
assert v0 < 1e-4 and vL > v0 * 100 and vR > v0 * 100
print("  [PASS]")

print("\n[Test 5] 3-Note COLA property")
freqs_fine = np.linspace(380, 500, 10000)
H_sum = np.zeros_like(freqs_fine)
for f0 in f_notes:
    df_r, df_l = f0 * (2**(1/12) - 1), f0 * (1 - 2**(-1/12))
    for i, f in enumerate(freqs_fine):
        if f0 - df_l <= f <= f0: H_sum[i] += 0.5 * (1 + np.cos(np.pi * (f - f0) / df_l))
        elif f0 < f <= f0 + df_r: H_sum[i] += 0.5 * (1 + np.cos(np.pi * (f - f0) / df_r))
cola_err = np.max(np.abs(H_sum[(freqs_fine >= f_notes[0]) & (freqs_fine <= f_notes[-1])] - 1.0))
assert cola_err < 1e-14
print(f"  COLA max |sum - 1| = {cola_err:.2e}  [PASS]")

print("\n[Test 6] Analytical limit at t=0")
expected = 1j * df_R_A4**2 * (np.pi/2 - 2/np.pi)
actual = slope_kernel_deriv(np.array([0.0]), df_R_A4)[0]
assert np.abs(actual - expected) < 1e-10
print(f"  I'_k(0) = {actual:.6f}  [PASS]")

# ==============================================================================
# 4. TEST 7: Hi-Res Reconstruction (WITH ZERO-DELAY COMPENSATION)
# ==============================================================================
print("\n[Test 7] Hi-Res Reconstruction (OFFLINE ZERO-DELAY COMPENSATION)")
duration, fs_sig, n_sig = 3.0, 48000.0, int(3.0 * 48000)
t_sig = np.arange(n_sig) / fs_sig
phase_mod = 2 * np.pi * 440.0 * t_sig + (2.0 / 3.0) * np.sin(2 * np.pi * 3.0 * t_sig)
x = np.sin(phase_mod)

atk, rel = int(0.050 * fs_sig), int(0.050 * fs_sig)
env = np.ones(n_sig)
env[:atk] = 0.5 * (1 - np.cos(np.pi * np.arange(atk) / atk))
env[-rel:] = 0.5 * (1 + np.cos(np.pi * np.arange(rel) / rel))
x = x * env

kernel_len = 65536
t_k = (np.arange(kernel_len) - kernel_len // 2) / fs_sig
kernels = []
for f0 in f_notes:
    df_r, df_l = f0 * (2**(1/12) - 1), f0 * (1 - 2**(-1/12))
    kernels.append(h_kernel(t_k, f0, df_l, df_r))

n_fft_conv = 1
while n_fft_conv < n_sig + kernel_len - 1:
    n_fft_conv *= 2

x_padded = np.zeros(n_fft_conv)
x_padded[:n_sig] = x
X_fft = np.fft.fft(x_padded)

bands = []
for h in kernels:
    H_fft = np.fft.fft(h, n_fft_conv)
    y = np.fft.ifft(X_fft * H_fft) / fs_sig * 2.0
    bands.append(y.real[:n_sig])

x_hat_raw = sum(bands)
delay = kernel_len // 2

# CRITICAL FIX FOR OFFLINE: Shift the output back by the known group delay.
x_hat = np.roll(x_hat_raw, -delay)

margin = kernel_len
xx = x[margin : n_sig - margin]
yy = x_hat[margin : n_sig - margin]

rms_signal = np.sqrt(np.mean(xx**2))
rms_error = np.sqrt(np.mean((xx - yy)**2))
snr = 20 * np.log10(rms_signal / (rms_error + 1e-30))

print(f"  Kernel length: {kernel_len} (delay compensated via np.roll)")
print(f"  Reconstruction SNR: {snr:.2f} dB")
assert snr > 110, f"SNR too low: {snr:.2f} dB"
print("  [PASS] Hi-Res threshold (SNR > 110 dB)")

# ==============================================================================
# 5. TEST 8: Flux detection (CORRECTED: roll COMPLEX signal, THEN take abs)
# ==============================================================================
print("\n[Test 8] Flux detection (aligned to original time axis)")
bands_analytic = []
for h in kernels:
    H_fft = np.fft.fft(h, n_fft_conv)
    y = np.fft.ifft(X_fft * H_fft) / fs_sig
    
    # FIX: Roll the COMPLEX signal first, then we will take np.abs()
    y_aligned = np.roll(y, -delay)
    bands_analytic.append(y_aligned[:n_sig])

# Taking abs of COMPLEX signal gives the smooth envelope (no 880Hz ripple)
band_amps = [np.abs(b) for b in bands_analytic]
flux_A4 = np.gradient(band_amps[1], 1/fs_sig)

f_atk = np.max(np.abs(flux_A4[atk : atk + 1000]))
f_rel = np.max(np.abs(flux_A4[n_sig - rel - 1000 : n_sig]))
f_sus = np.max(np.abs(flux_A4[atk + 5000 : n_sig - rel - 5000]))

print(f"  Attack flux:  {f_atk:.4f}  ({f_atk/f_sus:.1f}x sustain)")
print(f"  Release flux: {f_rel:.4f}  ({f_rel/f_sus:.1f}x sustain)")
print(f"  Sustain flux: {f_sus:.4f}")
assert f_atk > f_sus * 5 and f_rel > f_sus * 5
print("  [PASS] Flux correctly detects attack/release")

print("\n" + "=" * 72)
print(f"ALL TESTS PASSED. SNR = {snr:.2f} dB")
print("=" * 72)

# ==============================================================================
# 6. VISUALIZATION BLOCK (PERFECTLY ALIGNED 0 to 3.0s)
# ==============================================================================
print("\nGenerating visualization plots...")

t_p1 = np.linspace(-0.06, 0.06, 5001)
fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax1.plot(t_p1*1000, np.real(A_envelope(t_p1, df_L_A4, df_R_A4)), 'b', lw=2, label='Envelope A(t)')
ax1.set_title('Time Domain: Envelope and Analytical Derivative')
ax1.grid(True, alpha=0.3); ax1.legend()
ax2.plot(t_p1*1000, np.real(dA_dt_analytical(t_p1, df_L_A4, df_R_A4)), 'r', lw=1.5, label='dA/dt')
ax2.axhline(0, color='k', lw=1, linestyle='--'); ax2.grid(True, alpha=0.3)
ax2.set_xlabel('Time (ms)'); ax2.legend()
plt.tight_layout(); plt.savefig('plot1_analytical_envelope_derivative.png', dpi=150, bbox_inches='tight'); plt.close(fig1)

n_fft2 = 65536
t_fft2 = (np.arange(n_fft2) - n_fft2 // 2) / fs
dA_fft2 = np.real(dA_dt_analytical(t_fft2, df_L_A4, df_R_A4))
spec_dA = np.abs(np.fft.fftshift(np.fft.fft(np.fft.ifftshift(dA_fft2)))) / n_fft2
freqs2 = np.fft.fftshift(np.fft.fftfreq(n_fft2, 1/fs))
fig2, ax = plt.subplots(figsize=(10, 5))
ax.plot(freqs2, spec_dA, 'r', lw=1.5, label='Derivative Spectrum (Flux)')
ax.axvline(0, color='k', linestyle=':'); ax.axvline(-df_avg, color='g', linestyle='--', alpha=0.7)
ax.axvline(df_avg, color='g', linestyle='--', alpha=0.7)
ax.set_xlim([-60, 60]); ax.grid(True, alpha=0.3); ax.legend()
plt.tight_layout(); plt.savefig('plot2_analytical_spectral_flux.png', dpi=150, bbox_inches='tight'); plt.close(fig2)

fig3, ax = plt.subplots(figsize=(10, 5))
ax.plot(t_int*1000, A_orig, 'b', lw=2, label='Original')
ax.plot(t_int*1000, A_rec, 'r.', markersize=1, label=f'Recovered (err={rec_err:.2e})')
ax.set_xlim([-50, 50]); ax.grid(True, alpha=0.3); ax.legend()
plt.tight_layout(); plt.savefig('plot3_analytical_integration_recovery.png', dpi=150, bbox_inches='tight'); plt.close(fig3)

fig4, ax = plt.subplots(figsize=(10, 5))
colors = ['#ff9999', '#99ff99', '#9999ff']
for idx, f0 in enumerate(f_notes):
    df_r, df_l = f0 * (2**(1/12) - 1), f0 * (1 - 2**(-1/12))
    H_n = np.zeros_like(freqs_fine)
    for i, f in enumerate(freqs_fine):
        if f0 - df_l <= f <= f0: H_n[i] = 0.5 * (1 + np.cos(np.pi * (f - f0) / df_l))
        elif f0 < f <= f0 + df_r: H_n[i] = 0.5 * (1 + np.cos(np.pi * (f - f0) / df_r))
    ax.fill_between(freqs_fine, 0, H_n, color=colors[idx], alpha=0.5, label=f'Note {idx+1}')
ax.plot(freqs_fine, H_sum, 'k-', lw=2.5, label='Sum (COLA)')
ax.axhline(1.0, color='k', linestyle='--', alpha=0.5)
ax.set_xlim([390, 490]); ax.set_ylim([0, 1.2]); ax.grid(True, alpha=0.3); ax.legend()
plt.tight_layout(); plt.savefig('plot4_analytical_3note_cola.png', dpi=150, bbox_inches='tight'); plt.close(fig4)

# Plot 5: PERFECTLY ALIGNED 0 to 3.0s
fig5, axes5 = plt.subplots(5, 1, figsize=(12, 10), sharex=True)

axes5[0].plot(t_sig * 1000, x, 'k', lw=1)
axes5[0].set_title('Original Signal: 440 Hz + vibrato (ends at 3.0s)')
axes5[0].grid(True, alpha=0.3)

for i, (b_amp, lbl) in enumerate(zip(band_amps, ['G#4', 'A4', 'A#4'])):
    axes5[1].plot(t_sig * 1000, b_amp, lw=1, label=lbl)
axes5[1].set_title('Filter Bank Output (Analytic Amplitude Envelopes)')
axes5[1].legend(); axes5[1].grid(True, alpha=0.3)

axes5[2].plot(t_sig * 1000, flux_A4, 'r', lw=1)
axes5[2].axhline(0, color='k', lw=0.5, linestyle='--')
axes5[2].set_title('Spectral Flux for A4 Band (Up = Attack ~50ms, Down = Release ~2950ms)')
axes5[2].grid(True, alpha=0.3)

axes5[3].plot(t_sig[margin:n_sig-margin] * 1000, xx, 'k', lw=1, label='Original')
axes5[3].plot(t_sig[margin:n_sig-margin] * 1000, yy, 'r--', lw=1, label='Reconstructed')
axes5[3].set_title(f'Reconstruction Alignment (SNR = {snr:.1f} dB)')
axes5[3].legend(); axes5[3].grid(True, alpha=0.3)

axes5[4].plot(t_sig[margin:n_sig-margin] * 1000, xx - yy, 'g', lw=1)
axes5[4].set_title(f'Reconstruction Error (RMS = {rms_error:.2e})')
axes5[4].set_xlabel('Time (ms)')
axes5[4].set_xlim([0, 3000])
axes5[4].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('plot5_signal_decomposition.png', dpi=150, bbox_inches='tight')
plt.close(fig5)

print("✓ Saved: plot1_analytical_envelope_derivative.png")
print("✓ Saved: plot2_analytical_spectral_flux.png")
print("✓ Saved: plot3_analytical_integration_recovery.png")
print("✓ Saved: plot4_analytical_3note_cola.png")
print("✓ Saved: plot5_signal_decomposition.png (NOW PERFECTLY ALIGNED 0-3.0s)")
print("\nDone! All tests passed and plots generated.")

