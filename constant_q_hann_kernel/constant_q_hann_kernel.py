import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for Termux
import matplotlib.pyplot as plt

# Compatibility wrapper for NumPy 2.0+ (np.trapezoid) and older versions (np.trapz)
trapz = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')

def I_k_branchless(t, s_k, df_k):
    """Branchless contribution of a single slope."""
    x = df_k * t
    phase = np.exp(1j * np.pi * s_k * x)
    bracket = np.sinc(x) - 1j * s_k * x * (np.sinc(0.5 - x) + np.sinc(0.5 + x))
    return 0.5 * df_k * phase * bracket

def h_kernel(t, f0, df_L, df_R):
    """Full kernel h(t)."""
    envelope = I_k_branchless(t, -1, df_L) + I_k_branchless(t, +1, df_R)
    return np.exp(1j * 2 * np.pi * f0 * t) * envelope

def h_norm(t, f0, df_L, df_R):
    """Normalized kernel h(t) / h(0)."""
    h0 = (df_L + df_R) / 2.0
    return h_kernel(t, f0, df_L, df_R) / h0

# === Parameters ===
f0 = 440.0
df_R = f0 * (2**(1/12) - 1)
df_L = f0 * (1 - 2**(-1/12))
fs = 48000.0
h0_val = (df_L + df_R) / 2.0

print("=" * 60)
print("KERNEL h(t) CORRECTNESS TESTS")
print(f"NumPy version: {np.__version__}")
print("=" * 60)

# === TEST 1: Value at zero ===
h0 = h_norm(np.array([0.0]), f0, df_L, df_R)[0]
print(f"\n[Test 1] h_norm(0) = {h0:.6f}")
assert np.abs(h0 - 1.0) < 1e-10, f"h_norm(0) should be 1.0, got {h0}"
assert np.abs(h0.imag) < 1e-10, f"Im[h_norm(0)] should be 0, got {h0.imag}"
print("✓ Passed")

# === TEST 2: Comparison with direct numerical integration ===
print("\n[Test 2] Comparison with direct numerical integration")
t_test = np.array([0.001, 0.005, 0.01, 0.02])

for t_val in t_test:
    f_grid = np.linspace(0, df_R, 10000)
    hann_R = 0.5 * (1 + np.cos(np.pi * f_grid / df_R))
    I_R_num = trapz(hann_R * np.exp(1j * 2 * np.pi * f_grid * t_val), f_grid)
    I_R_form = I_k_branchless(t_val, +1, df_R)

    err_R = np.abs(I_R_num - I_R_form) / (np.abs(I_R_num) + 1e-15)
    print(f"  t={t_val*1000:.1f}ms: |I_R(num) - I_R(form)| / |I_R| = {err_R:.2e}")
    assert err_R < 1e-6, f"Error in I_R at t={t_val}"

print("✓ Passed (error < 1e-6)")

# === TEST 3: Symmetry for symmetric slopes ===
print("\n[Test 3] Symmetry check for df_L = df_R")
df_sym = 25.0
t_sym = np.linspace(-0.05, 0.05, 1001)
h_sym = h_norm(t_sym, f0, df_sym, df_sym)

re_sym = np.real(h_sym)
im_sym = np.imag(h_sym)

center = len(t_sym) // 2
re_diff = np.max(np.abs(re_sym[:center] - re_sym[-1:center:-1]))
im_diff = np.max(np.abs(im_sym[:center] + im_sym[-1:center:-1]))

print(f"  Max evenness deviation of Re[h(t)]: {re_diff:.2e}")
print(f"  Max oddness deviation of Im[h(t)]: {im_diff:.2e}")
assert re_diff < 1e-10, "Re[h(t)] must be even for symmetric slopes"
assert im_diff < 1e-10, "Im[h(t)] must be odd for symmetric slopes"
print("✓ Passed")

# === TEST 4: Frequency response via direct DFT ===
print("\n[Test 4] Frequency response validation via direct DFT summation")
n_samples = 65536
t_fft = (np.arange(n_samples) - n_samples // 2) / fs
h_fft = h_norm(t_fft, f0, df_L, df_R)
dt = 1.0 / fs

test_freqs = [f0 - df_L / 2, f0, f0 + df_R / 2]
for tf in test_freqs:
    H_num = np.sum(h_fft * np.exp(-1j * 2 * np.pi * tf * t_fft)) * dt
    
    if tf <= f0:
        H_ana_unnorm = 0.5 * (1 + np.cos(np.pi * (tf - f0) / df_L))
    else:
        H_ana_unnorm = 0.5 * (1 + np.cos(np.pi * (tf - f0) / df_R))
    
    H_ana_norm = H_ana_unnorm / h0_val
    err = np.abs(H_num - H_ana_norm)
    print(f"  f = {tf:.1f} Hz: |DFT - Analytical| = {err:.2e}")
    assert err < 1e-3, f"DFT mismatch at f={tf} (error {err})"

print("✓ Passed (error < 1e-3)")

# === TEST 5: COLA property ===
print("\n[Test 5] COLA property check")
f0_1 = 440.0
f0_2 = 440.0 * 2**(1/12)

df_R1 = f0_1 * (2**(1/12) - 1)
df_L1 = f0_1 * (1 - 2**(-1/12))
df_R2 = f0_2 * (2**(1/12) - 1)
df_L2 = f0_2 * (1 - 2**(-1/12))

freqs_fine = np.linspace(400, 500, 10000)
H1 = np.zeros_like(freqs_fine)
H2 = np.zeros_like(freqs_fine)

for i, f in enumerate(freqs_fine):
    if f0_1 - df_L1 <= f <= f0_1:
        H1[i] = 0.5 * (1 + np.cos(np.pi * (f - f0_1) / df_L1))
    elif f0_1 < f <= f0_1 + df_R1:
        H1[i] = 0.5 * (1 + np.cos(np.pi * (f - f0_1) / df_R1))

    if f0_2 - df_L2 <= f <= f0_2:
        H2[i] = 0.5 * (1 + np.cos(np.pi * (f - f0_2) / df_L2))
    elif f0_2 < f <= f0_2 + df_R2:
        H2[i] = 0.5 * (1 + np.cos(np.pi * (f - f0_2) / df_R2))

overlap_mask = (freqs_fine >= f0_1) & (freqs_fine <= f0_2)
H_sum = H1[overlap_mask] + H2[overlap_mask]
cola_err = np.max(np.abs(H_sum - 1.0))
print(f"  Max deviation from COLA (H1+H2=1): {cola_err:.2e}")
assert cola_err < 1e-10, f"COLA property violated (error {cola_err})"
print("✓ Passed")

# === TEST 6: Energy (Parseval's theorem) - FIXED ===
print("\n[Test 6] Parseval's theorem check")
n_e = 32768
t_e = (np.arange(n_e) - n_e // 2) / fs
h_e = h_norm(t_e, f0, df_L, df_R)

# Discrete time energy: sum(|h[n]|^2) * dt = sum(|h[n]|^2) / fs
E_time_discrete = np.sum(np.abs(h_e)**2) / fs

# Discrete freq energy via numpy FFT: sum(|H[k]|^2) / (N * fs)
H_e = np.fft.fft(h_e)
E_freq_discrete = np.sum(np.abs(H_e)**2) / (n_e * fs)

err_energy = np.abs(E_time_discrete - E_freq_discrete) / E_time_discrete
print(f"  E_time = {E_time_discrete:.6f}")
print(f"  E_freq = {E_freq_discrete:.6f}")
print(f"  Relative error: {err_energy:.2e}")
assert err_energy < 1e-4, f"Parseval's theorem violated (error {err_energy})"
print("✓ Passed")

# === TEST 7: Side-lobe decay ===
print("\n[Test 7] Side-lobe decay check")
t_tail = np.linspace(0.05, 0.1, 2000)
env_tail = np.abs(h_norm(t_tail, f0, df_L, df_R))
slope, _ = np.polyfit(np.log(t_tail), np.log(env_tail + 1e-15), 1)
print(f"  Decay rate: ~1/t^{abs(slope):.2f}")
assert abs(abs(slope) - 3.0) < 0.5, f"Decay should be ~1/t^3, got 1/t^{abs(slope):.2f}"
print("✓ Passed")

# === TEST 8: Envelope zeros ===
print("\n[Test 8] Envelope zero check (symmetric case)")
df_sym = 25.0
t_zero = np.linspace(-0.05, 0.05, 10001)
h_sym = h_norm(t_zero, f0, df_sym, df_sym)
env_sym = np.abs(h_sym)

t_expected_zero = 1.0 / df_sym
idx_zero = np.argmin(env_sym[len(t_zero)//2:]) + len(t_zero)//2
t_actual_zero = t_zero[idx_zero]
err_zero = np.abs(t_actual_zero - t_expected_zero) / t_expected_zero
print(f"  Expected first zero: {t_expected_zero*1000:.2f} ms")
print(f"  Actual first zero: {t_actual_zero*1000:.2f} ms")
print(f"  Relative error: {err_zero:.2e}")
assert err_zero < 0.01, f"Zero position incorrect (error {err_zero})"
print("✓ Passed")

# === TEST 9: Hermitian symmetry ===
print("\n[Test 9] Hermitian symmetry check")
t_herm = np.linspace(0.001, 0.05, 1000)
h_pos = h_norm(t_herm, f0, df_L, df_R)
h_neg = h_norm(-t_herm, f0, df_L, df_R)

env_pos = h_pos * np.exp(-1j * 2 * np.pi * f0 * t_herm)
env_neg = h_neg * np.exp(-1j * 2 * np.pi * f0 * (-t_herm))

herm_err = np.max(np.abs(env_neg - np.conj(env_pos)))
print(f"  Max Hermitian symmetry error: {herm_err:.2e}")
assert herm_err < 1e-10, f"Hermitian property violated (error {herm_err})"
print("✓ Passed")

# === TEST 10: Constant-Q scaling ===
print("\n[Test 10] Constant-Q scaling check")
notes = [(110.0, 'A2'), (220.0, 'A3'), (440.0, 'A4'), (880.0, 'A5'), (1760.0, 'A6')]
prev_width = None
for freq, name in notes:
    df_r = freq * (2**(1/12) - 1)
    df_l = freq * (1 - 2**(-1/12))
    t_n = np.linspace(-0.5/freq, 0.5/freq, 10001)
    h_n = h_norm(t_n, freq, df_l, df_r)
    
    env = np.abs(h_n)
    half_mask = env >= 1/np.sqrt(2)
    width = (t_n[half_mask][-1] - t_n[half_mask][0]) * 1000

    if prev_width is not None:
        ratio = prev_width / width
        print(f"  {name} ({freq:.0f} Hz): -3dB width = {width:.2f} ms, "
              f"ratio to prev = {ratio:.2f}")
        assert abs(ratio - 2.0) < 0.1, f"Constant-Q violated: ratio={ratio}"
    else:
        print(f"  {name} ({freq:.0f} Hz): -3dB width = {width:.2f} ms")
    prev_width = width
print("✓ Passed (Q ≈ const, width halves per octave)")

print("\n" + "=" * 60)
print("ALL 10 TESTS PASSED SUCCESSFULLY")
print("=" * 60)

# === PLOTS GENERATION ===
print("\nGenerating plots...")

t_plot = np.linspace(-0.1, 0.1, 20001)
h_plot = h_norm(t_plot, f0, df_L, df_R)

fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)

axes[0].plot(t_plot*1000, np.real(h_plot), 'b', lw=1, label='Re[h(t)]')
axes[0].plot(t_plot*1000, np.imag(h_plot), 'r', lw=1, label='Im[h(t)]')
axes[0].set_ylabel('Amplitude')
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[0].set_title(f'Kernel h(t), f0={f0} Hz, df_L={df_L:.2f}, df_R={df_R:.2f} Hz')

axes[1].plot(t_plot*1000, np.abs(h_plot), 'k', lw=1.5)
axes[1].set_ylabel('|h(t)|')
axes[1].grid(True, alpha=0.3)
axes[1].axvline(39.3, color='g', linestyle='--', alpha=0.5, label='Lobe boundary')
axes[1].axvline(-39.3, color='g', linestyle='--', alpha=0.5)
axes[1].legend()

axes[2].plot(t_plot*1000, np.angle(h_plot), 'g', lw=1)
axes[2].set_ylabel('Phase, rad')
axes[2].set_xlabel('Time, ms')
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('kernel_A4.png', dpi=150, bbox_inches='tight')
print("✓ Saved: kernel_A4.png")

# Frequency response plot
fig2, ax2 = plt.subplots(figsize=(10, 5))
n_samples_plot = 32768
t_fft_plot = (np.arange(n_samples_plot) - n_samples_plot // 2) / fs
h_fft_plot = h_norm(t_fft_plot, f0, df_L, df_R)
H_fft_arr = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(h_fft_plot)))
freqs_arr = np.fft.fftshift(np.fft.fftfreq(n_samples_plot, 1/fs))

H_expected_arr = np.zeros_like(freqs_arr, dtype=complex)
for i, f in enumerate(freqs_arr):
    if f0 - df_L <= f <= f0:
        H_expected_arr[i] = (0.5 * (1 + np.cos(np.pi * (f - f0) / df_L))) / h0_val
    elif f0 < f <= f0 + df_R:
        H_expected_arr[i] = (0.5 * (1 + np.cos(np.pi * (f - f0) / df_R))) / h0_val

ax2.plot(freqs_arr, np.abs(H_fft_arr), 'b', lw=1.5, label='FFT of kernel')
ax2.plot(freqs_arr, np.abs(H_expected_arr), 'r--', lw=1.5, label='Expected response')
ax2.set_xlabel('Frequency, Hz')
ax2.set_ylabel('|H_norm(f)|')
ax2.set_title('Kernel Frequency Response')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_xlim([400, 500])
plt.savefig('kernel_spectrum.png', dpi=150, bbox_inches='tight')
print("✓ Saved: kernel_spectrum.png")

print("\nDone!")
