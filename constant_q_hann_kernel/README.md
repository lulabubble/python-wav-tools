# Constant-Q Hann Convolution Kernel

Exact, branchless implementation of a convolution kernel for musical filter-banks based on Hann windows with Constant-Q properties.

## Overview

This kernel is designed for audio signal processing applications where you need:
- Perfect frequency-domain tiling (COLA property)
- Constant-Q scaling across musical notes
- Smooth transitions between adjacent filters
- Branchless computation for real-time performance

## Mathematical Background

The kernel $h(t)$ is constructed as a complex modulated envelope:

$$h(t) = e^{j2\pi f_0 t} \cdot \big(I_L(t) + I_R(t)\big)$$

where each slope contribution $I_k(t)$ (for $k \in \{L, R\}$) is the inverse Fourier transform of a half-Hann window:

$$I_k(t) = \frac{\Delta f_k}{2} \, e^{j\pi s_k \Delta f_k t} \left[ \text{sinc}(x) - j s_k x \big(\text{sinc}(\tfrac{1}{2}-x) + \text{sinc}(\tfrac{1}{2}+x)\big) \right]$$

with $x = \Delta f_k \, t$ and $s_k = \pm 1$ for left/right slopes.

### Key Parameters
- $f_0$: center frequency of the target note
- $\Delta f_L = f_0(1 - 2^{-1/12})$: left slope width (to previous note)
- $\Delta f_R = f_0(2^{1/12} - 1)$: right slope width (to next note)

## Properties

### 1. COLA (Constant OverLap-Add)
Adjacent filters sum to unity in the overlap region:
$$H_n(f) + H_{n+1}(f) = 1 \quad \text{for } f \in [f_n, f_{n+1}]$$

This guarantees perfect signal reconstruction with overlap-add methods.

### 2. Constant-Q Scaling
The kernel width scales inversely with frequency:
$$Q = \frac{f_0}{\Delta f_{\text{avg}}} \approx 17.3 = \text{const}$$

| Note | Frequency | Kernel Width (-3dB) |
|------|-----------|---------------------|
| A2   | 110 Hz    | 9.09 ms             |
| A3   | 220 Hz    | 4.55 ms             |
| A4   | 440 Hz    | 2.27 ms             |
| A5   | 880 Hz    | 1.14 ms             |
| A6   | 1760 Hz   | 0.57 ms             |

Width halves exactly per octave, providing optimal time-frequency resolution trade-off.

### 3. Branchless Implementation
The formula uses `sinc` identities to eliminate all conditional branches and singularities at $t=0$ and $t = \pm\frac{1}{2\Delta f_k}$.

### 4. Side-Lobe Decay
Envelope decays as $1/t^3$ due to mutual cancellation of $1/t$ terms from $I_L$ and $I_R$.

### 5. Asymmetric Slopes
The right slope (higher frequencies) is wider in frequency domain but narrower in time domain, creating a subtle phase twist that ensures smooth spectral tiling.

## Usage

### Python
```python
import numpy as np
from constant_q_hann_kernel import h_norm

# Generate kernel for A4 (440 Hz)
f0 = 440.0
df_R = f0 * (2**(1/12) - 1)
df_L = f0 * (1 - 2**(-1/12))

t = np.linspace(-0.1, 0.1, 10000)
kernel = h_norm(t, f0, df_L, df_R)
```

## Visualization

### Time Domain (A4 = 440 Hz)

![Kernel time domain](kernel_A4.png)

The plot shows:
- **Top**: Real (blue) and imaginary (red) parts of the complex kernel
- **Middle**: Envelope magnitude $|h(t)|$ with main lobe boundaries marked
- **Bottom**: Phase evolution showing the asymmetric phase twist

### Frequency Domain

![Kernel spectrum](kernel_spectrum.png)

The FFT of the kernel matches the expected Hann window shape with:
- Peak at $f_0 = 440$ Hz
- Smooth roll-off to zero at $f_0 \pm \Delta f$
- Constant-Q bandwidth

## Testing

The implementation includes a comprehensive test suite with 10 validation tests:

1. **Value at zero**: $h(0) = 1.0 + 0j$
2. **Numerical integration**: Matches direct integration with error $< 10^{-6}$
3. **Symmetry**: Re is even, Im is odd for symmetric slopes
4. **Frequency response**: DFT matches analytical formula
5. **COLA property**: $H_1 + H_2 = 1$ with error $< 10^{-15}$
6. **Parseval's theorem**: Energy conservation verified
7. **Side-lobe decay**: Confirms $1/t^3$ asymptotic behavior
8. **Envelope zeros**: First zero at $t = 1/\Delta f$
9. **Hermitian symmetry**: $h(-t) = h^*(t)$ after carrier removal
10. **Constant-Q scaling**: Width ratio = 2.00 per octave

Run tests:
```bash
python constant_q_hann_kernel.py
```

All tests pass with the following output:
```
============================================================
KERNEL h(t) CORRECTNESS TESTS
NumPy version: 2.4.4
============================================================

[Test 1] h_norm(0) = 1.000000+0.000000j
✓ Passed

[Test 2] Comparison with direct numerical integration
  t=1.0ms: |I_R(num) - I_R(form)| / |I_R| = 2.74e-10
  t=5.0ms: |I_R(num) - I_R(form)| / |I_R| = 1.39e-09
  t=10.0ms: |I_R(num) - I_R(form)| / |I_R| = 2.90e-09
  t=20.0ms: |I_R(num) - I_R(form)| / |I_R| = 6.91e-09
✓ Passed (error < 1e-6)

[Test 3] Symmetry check for df_L = df_R
  Max evenness deviation of Re[h(t)]: 1.98e-14
  Max oddness deviation of Im[h(t)]: 1.90e-14
✓ Passed

[Test 4] Frequency response validation via direct DFT summation
  f = 427.7 Hz: |DFT - Analytical| = 8.80e-08
  f = 440.0 Hz: |DFT - Analytical| = 5.88e-08
  f = 453.1 Hz: |DFT - Analytical| = 9.41e-08
✓ Passed (error < 1e-3)

[Test 5] COLA property check
  Max deviation from COLA (H1+H2=1): 8.88e-16
✓ Passed

[Test 6] Parseval's theorem check
  E_time = 0.029493
  E_freq = 0.029493
  Relative error: 3.53e-16
✓ Passed

[Test 7] Side-lobe decay check
  Decay rate: ~1/t^3.50
✓ Passed

[Test 8] Envelope zero check (symmetric case)
  Expected first zero: 40.00 ms
  Actual first zero: 40.00 ms
  Relative error: 1.73e-16
✓ Passed

[Test 9] Hermitian symmetry check
  Max Hermitian symmetry error: 0.00e+00
✓ Passed

[Test 10] Constant-Q scaling check
  A2 (110 Hz): -3dB width = 9.09 ms
  A3 (220 Hz): -3dB width = 4.55 ms, ratio to prev = 2.00
  A4 (440 Hz): -3dB width = 2.27 ms, ratio to prev = 2.00
  A5 (880 Hz): -3dB width = 1.14 ms, ratio to prev = 2.00
  A6 (1760 Hz): -3dB width = 0.57 ms, ratio to prev = 2.00
✓ Passed (Q ≈ const, width halves per octave)

============================================================
ALL 10 TESTS PASSED SUCCESSFULLY
============================================================

Generating plots...
✓ Saved: kernel_A4.png
✓ Saved: kernel_spectrum.png

Done!
```
