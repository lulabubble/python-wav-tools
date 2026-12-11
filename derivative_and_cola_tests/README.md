## Derivative and Spectral Flux Analysis

The derivative of the envelope $A'(t)$ acts as a precise onset/offset detector. 
In the time domain, it exhibits perfect antisymmetry (positive spike for onset, negative for offset). 
In the frequency domain (baseband), its spectrum forms a characteristic "two-hump" shape with a strict null at DC (0 Hz), maximizing sensitivity to spectral flux at the filter boundaries.

### Visualizations

**1. Time Domain: Envelope and Derivative**  
![Envelope and Derivative](plot1_envelope_derivative.png)  
*The derivative clearly marks the onset (positive flux) and offset (negative flux) of the note.*

**2. Frequency Domain: Spectral Flux "Two Humps"**  
![Spectral Flux](plot2_spectral_flux.png)  
*The derivative spectrum (red) suppresses the center frequency and boosts the edges ($\pm \Delta f_{avg}$), acting as an ideal boundary detector.*

**3. Integration Verification**  
![Integration Recovery](plot3_integration_recovery.png)  
*Numerical integration of the derivative perfectly recovers the original envelope.*

**4. 3-Note COLA Property**  
![3-Note COLA](plot4_3note_cola.png)  
*The sum of three adjacent filters (G#4, A4, A#4) equals exactly 1.0 in the overlap region, ensuring perfect reconstruction.*

```
======================================================================
DERIVATIVE, SPECTRAL FLUX, AND COLA TESTS
NumPy version: 2.4.4
======================================================================

[Test 1] Antisymmetry of derivative (symmetric envelope)
  Max antisymmetry error |dA(t) + dA(-t)|: 8.15e-10
✓ Passed

[Test 2] Envelope recovery via numerical integration
  Initial envelope value at t_start: 1.3670e-02
  Max recovery error in main lobe: 2.13e-06
✓ Passed

[Test 3] Spectral Flux validation (Two humps at +/- df_avg)
  Spectrum magnitude at 0 Hz (should be ~0): 3.1076e-07
  Spectrum magnitude at -25.4 Hz (left hump): 0.0611
  Spectrum magnitude at +25.4 Hz (right hump): 0.0611
✓ Passed

[Test 4] 3-Note COLA property (Perfect reconstruction)
  Max COLA deviation (H1+H2+H3 = 1): 8.88e-16
✓ Passed

======================================================================
ALL 4 TESTS PASSED SUCCESSFULLY
======================================================================

Generating visualization plots...
✓ Saved: plot1_envelope_derivative.png
✓ Saved: plot2_spectral_flux.png
✓ Saved: plot3_integration_recovery.png
✓ Saved: plot4_3note_cola.png

Done! All tests passed and plots generated.
```
