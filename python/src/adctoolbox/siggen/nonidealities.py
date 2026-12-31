"""
ADC Signal Generator with Applier Pattern for Non-Idealities

This module provides the ADC_Signal_Generator class, which implements the Applier Pattern
for applying various ADC non-idealities to a base sine wave signal.
"""

import numpy as np
from scipy import signal as scipy_signal

class ADC_Signal_Generator:
    """
    Generates ADC test signals with various non-idealities using the Applier Pattern.

    Each method accepts optional input_signal parameter. If None, uses clean base signal.
    Methods return signal with non-ideality applied. Supports chaining multiple effects.

    Parameters
    ----------
    N : int
        Number of samples
    Fs : float
        Sampling frequency (Hz)
    Fin : float
        Input signal frequency (Hz)
    A : float
        Input signal amplitude (e.g., 0.49)
    DC : float
        Input signal DC offset (e.g., 0.5)
    rng : np.random.Generator, optional
        Isolated random generator used by stochastic methods
        (``apply_thermal_noise``, ``apply_jitter``, ``apply_am_noise``,
        ``apply_drift``, ``apply_glitch``). Mutually exclusive with ``seed``.
    seed : int, optional
        Seed used to create an isolated ``np.random.Generator`` stored on
        ``self.rng``. When both ``rng`` and ``seed`` are omitted, ``self.rng``
        is ``None`` and stochastic methods fall back to legacy global
        ``np.random`` for backward compatibility.
    """

    @staticmethod
    def _contains_bool(value) -> bool:
        if isinstance(value, (bool, np.bool_)):
            return True
        if isinstance(value, np.ndarray):
            if value.dtype == np.bool_:
                return True
            if value.dtype == object:
                return any(ADC_Signal_Generator._contains_bool(v) for v in value.ravel())
            return False
        if isinstance(value, (tuple, list)):
            return any(ADC_Signal_Generator._contains_bool(v) for v in value)
        return False

    @staticmethod
    def _validate_rng_seed(rng, seed):
        if rng is not None and seed is not None:
            raise ValueError("Pass either `rng` or `seed`, not both")
        if rng is not None and not isinstance(rng, np.random.Generator):
            raise TypeError(
                f"rng must be a numpy.random.Generator, got {type(rng).__name__}"
            )
        if seed is not None and ADC_Signal_Generator._contains_bool(seed):
            raise TypeError("seed must not be a boolean")

    def __init__(self, N, Fs, Fin, A, DC, *, rng=None, seed=None):
        """Initialize ADC_Signal_Generator with signal parameters."""
        self._validate_rng_seed(rng, seed)
        self.N = N
        self.Fs = Fs
        self.Fin = Fin
        self.A = A
        self.DC = DC
        self.t = np.arange(N) / Fs
        if rng is not None:
            self.rng = rng
        elif seed is not None:
            self.rng = np.random.default_rng(seed)
        else:
            self.rng = None

    def _resolve_rng(self, rng=None, seed=None):
        self._validate_rng_seed(rng, seed)
        if rng is not None:
            return rng
        if seed is not None:
            return np.random.default_rng(seed)
        return self.rng

    def _draw_standard_normal(self, size: int, rng=None, seed=None) -> np.ndarray:
        gen = self._resolve_rng(rng=rng, seed=seed)
        if gen is not None:
            return gen.standard_normal(size)
        return np.random.randn(size)

    def _draw_uniform(self, size: int, rng=None, seed=None) -> np.ndarray:
        gen = self._resolve_rng(rng=rng, seed=seed)
        if gen is not None:
            return gen.random(size)
        return np.random.rand(size)

    def _get_base_signal(self):
        """Generate clean sine wave: A*sin(2π*Fin*t) + DC (no noise)."""
        return self.A * np.sin(2 * np.pi * self.Fin * self.t) + self.DC

    def _resolve_signal(self, input_signal):
        """Helper: return copy of input_signal, or generate base signal if None."""
        if input_signal is None:
            return self._get_base_signal()
        return input_signal.copy()

    def get_clean_signal(self):
        """Return clean sine wave: A*sin(2π*Fin*t) + DC (explicit public interface)."""
        return self.A * np.sin(2 * np.pi * self.Fin * self.t) + self.DC

    def apply_thermal_noise(self, input_signal=None, noise_rms=50e-6, *, rng=None, seed=None):
        """Apply white thermal noise. Params: input_signal (None->clean), noise_rms (default 50e-6), rng/seed."""
        signal = self._resolve_signal(input_signal)
        noise = self._draw_standard_normal(self.N, rng=rng, seed=seed) * noise_rms
        return signal + noise

    def apply_quantization_noise(self, input_signal=None, n_bits=10, quant_range=(0.0, 1.0)):
        """ Apply quantization noise. Params: quant_range: tuple (v_min, v_max), e.g., (0, 1) or (-0.5, 0.5)."""
        signal = self._resolve_signal(input_signal)
        v_min, v_max = quant_range        
        # 1. Calculate LSB size based on Full Scale Range
        lsb = (v_max - v_min) / (2 ** n_bits)

        # 2. Voltage to Code (floor operation)
        codes = np.floor((signal - v_min) / lsb)

        # 3. Simulate ADC Saturation (Clip to valid code range 0 ~ 2^N-1)
        max_code = (2 ** n_bits) - 1
        codes = np.clip(codes, 0, max_code)

        # 4. Code to Voltage (Reconstruction)
        return codes * lsb + v_min
    
    def apply_jitter(self, input_signal=None, jitter_rms=2e-12, *, rng=None, seed=None):
        """
        Apply sampling jitter.
        
        Logic:
        - Case 1 (Source Generation): If input_signal is None, regenerates from scratch (Perfect Precision).
        - Case 2 (Chain Processing): If input is provided, adds the error that the
          same jitter causes on the generator's own sine (Preserves previous errors).
        """
        # 1. Generate timing jitter
        t_jitter = self._draw_standard_normal(self.N, rng=rng, seed=seed) * jitter_rms

        total_phase = 2 * np.pi * self.Fin * (self.t + t_jitter)
        if input_signal is None:
            # Case 1: Perfect mathematical generation (No interpolation error)
            return self.A * np.sin(total_phase) + self.DC
        else:
            # Case 2: The input is only known at the sampling instants, so its
            # value at t + jitter cannot be interpolated from the samples: near
            # Nyquist a spline through them has the wrong slope, and above
            # Nyquist it follows the alias. The carrier is known exactly, so
            # add the sampling error of the carrier instead. Jitter acting on
            # the earlier, much smaller error terms is second order.
            nominal_phase = 2 * np.pi * self.Fin * self.t
            jitter_error = self.A * (np.sin(total_phase) - np.sin(nominal_phase))
            return input_signal + jitter_error

    def apply_static_nonlinearity(self, input_signal=None, k2=0, k3=0, k4=0, k5=0):
        """Applies static nonlinear distortion to the signal using direct polynomial coefficients (k2 to k5)."""
        signal = self._resolve_signal(input_signal)
        signal_ac = signal - self.DC
        
        # Polynomial calculation (Vectorized)
        # y = x + k2*x^2 + ...
        # Optimized to avoid creating too many temporary arrays if coeffs are 0
        distortion = np.zeros_like(signal_ac)
        
        if k2 != 0: distortion += k2 * (signal_ac ** 2)
        if k3 != 0: distortion += k3 * (signal_ac ** 3)
        if k4 != 0: distortion += k4 * (signal_ac ** 4)
        if k5 != 0: distortion += k5 * (signal_ac ** 5)
        
        # Add distortion to original AC signal
        signal_distorted = signal_ac + distortion
        
        return signal_distorted + self.DC

    def apply_static_nonlinearity_hd(self, input_signal=None, hd2_dB=None, hd3_dB=None, hd4_dB=None, hd5_dB=None):
        """
        Apply a static polynomial nonlinearity that produces the requested HD2-HD5 levels.

        The polynomial is designed in the Chebyshev basis of ``u = (x - DC) / A``.
        Because ``T_n(sin(wt)) = cos(n*wt - n*pi/2)`` is a single harmonic, each
        requested order adds only its own harmonic. For the generator's clean
        sine, the output fundamental keeps amplitude ``A`` and every requested
        ``HDn`` is exact relative to that output fundamental, at any level and in
        any combination. Harmonic phases match those of positive ``k2``-``k5``
        coefficients in ``apply_static_nonlinearity``.

        Parameters
        ----------
        input_signal : array_like, optional
            Input signal. If omitted, the generator's clean sine wave is used.
            A provided signal passes through the same static polynomial, so the
            requested levels are exact only for a sine of amplitude ``A``
            centered at ``DC``.
        hd2_dB, hd3_dB, hd4_dB, hd5_dB : float, optional
            Harmonic level in dBc relative to the output fundamental. ``None``
            omits that harmonic.

        Returns
        -------
        ndarray
            Distorted signal. The transfer curve maps an input of ``DC`` to an
            output of ``DC``, so even-order terms shift the output mean.

        Raises
        ------
        ValueError
            If a harmonic is requested while the generator amplitude ``A`` is zero.
        """
        cheb = np.zeros(6)
        cheb[1] = 1.0
        for order, level_db in ((2, hd2_dB), (3, hd3_dB), (4, hd4_dB), (5, hd5_dB)):
            if level_db is not None:
                cheb[order] = 10.0 ** (level_db / 20.0)

        k = np.zeros(6)
        k[1] = 1.0
        if cheb[2:].any():
            if self.A == 0:
                raise ValueError("apply_static_nonlinearity_hd requires a nonzero amplitude A.")
            # Power-series coefficients in u; drop the constant so that DC maps to DC.
            coeffs_u = np.zeros(6)
            converted = np.polynomial.chebyshev.cheb2poly(cheb)
            coeffs_u[:len(converted)] = converted
            coeffs_u[0] = 0.0
            # y_ac = A * sum(c_n * u^n) = sum(c_n * A^(1-n) * x^n)
            k = coeffs_u * float(self.A) ** (1 - np.arange(6))

        signal = self._resolve_signal(input_signal)
        signal_ac = signal - self.DC
        signal_distorted = k[1] * signal_ac
        for order in range(2, 6):
            if k[order] != 0:
                signal_distorted = signal_distorted + k[order] * signal_ac ** order

        return signal_distorted + self.DC
    
    def apply_memory_effect(
        self,
        input_signal=None,
        memory_strength: float = 0.009,
        initial_msb: float = 0.0,
    ):
        """Apply causal charge-injection memory from the previous 4-bit coarse MSB decision.

        Adds ``memory_strength * msb_prev`` directly to the input signal without
        quantizing the signal path itself, so ``memory_strength=0`` is an exact
        identity transform. The first sample uses ``initial_msb`` (default ``0.0``)
        rather than wrapping the last sample of the record.

        Parameters
        ----------
        input_signal : array_like, optional
            Input signal; defaults to the generator's clean sine wave.
        memory_strength : float, default=0.009
            Coupling gain from the previous sample's 4-bit coarse MSB level.
        initial_msb : float, default=0.0
            Previous coarse MSB state assumed before sample 0.
        """
        if input_signal is None:
            signal = np.asarray(self.get_clean_signal(), dtype=float)
        else:
            signal = np.asarray(input_signal, dtype=float)
        if signal.ndim != 1:
            raise ValueError(
                f"apply_memory_effect expects a 1-D input_signal, got shape {signal.shape}"
            )
        if memory_strength == 0:
            return signal.copy()

        # Extract 4-bit coarse MSB decision for charge-injection memory only;
        # leave the main signal path unquantized (quantization is modeled
        # separately via apply_quantization_noise).
        msb = np.floor(signal * 2**4) / 2**4
        msb_prev = np.empty_like(msb)
        if msb.size > 0:
            msb_prev[0] = float(initial_msb)
            msb_prev[1:] = msb[:-1]

        return signal + memory_strength * msb_prev

    def apply_incomplete_sampling(self, input_signal=None, T_track=None, tau_nom=40e-12, coeff_k=0.15):
        """Apply dynamic nonlinearity (tracking/settling). Models slew-rate and signal-dependent settling errors. 
        Params: input_signal, T_track, tau_nom (default 40ps), coeff_k (default 0.15)."""
        signal = self._resolve_signal(input_signal)
        if T_track is None:
            T_track = (1 / self.Fs) * 0.2

        signal_ac = signal - self.DC
        vout = np.zeros(self.N)
        v_prev = 0
        for n in range(self.N):
            v_target = signal_ac[n]
            # Dynamic time constant changes with voltage (creates HD3)
            tau_dynamic = tau_nom * (1 + coeff_k * v_target ** 2)
            # Incomplete settling: output depends on previous state
            vout[n] = v_target + (v_prev - v_target) * np.exp(-T_track / tau_dynamic)
            v_prev = vout[n]

        return vout + self.DC
    
    def apply_ra_gain_error(
        self,
        input_signal=None,
        relative_gain=0.99,
        msb_bits=4,
        lsb_bits=12,
        mode="coarse_path",
    ):
        """
        Apply a two-stage pipeline gain-mismatch model.

        ``mode='coarse_path'`` preserves the legacy behavior: ``relative_gain``
        scales the reconstructed coarse/MSB path before adding the LSB residue.
        Use ``mode='residue_path'`` when modeling a residue-amplifier gain error
        that scales the second-stage reconstructed residue contribution.
        """
        signal = self._resolve_signal(input_signal)
        signal_ac = signal - self.DC

        # Quantize into MSB (coarse) and LSB (fine) stages:
        # residue signal_ac - msb spans [0, 2^-msb_bits), so fine quantization
        # with lsb_bits uses step 2^-(msb_bits + lsb_bits).
        total_bits = msb_bits + lsb_bits
        msb = np.floor(signal_ac * 2**msb_bits) / 2**msb_bits
        lsb = np.floor((signal_ac - msb) * 2**total_bits) / 2**total_bits

        if mode == "coarse_path":
            return msb * relative_gain + lsb + self.DC
        if mode == "residue_path":
            return msb + lsb * relative_gain + self.DC
        raise ValueError("mode must be 'coarse_path' or 'residue_path'")
    
    def apply_ra_gain_error_dynamic(
        self,
        input_signal=None,
        relative_gain=1,
        coeff_3=0.15,
        msb_bits=4,
        lsb_bits=12,
        mode="coarse_path",
    ):
        """
        Apply dynamic two-stage pipeline gain mismatch.

        ``mode='coarse_path'`` preserves the legacy behavior and applies the
        dynamic gain to the coarse/MSB path. ``mode='residue_path'`` applies the
        dynamic gain to the reconstructed LSB/residue path, which better matches
        a residue-amplifier gain-error interpretation.
        """
        if mode not in {"coarse_path", "residue_path"}:
            raise ValueError("mode must be 'coarse_path' or 'residue_path'")

        signal = self._resolve_signal(input_signal)
        signal_ac = signal - self.DC

        v_output_ac = np.zeros(self.N)  
        # Preserve the legacy coarse-path state while using residue-path state
        # for the explicit residue-amplifier mode.
        v_dynamic_state_prev_ac = 0.0
        
        for n in range(self.N):
            v_in_ac = signal_ac[n]
            
            # Coarse Quantization (V_DAC) and fine LSB quantization
            total_bits = msb_bits + lsb_bits
            v_msb_code = np.floor(v_in_ac * 2**msb_bits) / 2**msb_bits            
            v_lsb_code = np.floor((v_in_ac - v_msb_code) * 2**total_bits) / 2**total_bits

            G_dynamic = relative_gain + coeff_3 * (v_dynamic_state_prev_ac ** 2)
            if mode == "coarse_path":
                gain_path = v_msb_code * G_dynamic
                v_output_ac[n] = gain_path + v_lsb_code
                v_dynamic_state_prev_ac = v_output_ac[n]
            else:
                gain_path = v_lsb_code * G_dynamic
                v_output_ac[n] = v_msb_code + gain_path
                v_dynamic_state_prev_ac = gain_path
            
        return v_output_ac + self.DC
    
    def apply_reference_error(self, input_signal=None, settling_tau=2.0, droop_strength=0.01):
        """
        Apply Reference Incomplete Settling error (Vref Memory Effect).

        This simulates the reference voltage dropping due to load current
        kick and failing to recover fully before the next sample.

        Params:
            input_signal: The input signal.
            settling_tau: Recovery time constant in units of samples.
            droop_strength: Vref drop proportional to signal amplitude.
        """
        signal = self._resolve_signal(input_signal)
        signal_ac = signal - self.DC

        # Calculate normalized Vref droop using unit-DC-gain IIR decay.
        # Since ADC output scales as Vin / Vref, a Vref drop of vref_droop
        # amplifies the measured signal by 1 / (1 - vref_droop).
        current_kick = droop_strength * np.abs(signal_ac)
        decay = np.exp(-1.0 / settling_tau)
        from scipy.signal import lfilter
        vref_droop = lfilter([1.0 - decay], [1.0, -decay], current_kick)
        vref_droop = np.clip(vref_droop, -0.5, 0.5)
        signal_settled = signal_ac / (1.0 - vref_droop)

        return signal_settled + self.DC

    def apply_am_noise(self, input_signal=None, strength=0.01, *, rng=None, seed=None):
        """
        Apply random AM noise (Multiplicative Thermal Noise).

        Params:
            input_signal: The signal to modulate.
            strength: RMS level of the noise relative to signal amplitude.
            rng / seed: Optional isolated RNG override.

        Note:
            There is no frequency parameter because white noise contains all frequencies.
        """
        signal = self._resolve_signal(input_signal)
        signal_ac = signal - self.DC
        am_envelope = 1 + strength * self._draw_standard_normal(len(self.t), rng=rng, seed=seed)

        signal_am = signal_ac * am_envelope
        return signal_am + self.DC
    
    def apply_am_tone(self, input_signal=None, am_tone_freq=500e3, am_tone_depth=0.05):
        """Apply AM tone (coherent modulation). Params: input_signal, am_tone_freq (default 500kHz), am_tone_depth (default 0.05)."""
        signal = self._resolve_signal(input_signal)
        signal_ac = signal - self.DC
        am_tone_env = 1 + am_tone_depth * np.sin(2 * np.pi * am_tone_freq * self.t)
        signal_am = signal_ac * am_tone_env
        return signal_am + self.DC

    def apply_clipping(self, input_signal=None, percentile_clip=1.0):
        """Apply hard clipping based on signal's percentile (e.g., 1.0 clips top/bottom 1%)."""
        
        signal = self._resolve_signal(input_signal) # Get base signal or input signal
        
        # 1. Determine the clipping thresholds dynamically using percentiles.
        lower_threshold = np.percentile(signal, percentile_clip)
        upper_threshold = np.percentile(signal, 100.0 - percentile_clip)
        
        # 2. Apply clipping: constrain signal values between the determined thresholds.
        signal_clipped = np.clip(signal, lower_threshold, upper_threshold)
        
        return signal_clipped

    def apply_drift(self, input_signal=None, drift_scale=5e-5, *, rng=None, seed=None):
        """Apply drift (low-frequency random walk). Params: input_signal, drift_scale (default 5e-5), rng/seed."""
        signal = self._resolve_signal(input_signal)
        drift_steps = self._draw_standard_normal(self.N, rng=rng, seed=seed) * drift_scale
        drift_walk = np.cumsum(drift_steps)
        b, a = scipy_signal.butter(2, 0.001)
        drift = scipy_signal.filtfilt(b, a, drift_walk)
        return signal + drift

    def apply_glitch(self, input_signal=None, glitch_prob=0.00015, glitch_amplitude=0.1, *, rng=None, seed=None):
        """Apply random glitches. Params: input_signal, glitch_prob (default 0.00015 = 0.015%), glitch_amplitude (default 0.1), rng/seed."""
        signal = self._resolve_signal(input_signal)
        glitch_mask = self._draw_uniform(self.N, rng=rng, seed=seed) < glitch_prob
        glitch = glitch_mask * glitch_amplitude
        return signal + glitch

    def apply_noise_shaping(self, input_signal=None, n_bits=10, quant_range=(0.0, 1.0), order=1, ntf=None):
        """
        Apply noise-shaped quantization.

        Default Noise Transfer Function: NTF(z) = (1 - z^-1)^order

        Order characteristics:
        - 1st order: 20 dB/decade roll-off (common in basic delta-sigma)
        - 2nd order: 40 dB/decade roll-off (most common for oversampling ADCs)
        - 3rd order: 60 dB/decade roll-off (aggressive shaping)
        - 4th order: 80 dB/decade roll-off (maximum practical, stability concerns)
        - 5th order: 100 dB/decade roll-off (rarely used, high stability risk)

        This method applies actual quantization (using apply_quantization_noise),
        then shapes the quantization error spectrum using the NTF filter.
        Pushes quantization noise to higher frequencies, improving in-band SNR.

        Parameters
        ----------
        input_signal : array_like, optional
            Input signal. If omitted, the generator's clean sine wave is used.
        n_bits : int, default=10
            Quantizer resolution.
        quant_range : tuple[float, float], default=(0.0, 1.0)
            Quantization range ``(v_min, v_max)``.
        order : int, default=1
            Noise-shaping order for the default NTF. Must be 1 through 5.
        ntf : array_like or tuple[array_like, array_like], optional
            Custom NTF coefficients. Use a numerator sequence for FIR shaping
            or a ``(num, den)`` tuple for IIR shaping. When provided, ``order``
            is ignored.

        Returns
        -------
        ndarray
            Signal with noise-shaped quantization noise added.

        Raises
        ------
        ValueError
            If ``order`` is not in ``[1, 2, 3, 4, 5]``.
        """
        if ntf is None and order not in [1, 2, 3, 4, 5]:
            raise ValueError(f"Noise shaping order must be 1, 2, 3, 4, or 5. Got: {order}")

        signal = self._resolve_signal(input_signal)

        # Generate actual quantization error (not Gaussian approximation)
        signal_quantized = self.apply_quantization_noise(signal, n_bits=n_bits, quant_range=quant_range)
        quant_error_white = signal_quantized - signal

        if ntf is None:
            # Binomial coefficients for (1 - z^-1)^order using Pascal's triangle
            coeffs = {
                1: [1, -1],
                2: [1, -2, 1],
                3: [1, -3, 3, -1],
                4: [1, -4, 6, -4, 1],
                5: [1, -5, 10, -10, 5, -1]
            }
            num = coeffs[order]
            den = [1]
        elif isinstance(ntf, tuple):
            num, den = ntf
        else:
            num = ntf
            den = [1]

        # Zero initial conditions match MATLAB filter(num, den, x) and the
        # previous FIR implementation.
        quant_error_shaped = scipy_signal.lfilter(num, den, quant_error_white)

        return signal + quant_error_shaped
