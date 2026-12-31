%% Regression checks for sinfit even-N Nyquist bin and degenerate edges (Issue #151)

fprintf('[%s] sinfit Nyquist bin and degenerate-basis checks\n', mfilename);

rngState = rng;
cleanupRng = onCleanup(@() rng(rngState));

%% 1. Auto-frequency and explicit f0=0.5 on noiseless even-N Nyquist signal
N = 8;
n = (0:(N - 1))';
sig_pos = 0.25 + cos(pi * n);

[fitout, freq, mag, dc, phi] = sinfit(sig_pos);
assert(abs(freq - 0.5) < 1e-12, 'Auto sinfit failed to find Nyquist freq=0.5: got %.6g', freq);
assert(abs(mag - 1.0) < 1e-12);
assert(abs(dc - 0.25) < 1e-12);
assert(abs(phi - 0.0) < 1e-12);
assert(max(abs(fitout - sig_pos)) < 1e-12);

% Explicit f0 = 0.5 with negative alternating sign
sig_neg = -0.35 - 1.5 * cos(pi * n);
[fitout_n, freq_n, mag_n, dc_n, phi_n] = sinfit(sig_neg, 0.5);
assert(abs(freq_n - 0.5) < 1e-12);
assert(abs(mag_n - 1.5) < 1e-12);
assert(abs(dc_n - (-0.35)) < 1e-12);
assert(abs(phi_n - pi) < 1e-12);
assert(max(abs(fitout_n - sig_neg)) < 1e-12);

%% 2. Multi-seed noisy Nyquist signal with large DC offset must stay accurate
N2 = 64;
n2 = (0:(N2 - 1))';
for seed = 1:20
    rng(seed);
    sig_noisy = 2.5 + 0.8 * cos(pi * n2) + 1e-3 * randn(N2, 1);
    [fitout_nyq, freq_nyq, mag_nyq, dc_nyq] = sinfit(sig_noisy);
    assert(abs(freq_nyq - 0.5) < 2e-3, 'Seed %d noisy Nyquist freq drifted to %.6g', seed, freq_nyq);
    assert(abs(mag_nyq - 0.8) < 1e-2, 'Seed %d noisy Nyquist mag error: %.6g', seed, mag_nyq);
    assert(abs(dc_nyq - 2.5) < 1e-2);
    assert(sqrt(mean((fitout_nyq - sig_noisy).^2)) < 2e-3);
end

%% 3. Pure DC constant input (dyadic & non-dyadic, auto & explicit f0) without NaN
for N_dc = [16, 17, 100]
    for dc_val = [1.25, 0.1]
        sig_dc = dc_val * ones(N_dc, 1);
        [fitout_dc, freq_dc, mag_dc, dc_dc, phi_dc] = sinfit(sig_dc);
        assert(freq_dc == 0 && mag_dc == 0 && abs(dc_dc - dc_val) < 1e-12 && isfinite(phi_dc));
        assert(max(abs(fitout_dc - sig_dc)) < 1e-12);
    end
end
% Non-dyadic constant with explicit f0 > 0 and fsearch = 1 must skip Gauss-Newton cleanly
sig_const_nd = 0.1 * ones(100, 1);
[fitout_nd, freq_nd, mag_nd, dc_nd, phi_nd] = sinfit(sig_const_nd, 0.25, 1e-12, 0.5, 1);
assert(abs(freq_nd - 0.25) < 1e-12 && mag_nd == 0 && abs(dc_nd - 0.1) < 1e-12 && isfinite(phi_nd));
assert(max(abs(fitout_nd - sig_const_nd)) < 1e-12);

%% 4. Near-Nyquist non-coherent tone (including huge DC offset) must converge accurately
N3 = 1024;
n3 = (0:(N3 - 1))';
f_near = 511.6 / N3;
sig_near = 0.1 + 0.6 * cos(2 * pi * f_near * n3 - 0.3);
[fitout_nr, freq_nr, mag_nr, dc_nr] = sinfit(sig_near);
assert(abs(freq_nr - f_near) < 1e-9, 'Near-Nyquist tone failed to converge: %.12g vs %.12g', freq_nr, f_near);
assert(abs(mag_nr - 0.6) < 1e-9);
assert(abs(dc_nr - 0.1) < 1e-9);
assert(max(abs(fitout_nr - sig_near)) < 1e-9);

% Huge DC offset (1e7) + tiny AC (1e-3) near Nyquist must NOT skip refinement
sig_bigdc = 1e7 + 1e-3 * cos(2 * pi * f_near * n3 - 0.3);
[fitout_bd, freq_bd, mag_bd, dc_bd] = sinfit(sig_bigdc, 0.5, 1e-12, 0.5, 1);
assert(abs(freq_bd - f_near) < 1e-7, 'Huge-DC near-Nyquist tone failed: %.12g vs %.12g', freq_bd, f_near);
assert(abs(mag_bd - 1e-3) < 1e-8);
assert(abs(dc_bd - 1e7) < 1e-5);
assert(max(abs(fitout_bd - sig_bigdc)) < 1e-7);

clear cleanupRng;
