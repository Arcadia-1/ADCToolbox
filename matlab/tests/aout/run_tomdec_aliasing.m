%% Regression checks for tomdec harmonic aliasing and rank deficiency (Issue #144)

fprintf('[%s] tomdec harmonic aliasing and full-rank checks\n', mfilename);

warnState = warning('off', 'tomdec:aliasedHarmonics');
cleanupWarn = onCleanup(@() warning(warnState));

N = 4096;
t = (0:(N - 1))';

%% 1. freq = 0.25, order = 5: H3/H5 alias onto H1, H4 onto DC, H2 sin == 0
freq = 0.25;
sig_fund = 0.3 + 0.8 * cos(2 * pi * freq * t + 0.4);
sig_h2 = 0.05 * cos(pi * t);
sig = sig_fund + sig_h2;

lastwarn('', '');
[sine, err, har, oth, f_out] = tomdec(sig, freq, 5, false);
[~, warnId] = lastwarn;

assert(strcmp(warnId, 'tomdec:aliasedHarmonics'), ...
    'Expected tomdec:aliasedHarmonics warning at freq=0.25, order=5.');
assert(abs(f_out - freq) < 1e-12);
assert(max(abs(sig - (sine + err))) < 1e-12, 'Identity sig = sine + err failed.');
assert(max(abs(err - (har + oth))) < 1e-12, 'Identity err = har + oth failed.');
assert(max(abs(sine - sig_fund)) < 1e-12, 'Fundamental energy leaked into aliased harmonics.');
assert(max(abs(har - sig_h2)) < 1e-12, 'H2 Nyquist harmonic was not recovered cleanly.');
assert(max(abs(oth)) < 1e-12, 'Residual oth should be zero.');

%% 2. Exact Nyquist fundamental (freq = 0.5, order = 5)
sig_nyq = 0.2 + 0.7 * cos(pi * t);
lastwarn('', '');
[sine_n, err_n, har_n, oth_n] = tomdec(sig_nyq, 0.5, 5, false);
[~, warnId_n] = lastwarn;

assert(strcmp(warnId_n, 'tomdec:aliasedHarmonics'));
assert(max(abs(sig_nyq - (sine_n + err_n))) < 1e-12);
assert(max(abs(err_n - (har_n + oth_n))) < 1e-12);
assert(max(abs(sine_n - sig_nyq)) < 1e-12);
assert(max(abs(har_n)) < 1e-12);
assert(max(abs(oth_n)) < 1e-12);

%% 3. Pure DC input via auto-detect (findfreq -> sinfit -> freq = 0)
sig_dc = 0.42 * ones(N, 1);
lastwarn('', '');
[sine_d, err_d, har_d, oth_d, f_dc] = tomdec(sig_dc, 0, 5, false);
[~, warnId_d] = lastwarn;

assert(f_dc == 0);
assert(strcmp(warnId_d, 'tomdec:aliasedHarmonics'));
assert(max(abs(sig_dc - (sine_d + err_d))) < 1e-12);
assert(max(abs(err_d - (har_d + oth_d))) < 1e-12);
assert(max(abs(sine_d - sig_dc)) < 1e-12);
assert(max(abs(har_d)) < 1e-12);
assert(max(abs(oth_d)) < 1e-12);

%% 4. Generic non-aliasing frequency + freq=0 auto-detect sentinel (adcpanel contract)
f_gen = 37 / N;
s1 = 0.1 + 0.9 * cos(2 * pi * f_gen * t - 0.2);
sh = 0.02 * cos(2 * pi * 2 * f_gen * t + 0.5) - 0.01 * sin(2 * pi * 3 * f_gen * t);
lastwarn('', '');
[sine_g, err_g, har_g, oth_g] = tomdec(s1 + sh, f_gen, 5, false);
[~, warnId_g] = lastwarn;

assert(isempty(warnId_g), 'Unexpected warning on non-aliasing frequency: %s', warnId_g);
assert(max(abs((s1 + sh) - (sine_g + err_g))) < 1e-12);
assert(max(abs(err_g - (har_g + oth_g))) < 1e-12);
assert(max(abs(sine_g - s1)) < 1e-12);
assert(max(abs(har_g - sh)) < 1e-12);
assert(max(abs(oth_g)) < 1e-12);

% Passing freq = 0 must auto-detect frequency on sinusoidal input (used by adcpanel.m)
[sine_pure, err_pure, har_pure, oth_pure, f_pure] = tomdec(s1, 0, 5, false);
assert(abs(f_pure - f_gen) < 1e-12, 'freq=0 sentinel failed on pure sine.');
assert(max(abs(sine_pure - s1)) < 1e-12);
assert(max(abs(har_pure)) < 1e-12);
assert(max(abs(oth_pure)) < 1e-12);
assert(max(abs(s1 - (sine_pure + err_pure))) < 1e-12);

% With strong harmonics present (-33 dBc H2, -39 dBc H3), single-tone sinfit
% frequency shifts slightly (~1.7e-8), while decomposition identities remain exact.
[sine_auto, err_auto, har_auto, oth_auto, f_auto] = tomdec(s1 + sh, 0, 5, false);
assert(max(abs((s1 + sh) - (sine_auto + err_auto))) < 1e-12);
assert(max(abs(err_auto - (har_auto + oth_auto))) < 1e-12);
assert(abs(f_auto - f_gen) < 1e-6, 'freq=0 sentinel failed to auto-detect tone.');
assert(max(abs(sine_auto - s1)) < 1e-3);
assert(max(abs(har_auto - sh)) < 1e-3);
assert(max(abs(oth_auto)) < 1e-3);

clear cleanupWarn;
