%% Centralized Configuration for Sinewave Generation
common_gen_sinewave;

%% Sinewave in Nyquist Zones 2 and 3 (defined relative to Fs)
Foffset = 0.04 * Fs; % 100 MHz at Fs = 2.5 GHz (stays cleanly inside Zones 2 & 3 for any Fs)
Nyquist_Zone_Fins = [
    0.5 * Fs + Foffset  % Zone 2: (Fs/2, Fs] -> ~1.35 GHz at Fs = 2.5 GHz
    1.0 * Fs + Foffset  % Zone 3: (Fs, 3*Fs/2] -> ~2.60 GHz at Fs = 2.5 GHz
];

Tj = 250e-15; % 250 fs RMS aperture jitter

for k = 1:length(Nyquist_Zone_Fins)
    Fin_target = Nyquist_Zone_Fins(k);

    J = findbin(Fs, Fin_target, N);
    Fin = J / N * Fs; % Coherent Fin

    F_alias = alias(Fin, Fs); % Aliased frequency in [0, Fs/2]

    ideal_phase = 2 * pi * Fin * (0:N - 1)' / Fs;

    phase_noise_rms = 2 * pi * Fin * Tj; % convert jitter(sec) -> phase jitter(rad)
    phase_jitter = randn(N, 1) * phase_noise_rms; % random jitter
    data = sin(ideal_phase + phase_jitter) * 0.49 + 0.5 + randn(N, 1) * 1e-6;

    Zone = ceil(Fin / (Fs / 2));

    filename = fullfile(subFolder, sprintf("sinewave_Zone%d_Falias_%.0fM_Tj_%dfs.csv", ...
        Zone, F_alias / 1e6, round(Tj * 1e15)));
    ENoB = plotspec(data, "isplot", 0);
    writematrix(data, filename);
    fprintf("  [Zone %d | Fin = %.3f MHz | Falias = %.3f MHz | ENoB = %0.2f] [Save] %s\n", ...
        Zone, Fin / 1e6, F_alias / 1e6, ENoB, filename);
end
