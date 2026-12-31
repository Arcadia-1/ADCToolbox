function [sine, err, har, oth, freq] = tomdec(sig, varargin)
%TOMDEC Thompson decomposition of a single-tone signal into sinewave and errors
%   This function performs Thompson decomposition on a single-tone signal,
%   separating the signal into fundamental sinewave, harmonic distortions, and other
%   errors. The method uses least-squares fitting to decompose the signal.
%
%   Syntax:
%     [sine, err, har, oth, freq] = TOMDEC(sig)
%     [sine, err, har, oth, freq] = TOMDEC(sig, freq)
%     [sine, err, har, oth, freq] = TOMDEC(sig, freq, order)
%     [sine, err, har, oth, freq] = TOMDEC(sig, freq, order, disp)
%   or using parameter pairs:
%     [sine, err, har, oth, freq] = TOMDEC(sig, 'name', value, ...)
%
%   Inputs:
%     sig - Signal to be decomposed
%       Vector
%     freq - Signal frequency (normalized). Optional.
%       Scalar
%       Range: [0, 0.5]
%       Default: auto-detect
%     order - Order of harmonics to fit. Optional.
%       Integer Scalar (1 means no harmonic separation)
%       Default: 1
%     disp - Display switch. Optional.
%       Logical
%       Default: nargout == 0 (auto-display when no outputs)
%
%   Outputs:
%     sine - Fundamental sinewave component (including DC)
%       Vector
%     err - Total error (sig - sine)
%       Vector
%     har - Harmonic distortions
%       Vector
%     oth - All other errors (sig - all harmonics)
%       Vector
%     freq - Signal frequency (normalized)
%       Scalar
%
%   Examples:
%     % Auto-detect frequency and display results
%     tomdec(sig)
%
%     % Specify frequency, fit 10 harmonics
%     [sine, err, har, oth, freq] = tomdec(sig, 0.123)
%
%     % Fit only 5 harmonics without display
%     [sine, err, har, oth, freq] = tomdec(sig, 0.123, 5, false)
%
%   Notes:
%     - The decomposition satisfies: sig = sine + err, err = har + oth
%     - sine contains DC offset and fundamental frequency only
%     - har contains harmonics 2 through order (dependent errors)
%     - oth contains all remaining errors (independent errors)
%     - If freq is not set, the function automatically detects frequency using findfreq
%
%   See also: findfreq, sinefit

    % Parse input arguments
    p = inputParser;
    addOptional(p, 'freq', -1, @(x) isnumeric(x) && isscalar(x) && (x >= 0) && (x <= 0.5));
    addOptional(p, 'order', 1, @(x) isnumeric(x) && isscalar(x) && (x >= 1));
    addOptional(p, 'disp', nargout == 0, @(x) islogical(x) || (isnumeric(x) && isscalar(x)));
    parse(p, varargin{:});
    freq = p.Results.freq;
    order = round(p.Results.order);
    disp = p.Results.disp;
    freqProvided = ~ismember('freq', p.UsingDefaults);

    % Ensure sig is a column vector
    sig = sig(:);
    N = length(sig);

    % Auto-detect frequency if not explicitly provided
    if ~freqProvided
        freq = findfreq(sig);
    end

    % Time column vector
    t = (0:(N - 1))';

    % Fit harmonics up to specified order, folding discrete-time frequencies into
    % [0, 0.5] and skipping aliased/degenerate columns so the active design
    % matrix stays full column rank.
    SI = zeros(N, order);
    SQ = zeros(N, order);
    activeCols = false(1, 1 + 2 * order);
    activeCols(1) = true;  % DC column
    freqTol = 1e-9;
    seenFreqs = 0.0;
    aliasedHarmonics = [];

    for ii = 1:order
        SI(:, ii) = cos(2 * pi * freq * ii * t);
        SQ(:, ii) = sin(2 * pi * freq * ii * t);

        fMod = mod(ii * freq, 1.0);
        fFold = min(fMod, 1.0 - fMod);
        if any(abs(seenFreqs - fFold) < freqTol)
            aliasedHarmonics(end + 1) = ii; %#ok<AGROW>
        else
            seenFreqs(end + 1) = fFold; %#ok<AGROW>
            activeCols(1 + ii) = true;  % Cosine basis for harmonic ii
            % At exact DC or Nyquist, sin(2*pi*fFold*t) == 0 identically.
            if (fFold >= freqTol) && (abs(fFold - 0.5) >= freqTol)
                activeCols(1 + order + ii) = true;  % Sine basis for harmonic ii
            end
        end
    end

    if ~isempty(aliasedHarmonics)
        warning('tomdec:aliasedHarmonics', ...
            ['Harmonic order(s) [%s] alias onto DC or a lower-order harmonic at freq=%.6g; ' ...
             'skipping redundant basis columns so each identifiable discrete frequency is fitted once.'], ...
            num2str(aliasedHarmonics), freq);
    end

    % Solve full-column-rank least-squares system on active basis columns
    A_full = [ones(N, 1), SI, SQ];
    W = zeros(1 + 2 * order, 1);
    W(activeCols) = A_full(:, activeCols) \ sig;

    % DC offset
    DC = W(1);

    % Reconstructed fundamental (including DC)
    sine = DC + SI(:, 1) * W(2) + SQ(:, 1) * W(2 + order);

    % Reconstructed signal with all identifiable harmonics
    signal_all = A_full * W;

    % Compute error components
    err = sig - sine;          % Total error (all non-fundamental)

    har = signal_all - sine;   % Harmonic distortion (2nd through nth identifiable harmonics)

    oth = sig - signal_all;    % Other errors (not captured by harmonics)
    
    % Display results if requested
    if(disp)
        % Find max error location
        [~, idx_max] = max(abs(err));

        % Calculate samples per cycle (consider aliasing and DC/Nyquist edges)
        if freq <= 1e-12 || abs(freq - 0.5) <= 1e-12
            spc = 50;
        elseif freq > 0.25
            spc = round(1 / (0.5 - freq));
        else
            spc = round(1 / freq);
        end

        % Left y-axis: signal and fitted sine
        yyaxis left;
        plot(1:N, sig, 'b.', 'MarkerSize', 4);
        hold on;
        plot(1:N, sine, 'k-', 'LineWidth', 0.5);
        ylabel('Signal');
        % Extend ylim downward to push signal to upper half
        sig_min = min(sig); sig_max = max(sig);
        sig_range = sig_max - sig_min;
        if sig_range == 0, sig_range = 1; end
        ylim([sig_min - sig_range * 1.1, sig_max + sig_range * 0.1]);
        hold off;

        % Right y-axis: error components
        yyaxis right;
        if order == 1
            % Only plot total error when no harmonic separation
            plot(1:N, err, 'r-', 'LineWidth', 1);
            leg_entries = {'Signal', 'Ideal', 'Error'};
            err_min = min(err); err_max = max(err);
        else
            % Plot har and oth overlapped
            plot(1:N, har, 'r-', 'LineWidth', 1);
            hold on;
            plot(1:N, oth, 'b-', 'LineWidth', 1);
            hold off;
            leg_entries = {'Signal', 'Ideal', 'Harmonics', 'Other'};
            err_min = min(min(har),min(oth)); err_max = max(max(har),max(oth));
        end
        ylabel('Error');
        % Extend ylim upward to push errors to lower half
        err_range = err_max - err_min;
        if err_range == 0, err_range = 1; end
        ylim([err_min - err_range * 0.1, err_max + err_range * 1.1]);

        % Set x-axis to show 3 cycles centered at max error
        idx_start = max(1, round(idx_max - max(1.5 * spc, 50)));
        idx_end = min(N, round(idx_max + max(1.5 * spc, 50)));
        xlim([idx_start, idx_end]);

        xlabel('Sample');
        title(sprintf('Thompson Decomposition (@ max err, idx=%d)', idx_max));
        legend(leg_entries, 'Location', 'northeast');
    end

end