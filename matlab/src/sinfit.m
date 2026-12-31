function [fitout,freq,mag,dc,phi] = sinfit(sig,varargin)
%SINFIT Four-parameter iterative sine wave fitting
%   This function performs a 4-parameter sine wave fit to input signal using
%   an iterative least-squares method. The four parameters are: amplitude,
%   phase, DC offset, and frequency. The frequency is refined iteratively
%   using a gradient descent approach until convergence.
%
%   Syntax:
%     [fitout, freq, mag, dc, phi] = SINFIT(sig)
%     [fitout, freq, mag, dc, phi] = SINFIT(sig, f0)
%     [fitout, freq, mag, dc, phi] = SINFIT(sig, f0, tol)
%     [fitout, freq, mag, dc, phi] = SINFIT(sig, f0, tol, rate)
%     [fitout, freq, mag, dc, phi] = SINFIT(sig, f0, tol, rate, fsearch)
%     [fitout, freq, mag, dc, phi] = SINFIT(sig, 'Name', Value, ...)
%
%   Inputs:
%     sig - Input signal to be fitted
%       Vector (row or column) or Matrix (averaged across columns)
%
%   Name-Value Arguments (or positional in order: f0, tol, rate, fsearch, verbose, niter):
%     f0 - Initial frequency estimate (normalized by sample count)
%       Scalar, Range: [0, 0.5]
%       Default: 0 (triggers automatic estimation from FFT peak)
%     tol - Convergence tolerance for relative error
%       Scalar, positive real number
%       Default: 1e-12
%     rate - Step size rate for frequency update (learning rate)
%       Scalar, Range: (0, 1]
%       Default: 0.5
%     fsearch - Force fine frequency search iteration
%       Scalar, {0, 1}
%       Default: 0 (auto-enabled when f0=0)
%       Set to 1 to enable iterative frequency refinement
%     verbose - Enable verbose output during iteration
%       Scalar, {0, 1}
%       Default: 0
%       Set to 1 to print iteration progress messages
%     niter - Maximum iterations for frequency refinement
%       Positive integer
%       Default: 100
%
%   Outputs:
%     fitout - Fitted sine wave signal
%       Vector (column)
%     freq - Fitted normalized frequency (cycles per sample)
%       Scalar, Range: [0, 0.5]
%     mag - Fitted signal amplitude (peak value)
%       Scalar, non-negative
%     dc - Fitted DC offset
%       Scalar
%     phi - Fitted phase in radians
%       Scalar, Range: [-pi, pi]
%
%     Convention: fitout = mag*cos(2*pi*freq*t + phi) + dc
%
%   Examples:
%     % Fit a noisy sine wave with known frequency
%     t = 0:99;
%     sig = 3*cos(2*pi*0.1*t - pi/4) + 0.5 + 0.1*randn(1,100);
%     [fitout, freq, mag, dc, phi] = sinfit(sig, 0.1);
%
%   Algorithm:
%     1. Initial 3-parameter fit (A, B, dc) using linear least squares
%        with cos/sin basis at estimated frequency
%     2. Iterative refinement: compute gradient of frequency error,
%        update frequency, and re-solve least squares
%     3. Converge when relative frequency error < tol or max iterations reached
%     4. Convert to amplitude-phase form: mag = sqrt(A^2+B^2), phi = atan2(B,A)
%
%   Notes:
%     - For matrix input, signal is averaged across columns first
%     - Frequency f0 is normalized: f0 = f_Hz / f_sample
%     - Phase convention: positive phase = signal leads cos(2*pi*freq*t)
%
%   See also: fft, lsqcurvefit, nlinfit

    % Input validation
    if ~isnumeric(sig) || ~isreal(sig)
        error('sinfit:invalidInput', 'Input signal must be a real numeric array.');
    end

    if isempty(sig)
        error('sinfit:emptyInput', 'Input signal cannot be empty.');
    end

    % Reshape input to column vector and average across columns
    [N,M] = size(sig);
    if(N == 1)
       sig = sig';
       N = M;
    end
    sig = mean(sig,2);

    % Parse optional inputs (order: f0, tol, rate, fsearch, verbose, niter for backward compatibility)
    p = inputParser;
    addOptional(p, 'f0', 0, @(x) isnumeric(x) && isscalar(x) && (x >= 0) && (x <= 0.5));
    addOptional(p, 'tol', 1e-12, @(x) isnumeric(x) && isscalar(x) && (x > 0));
    addOptional(p, 'rate', 0.5, @(x) isnumeric(x) && isscalar(x) && (x > 0) && (x <= 1));
    addOptional(p, 'fsearch', 0, @(x) isnumeric(x) && isscalar(x));
    addOptional(p, 'verbose', 0, @(x) isnumeric(x) && isscalar(x) && ismember(x, [0, 1]));
    addOptional(p, 'niter', 100, @(x) isnumeric(x) && isscalar(x) && (x > 0));
    parse(p, varargin{:});
    f0 = p.Results.f0;
    tol = p.Results.tol;
    rate = p.Results.rate;
    fsearch = p.Results.fsearch;
    verbose = p.Results.verbose;
    niter = p.Results.niter;

    % Center signal before FFT and least-squares solves so large DC offsets
    % do not cause floating-point cancellation against small AC components.
    sig_mean = mean(sig);
    if max(sig) == min(sig)
        % Avoid 1-ULP roundoff residuals on non-dyadic constants (e.g. 0.1*ones(100,1))
        sig_c = zeros(N, 1);
    else
        sig_c = sig - sig_mean;
    end

    % Shared edge threshold separating DC / Nyquist from interior frequencies
    edge_tol = 1e-10;
    min_freq = edge_tol;
    max_freq = 0.5 - edge_tol;

    % Automatic frequency estimation using FFT with parabolic interpolation
    if(f0 == 0)
        fsearch = 1;  % Auto-enable fine search when frequency is auto-estimated
        if N < 2 || max(sig) == min(sig)
            % Constant (pure DC) or single-sample signal: no AC energy
            f0 = 0;
            fsearch = 0;
        else
            spec = abs(fft(sig_c));
            spec(1) = 0;  % Remove DC bin
            % Retain bins 1 .. floor(N/2)+1 so even-N records include Nyquist (N/2 + 1)
            nspec = floor(N / 2) + 1;
            spec = spec(1:nspec);

            [peak_val, k0] = max(spec);
            if peak_val == 0
                f0 = 0;
                fsearch = 0;
            elseif k0 > 1 && k0 < nspec
                % Interior bin: 2-point parabolic interpolation toward taller neighbor
                if spec(k0 + 1) > spec(k0 - 1)
                    r = 1;  % Right neighbor is higher
                else
                    r = -1; % Left neighbor is higher
                end
                k_neighbor = k0 + r;
                denom = spec(k0) + spec(k_neighbor);
                if denom > 0
                    f0 = (k0 - 1 + r * spec(k_neighbor) / denom) / N;
                else
                    f0 = (k0 - 1) / N;
                end
            elseif mod(N, 2) == 1 && k0 == nspec && k0 > 2 && spec(k0 - 1) > 1e-12 * spec(k0)
                % Odd-N top bin (strictly below Nyquist) with left-neighbor leakage.
                % For even N, keep f0 = 0.5 at the Nyquist bin to avoid ill-conditioned
                % near-Nyquist 3-param quadrature blowup; the refinement nudge below
                % still recovers true near-Nyquist tones when Nyquist residual is large.
                f0 = (k0 - 1 - spec(k0 - 1) / (spec(k0) + spec(k0 - 1))) / N;
            else
                % Exact bin center (including even-N Nyquist bin -> f0 = 0.5)
                f0 = (k0 - 1) / N;
            end
            f0 = min(max(f0, 0), 0.5);
        end
    end

    % Initial rank-safe linear least squares fit on centered signal
    time = (0:N-1)';
    [A0, B0, dc0, fit0] = solveThreeParam(sig_c, time, f0, edge_tol);
    initial_sse = sum((sig_c - fit0).^2);
    ac_energy = sum(sig_c.^2);

    freq = f0;
    A = A0;
    B = B0;
    dc = dc0;
    fitout = fit0;

    % Iterative frequency refinement (only if fsearch is enabled)
    if(fsearch)
        run_iter = true;
        if ac_energy == 0 || N < 2
            run_iter = false;
        elseif f0 <= min_freq
            if initial_sse <= 1e-18 * ac_energy
                run_iter = false;
            else
                freq = 0.25 / max(N, 2);
                [A, B, dc, ~] = solveThreeParam(sig_c, time, freq, edge_tol);
            end
        elseif f0 >= max_freq
            if initial_sse <= 1e-18 * ac_energy
                % Exact Nyquist fit already achieved; sin(pi*t) == 0 makes 4-param Jacobian singular
                run_iter = false;
            else
                % Nudge slightly below Nyquist so Gauss-Newton can explore nearby tones
                freq = 0.5 - 0.25 / max(N, 2);
                [A, B, dc, ~] = solveThreeParam(sig_c, time, freq, edge_tol);
            end
        end

        if run_iter
            converged = false;
            left_valid_range = false;
            hit_upper_edge = false;
            relerr = inf;
            last_iter = 0;

            for ii = 1:niter
                last_iter = ii;
                theta = 2*pi*freq*time;

                % Construct least squares matrix with frequency gradient column
                % The 4th column is the partial derivative of the signal w.r.t. frequency
                M = [cos(theta), sin(theta), ones([N,1]), (-A*2*pi*time.*sin(theta)+B*2*pi*time.*cos(theta))/N];
                x = M \ sig_c;
                A = x(1);
                B = x(2);
                dc = x(3);
                delta_f = x(4)*rate/N;  % Frequency update scaled by learning rate

                mag_iter = hypot(x(1), x(2));
                if mag_iter == 0
                    left_valid_range = true;
                    break;
                end

                % Relative error in frequency update (toolbox-free RMS)
                relerr = sqrt(mean((x(4)*M(:,4)).^2)) / mag_iter;

                if verbose
                    fprintf('Freq iterating (%d): freq = %g, delta_f = %g, rel_err = %g\n', ii, freq, delta_f, relerr);
                end

                next_freq = freq + delta_f;
                if ~isfinite(next_freq) || next_freq <= min_freq || next_freq >= max_freq
                    left_valid_range = true;
                    hit_upper_edge = isfinite(next_freq) && (next_freq >= max_freq);
                    break;
                end
                freq = next_freq;

                % Check convergence
                if(relerr < tol)
                    converged = true;
                    break;
                end
            end

            if ~left_valid_range
                % Re-solve 3-parameter linear fit at final refined frequency
                [A, B, dc, fitout] = solveThreeParam(sig_c, time, freq, edge_tol);
                refined_sse = sum((sig_c - fitout).^2);
                if ~isfinite(refined_sse) || refined_sse > initial_sse + 1e-18 * ac_energy
                    freq = f0;
                    A = A0;
                    B = B0;
                    dc = dc0;
                    fitout = fit0;
                    converged = false;
                end
            else
                % Compare initial estimate against exact Nyquist when refinement hits upper edge
                best_freq = f0;
                best_A = A0;
                best_B = B0;
                best_dc = dc0;
                best_fit = fit0;
                best_sse = initial_sse;

                if hit_upper_edge
                    [An, Bn, dcn, fitn] = solveThreeParam(sig_c, time, 0.5, edge_tol);
                    nyq_sse = sum((sig_c - fitn).^2);
                    if nyq_sse <= best_sse
                        best_freq = 0.5;
                        best_A = An;
                        best_B = Bn;
                        best_dc = dcn;
                        best_fit = fitn;
                        best_sse = nyq_sse;
                        % Treat upper-edge Nyquist snap as converged only when the
                        % Nyquist tone actually explains the majority of AC energy.
                        if nyq_sse < 0.5 * ac_energy
                            converged = true;
                        end
                    end
                end

                freq = best_freq;
                A = best_A;
                B = best_B;
                dc = best_dc;
                fitout = best_fit;
            end

            % Warn whenever frequency refinement did not converge
            if ~converged
                warning('sinfit:noConvergence', ...
                    'Failed to converge in %d iterations. Relative error = %.2e', last_iter, relerr);
            end
        end
    end

    % Restore signal mean to DC offset and fitted waveform
    dc = dc + sig_mean;
    fitout = fitout + sig_mean;

    % Convert to magnitude-phase form
    mag = hypot(A, B);
    if abs(freq - 0.5) <= edge_tol
        % Real Nyquist sampling identifies only signed alternating amplitude A*(-1)^t
        if A < 0
            phi = pi;
        else
            phi = 0;
        end
    else
        phi = -atan2(B, A);  % Negative sign for convention: mag*cos(2*pi*freq*t + phi)
    end
end

function [A, B, dc, fit] = solveThreeParam(sig, time, f, edge_tol)
%SOLVETHREEPARAM Rank-safe 3-parameter fit at fixed normalized frequency f in [0, 0.5].
    N = length(sig);
    theta = 2 * pi * f * time;
    if f <= edge_tol
        % Pure DC: cos(0) is collinear with ones and sin(0) == 0
        A = 0;
        B = 0;
        dc = mean(sig);
        fit = dc * ones(N, 1);
    elseif abs(f - 0.5) <= edge_tol
        % Exact Nyquist: sin(pi*t) == 0 identically; solve reduced 2-column system
        cvec = cos(theta);
        x = [cvec, ones(N, 1)] \ sig;
        A = x(1);
        B = 0;
        dc = x(2);
        fit = A * cvec + dc;
    else
        M = [cos(theta), sin(theta), ones(N, 1)];
        x = M \ sig;
        A = x(1);
        B = x(2);
        dc = x(3);
        fit = A * M(:, 1) + B * M(:, 2) + dc;
    end
end
