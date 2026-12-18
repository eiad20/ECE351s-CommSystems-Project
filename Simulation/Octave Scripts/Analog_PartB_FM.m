clear; clc; close all;

%% Parameters
fm = 20;            % Message frequency (Hz)
fc = 500;           % Carrier frequency (Hz)
Ac = 1;             % Unmodulated carrier amplitude
betas = [0.2, 1, 5];

% Sampling setup (choose T so df = fs/N is small enough to resolve 20 Hz spacing)
fs = 20000;         % Sampling frequency (Hz)
T  = 1;             % Observation duration (s) -> df = 1 Hz
N  = fs * T;
t  = (0:N-1)/fs;

m = cos(2*pi*fm*t);

%% 1. Generate FM signals & plot in time domain
s = zeros(length(betas), N);
for k = 1:length(betas)
    beta = betas(k);
    % Single-tone FM: integral of cos(2*pi*fm*t) is sin(2*pi*fm*t)/(2*pi*fm)
    % Phase deviation = beta * sin(2*pi*fm*t)
    s(k, :) = Ac * cos(2*pi*fc*t + beta * sin(2*pi*fm*t));
end

figure('Name', 'FM Signals - Time Domain');
for k = 1:length(betas)
    subplot(3, 1, k);
    plot(t*1000, s(k, :), 'LineWidth', 1.1);
    xlim([0, 100]); % Zoom to 2 message cycles (50 ms each)
    ylim([-1.3, 1.3]);
    grid on;
    title(sprintf('FM Signal in Time Domain (\\beta = %.1f)', betas(k)));
    xlabel('Time (ms)');
    ylabel('s(t)');
end

%% 2. Spectrum & significant side frequencies (> 1% of Ac)
f = (-N/2:N/2-1)*(fs/N);
threshold = 0.01 * Ac;

figure('Name', 'FM Spectra');
for k = 1:length(betas)
    beta = betas(k);
    S = fftshift(abs(fft(s(k, :))) / (N/2)); % Single-tone normalized amplitude

    % Analytical Bessel-based count (avoids FFT spectral leakage errors)
    max_n = 25;
    n_vals = 1:max_n;
    bessel_amps = abs(besselj(n_vals, beta)) * Ac;
    j0_amp = abs(besselj(0, beta)) * Ac;

    sig_pairs = sum(bessel_amps > threshold);
    sig_sides = 2 * sig_pairs;

    % Outermost significant sideband index (handles non-monotonic Bessel dips)
    idx_last = find(bessel_amps > threshold, 1, 'last');
    if isempty(idx_last), idx_last = 0; end

    % Bandwidth estimates
    bw_carson = 2 * fm * (beta + 1);
    bw_spec   = 2 * idx_last * fm;

    % Dynamic plot window based on Carson / spectral bandwidth
    bw_plot = max(260, ceil(1.2 * max(bw_carson, bw_spec) / 2));

    subplot(3, 1, k);
    plot(f, S, 'LineWidth', 1.1);
    hold on;
    plot([f(1), f(end)], [threshold, threshold], '--r', 'LineWidth', 1.0);
    text(fc + bw_plot*0.55, threshold + 0.08, '1% Threshold', 'Color', 'r');
    xlim([fc - bw_plot, fc + bw_plot]);
    ylim([0, 1.1]);
    grid on;
    title(sprintf('Magnitude Spectrum (\\beta = %.1f)', betas(k)));
    xlabel('Frequency (Hz)');
    ylabel('|S(f)|');

    fprintf('beta = %.1f | J0 = %.3f | Sig. sides = %d (%d pairs) | Spec BW = %.1f Hz | Carson BW = %.1f Hz\n', ...
        beta, j0_amp, sig_sides, sig_pairs, bw_spec, bw_carson);
end

%% 3. NBFM vs AM comparison for beta = 0.2
beta_nb = 0.2;
s_nbfm = Ac * cos(2*pi*fc*t + beta_nb * sin(2*pi*fm*t));
s_am   = Ac * (1 + beta_nb * m) .* cos(2*pi*fc*t); % Same modulation index for comparison

S_nbfm = fftshift(abs(fft(s_nbfm)) / (N/2));
S_am   = fftshift(abs(fft(s_am))   / (N/2));

figure('Name', 'NBFM vs AM (beta = 0.2)');
plot(f, S_nbfm, 'b', 'LineWidth', 1.2); hold on;
plot(f, S_am, '--r', 'LineWidth', 1.2);
xlim([fc - 100, fc + 100]);
ylim([0, 1.1]);
grid on;
legend('NBFM (\beta = 0.2)', 'AM (\mu = 0.2)');
title('Spectrum Comparison: NBFM vs. AM');
xlabel('Frequency (Hz)');
ylabel('|S(f)|');
