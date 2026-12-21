clear; close all; clc;

%% 1. Time and Frequency Parameters
fs = 5000;              % Sampling frequency (Hz)
Ts = 1/fs;
t = 0:Ts:5;             % Time vector from 0 to 5 seconds (25,001 samples)
active = (t > 0) & (t < 5);

%% 2. Baseband Message Signals
m1 = zeros(size(t));
m1(active) = cos(2*pi*20*t(active));

m2 = zeros(size(t));
m2(active) = 0.8*cos(2*pi*15*t(active)) + 0.5*sin(2*pi*25*t(active));

m3 = zeros(size(t));
m3(active) = 0.9*cos(2*pi*18*t(active)) .* exp(-((t(active) - 2.5).^2) / (2 * 1.2^2));

%% 3. DSB-SC Modulation and FDM Signal
fc1 = 200;              % Carrier frequencies (Hz) for Channels 1, 2, and 3
fc2 = 400;
fc3 = 600;

s1 = m1 .* cos(2*pi*fc1*t);
s2 = m2 .* cos(2*pi*fc2*t);
s3 = m3 .* cos(2*pi*fc3*t);

s_fdm = s1 + s2 + s3;

%% 4. FDM Spectrum Calculation and Plot [Item C.1]
N = length(s_fdm);
f = (-N/2 : N/2 - 1) * (fs / N);
S_fdm = abs(fftshift(fft(s_fdm))) / N;

figure;
plot(f, S_fdm, 'b', 'LineWidth', 1.2);
grid on;
xlim([-800 800]);
title('Spectrum of the FDM Signal');
xlabel('Frequency (Hz)');
ylabel('Magnitude |S_{FDM}(f)|');

hold on;
max_val = max(S_fdm);
ylim([0 max_val*1.32]);
text(200, 0.25 + 0.015, 'Ch 1', 'HorizontalAlignment', 'center', 'FontWeight', 'bold', 'FontSize', 9);
text(400, 0.20 + 0.015, 'Ch 2', 'HorizontalAlignment', 'center', 'FontWeight', 'bold', 'FontSize', 9);
text(600, 0.125 + 0.015, 'Ch 3', 'HorizontalAlignment', 'center', 'FontWeight', 'bold', 'FontSize', 9);
legend('|S_{FDM}(f)|', 'Location', 'northwest');
xticks([-600, -400, -200, 0, 200, 400, 600]);

%% 5. 1% Bandwidth, Guard Band, and Minimum Carrier Spacing [Item C.2]
pos = (f >= 0);
f_pos = f(pos);
msgs = {m1, m2, m3};
BWs = zeros(1, 3);

for k = 1:3
    mag_pos = abs(fftshift(fft(msgs{k}))) / N;
    mag_pos = mag_pos(pos);
    idx = find(mag_pos >= 0.01 * max(mag_pos), 1, 'last');
    if ~isempty(idx)
        BWs(k) = f_pos(idx);
    end
end

B1 = BWs(1);
B2 = BWs(2);
B3 = BWs(3);
B_max = max(BWs);

carrier_spacing = fc2 - fc1;                 % 200 Hz spacing
guard_band = carrier_spacing - 2 * B_max;    % Guard band using widest channel
min_carrier_spacing = 2 * B_max;             % Minimum spacing without overlap

fprintf('--- Part C Summary Metrics ---\n');
fprintf('1%% Bandwidths: B1 = %.2f Hz, B2 = %.2f Hz, B3 = %.2f Hz\n', B1, B2, B3);
fprintf('Carrier Spacing = %.2f Hz | Guard Band = %.2f Hz | Min Spacing = %.2f Hz\n', ...
    carrier_spacing, guard_band, min_carrier_spacing);

%% 6. Superheterodyne Receiver (f_IF = 100 Hz, High-Side Injection) [Item C.3]
f_IF = 100;             % Fixed intermediate frequency (Hz)
BW_IF = 30;             % Passband half-width around f_IF

% 3(a) Tune to Channel 1 (fc1 = 200 Hz)
f_LO1 = fc1 + f_IF;     % 300 Hz

v_mix1 = s_fdm .* cos(2*pi*f_LO1*t);
V_mix1 = fftshift(fft(v_mix1));
H_IF = (abs(f) >= (f_IF - BW_IF)) & (abs(f) <= (f_IF + BW_IF));
v_IF1 = real(ifft(ifftshift(V_mix1 .* H_IF)));

v_demod1 = v_IF1 .* cos(2*pi*f_IF*t);
V_demod1 = fftshift(fft(v_demod1));
H_LPF = abs(f) <= BW_IF;
m1_rec = 4 * real(ifft(ifftshift(V_demod1 .* H_LPF)));

figure;
plot(t, m1, 'b', 'LineWidth', 1.5); hold on;
plot(t, m1_rec, 'r--', 'LineWidth', 1.2);
grid on; xlim([0 0.2]);
title('Channel 1 Recovery (f_{LO} = 300 Hz, f_{IF} = 100 Hz)');
xlabel('Time (s)'); ylabel('Amplitude');
legend('Original m_1(t)', 'Recovered m_1(t)');

% 3(b) Re-tune to Channel 2 (fc2 = 400 Hz) by changing f_LO only
f_LO2 = fc2 + f_IF;     % 500 Hz
f_LO3 = fc3 + f_IF;     % 700 Hz

v_mix2 = s_fdm .* cos(2*pi*f_LO2*t);
V_mix2 = fftshift(fft(v_mix2));
v_IF2 = real(ifft(ifftshift(V_mix2 .* H_IF))); % Reuses the same IF filter H_IF

v_demod2 = v_IF2 .* cos(2*pi*f_IF*t);
V_demod2 = fftshift(fft(v_demod2));
m2_rec = 4 * real(ifft(ifftshift(V_demod2 .* H_LPF)));

figure;
plot(t, m2, 'b', 'LineWidth', 1.5); hold on;
plot(t, m2_rec, 'r--', 'LineWidth', 1.2);
grid on; xlim([0 0.2]);
title('Channel 2 Recovery Using Same IF Filter (f_{LO} = 500 Hz, f_{IF} = 100 Hz)');
xlabel('Time (s)'); ylabel('Amplitude');
legend('Original m_2(t)', 'Recovered m_2(t)');

fprintf('f_LO values: Ch1 = %.1f Hz, Ch2 = %.1f Hz, Ch3 = %.1f Hz | Tuning Range = %.1f Hz to %.1f Hz (Span = %.1f Hz)\n', ...
    f_LO1, f_LO2, f_LO3, f_LO1, f_LO3, f_LO3 - f_LO1);

%% 7. Image Frequency Analysis and Mitigation [Item C.4]

% 4(a) Image frequency for Channel 1 with high-side injection
f_img1 = fc1 + 2 * f_IF; % 200 + 200 = 400 Hz (overlaps Channel 2)
fprintf('Ch 1 Image Frequency = %.1f Hz (overlaps Ch 2 carrier = %.1f Hz)\n', f_img1, fc2);

% 4(b) Image interference without an RF pre-selector filter
V_IF1_mag = abs(fftshift(fft(v_IF1))) / N;
figure;
plot(f, V_IF1_mag, 'r', 'LineWidth', 1.2);
grid on; xlim([-200 200]);
title('IF Filter Output Spectrum (Wanted Ch 1 + Image Ch 2 around 100 Hz)');
xlabel('Frequency (Hz)'); ylabel('Magnitude |V_{IF1}(f)|');

m1_corrupted = m1_rec;

figure;
plot(t, m1, 'b', 'LineWidth', 1.5); hold on;
plot(t, m1_corrupted, 'k--', 'LineWidth', 1.2);
grid on; xlim([0 0.2]);
title('Corrupted Demodulated m_1(t) Due to Image Interference (No RF Filter)');
xlabel('Time (s)'); ylabel('Amplitude');
legend('Original m_1(t)', 'Corrupted m_1(t)');

% 4(c) RF band-pass pre-selector filter before the mixer
S_fdm_fft = fftshift(fft(s_fdm));
H_RF1 = (abs(f) >= (fc1 - BW_IF)) & (abs(f) <= (fc1 + BW_IF));
s_rf1 = real(ifft(ifftshift(S_fdm_fft .* H_RF1)));

v_mix_rf1 = s_rf1 .* cos(2*pi*f_LO1*t);
V_mix_rf1 = fftshift(fft(v_mix_rf1));
v_IF_rf1 = real(ifft(ifftshift(V_mix_rf1 .* H_IF)));

v_demod_rf1 = v_IF_rf1 .* cos(2*pi*f_IF*t);
V_demod_rf1 = fftshift(fft(v_demod_rf1));
m1_rec_clean = 4 * real(ifft(ifftshift(V_demod_rf1 .* H_LPF)));

figure;
plot(t, m1, 'b', 'LineWidth', 1.5); hold on;
plot(t, m1_rec_clean, 'g--', 'LineWidth', 1.2);
grid on; xlim([0 0.2]);
title('Channel 1 Recovery with RF Pre-Selector Filter');
xlabel('Time (s)'); ylabel('Amplitude');
legend('Original m_1(t)', 'Recovered m_1(t) (Clean)');

fprintf('4(c) RF Filter Selectivity: Passband [%.0f, %.0f] Hz, Rejects Image [%.0f, %.0f] Hz\n', ...
    fc1 - BW_IF, fc1 + BW_IF, f_img1 - BW_IF, f_img1 + BW_IF);

% 4(d) Higher intermediate frequency (f_IF = 300 Hz) to move images outside FDM band
f_IF_new = 300;
f_LO1_new = fc1 + f_IF_new; % 500 Hz
f_img1_new = fc1 + 2 * f_IF_new;
f_img2_new = fc2 + 2 * f_IF_new;
f_img3_new = fc3 + 2 * f_IF_new;

v_mix_new = s_fdm .* cos(2*pi*f_LO1_new*t);
V_mix_new = fftshift(fft(v_mix_new));
H_IF_new = (abs(f) >= (f_IF_new - BW_IF)) & (abs(f) <= (f_IF_new + BW_IF));
v_IF_new = real(ifft(ifftshift(V_mix_new .* H_IF_new)));

v_demod_new = v_IF_new .* cos(2*pi*f_IF_new*t);
V_demod_new = fftshift(fft(v_demod_new));
m1_rec_newIF = 4 * real(ifft(ifftshift(V_demod_new .* H_LPF)));

figure;
plot(t, m1, 'b', 'LineWidth', 1.5); hold on;
plot(t, m1_rec_newIF, 'm--', 'LineWidth', 1.2);
grid on; xlim([0 0.2]);
title('Channel 1 Recovery with Higher IF (f_{IF} = 300 Hz)');
xlabel('Time (s)'); ylabel('Amplitude');
xlim([0 0.2]);
ylim([-1.2 1.2]);
legend('Original m_1(t)', 'Recovered m_1(t) (f_{IF} = 300 Hz)', ...
       'Location', 'northoutside', 'Orientation', 'horizontal');

fprintf('New f_IF = %.1f Hz -> Images: %.1f Hz, %.1f Hz, %.1f Hz\n', ...
    f_IF_new, f_img1_new, f_img2_new, f_img3_new);
fprintf('4(d) Trade-off: Gain = images moved outside FDM band; Loss = higher-Q/sharper IF filter needed\n');
