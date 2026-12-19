% Digital Part B, Item 1: Line Coding (Polar NRZ vs. Bipolar AMI)
% Generates time-domain waveforms (64 bits) and averaged PSD (16,384 bits)
% and saves figures to digB_1_figures/.

clear; clc; close all;
rand("state", 42);

out_dir = "digB_1_figures";
if ~exist(out_dir, "dir")
  mkdir(out_dir);
endif

%% Simulation Parameters
Tb  = 1;            % Bit duration (s), normalized so Rb = 1 bit/s
A   = 1;            % Pulse amplitude (V)
sps = 100;          % Samples per bit (fs = 100 Hz)
dt  = Tb / sps;

%% 1. Time-Domain Waveforms (64 random bits, first 16 bits displayed)
N_bits_td = 64;
bits_td   = randi([0, 1], 1, N_bits_td);

% Polar NRZ: bit 1 -> +A, bit 0 -> -A over full bit period Tb
p_nrz_td = reshape(repmat((2 * bits_td - 1) * A, sps, 1), 1, []);

% Bipolar AMI (50% RZ): bit 1 -> alternating +/-A for Tb/2 then 0; bit 0 -> 0
ami_levels = zeros(1, N_bits_td);
ones_idx   = find(bits_td == 1);
ami_levels(ones_idx) = A * (-1).^(0:length(ones_idx) - 1);
half_sps   = sps / 2;
ami_td     = reshape([repmat(ami_levels, half_sps, 1); zeros(half_sps, N_bits_td)], 1, []);

t_td   = (0:length(p_nrz_td) - 1) * dt;
N_show = 16;
idx_show = 1:(N_show * sps);

figure("Position", [100, 100, 1050, 480]);

subplot(2, 1, 1);
plot(t_td(idx_show), p_nrz_td(idx_show), "Color", [0.12, 0.47, 0.71], "LineWidth", 1.8);
hold on;
for k = 1:N_show - 1
  plot([k, k], [-1.35, 1.35], "--", "Color", [0.75, 0.75, 0.75], "LineWidth", 0.8);
endfor
for k = 1:N_show
  text(k - 0.5, 1.18, num2str(bits_td(k)), "HorizontalAlignment", "center", "FontWeight", "bold", "FontSize", 9);
endfor
hold off;
ylim([-1.35, 1.35]);
xlim([0, N_show]);
title("Polar NRZ Waveform (First 16 of 64 Random Bits)");
ylabel("Voltage (V)");
grid on;

subplot(2, 1, 2);
plot(t_td(idx_show), ami_td(idx_show), "Color", [0.84, 0.15, 0.16], "LineWidth", 1.8);
hold on;
for k = 1:N_show - 1
  plot([k, k], [-1.35, 1.35], "--", "Color", [0.75, 0.75, 0.75], "LineWidth", 0.8);
endfor
hold off;
ylim([-1.35, 1.35]);
xlim([0, N_show]);
title("Bipolar AMI (50% RZ) Waveform (First 16 of 64 Random Bits)");
xlabel("Time (s)");
ylabel("Voltage (V)");
grid on;

print(fullfile(out_dir, "time_domain_waveform.png"), "-dpng", "-r200");

%% 2. Power Spectral Density (16,384 bits = 256 blocks x 64 bits)
N_blk = 64;
K_blk = 256;                        % Total bits = 256 * 64 = 16,384
N_fft = N_blk * sps;
df    = 1 / (N_blk * Tb);
f     = (-N_fft/2 : N_fft/2 - 1) * df;

P_nrz_acc = zeros(1, N_fft);
P_ami_acc = zeros(1, N_fft);

for k = 1:K_blk
  b = randi([0, 1], 1, N_blk);

  % Polar NRZ block
  x_nrz = reshape(repmat((2 * b - 1) * A, sps, 1), 1, []);

  % AMI block
  lvls = zeros(1, N_blk);
  idx1 = find(b == 1);
  lvls(idx1) = A * (-1).^(0:length(idx1) - 1);
  x_ami = reshape([repmat(lvls, half_sps, 1); zeros(half_sps, N_blk)], 1, []);

  % Periodogram accumulation: S(f) = (dt / N_fft) * |FFT(x)|^2
  P_nrz_acc += (dt / N_fft) * abs(fftshift(fft(x_nrz))).^2;
  P_ami_acc += (dt / N_fft) * abs(fftshift(fft(x_ami))).^2;
endfor

PSD_nrz_sim = P_nrz_acc / K_blk;
PSD_ami_sim = P_ami_acc / K_blk;

% Theoretical PSDs
PSD_nrz_th = (A^2 * Tb) * (sinc(f * Tb)).^2;
PSD_ami_th = (A^2 * Tb / 4) * (sinc(f * Tb / 2)).^2 .* (sin(pi * f * Tb)).^2;

figure("Position", [100, 100, 1050, 420]);

subplot(1, 2, 1);
plot(f, PSD_nrz_sim, "Color", [0.12, 0.47, 0.71], "LineWidth", 1.2);
hold on;
plot(f, PSD_nrz_th, "k--", "LineWidth", 1.5);
hold off;
xlim([-4, 4]);
ylim([0, 1.15]);
title("Polar NRZ Power Spectral Density");
xlabel("Frequency (Hz)");
ylabel("PSD (V^2/Hz)");
legend("Simulated (16,384 bits)", "Theory", "Location", "northeast");
grid on;

subplot(1, 2, 2);
plot(f, PSD_ami_sim, "Color", [0.84, 0.15, 0.16], "LineWidth", 1.2);
hold on;
plot(f, PSD_ami_th, "k--", "LineWidth", 1.5);
hold off;
xlim([-4, 4]);
ylim([0, 0.25]);
title("Bipolar AMI Power Spectral Density");
xlabel("Frequency (Hz)");
ylabel("PSD (V^2/Hz)");
legend("Simulated (16,384 bits)", "Theory", "Location", "northeast");
grid on;

print(fullfile(out_dir, "Power_16384bits.png"), "-dpng", "-r200");
