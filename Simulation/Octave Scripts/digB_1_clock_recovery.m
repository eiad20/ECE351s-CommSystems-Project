% Digital Part B, Item 1(d): Clock Recovery Comparison
% Compares Polar NRZ and Bipolar AMI for 10101010, 11111111, and 00000000
% and saves the figure to digB_1_figures/CLK_Recovery_Patterns.png.

clear; clc; close all;

out_dir = "digB_1_figures";
if ~exist(out_dir, "dir")
  mkdir(out_dir);
endif

%% Parameters & Test Patterns
Tb  = 1;
A   = 1;
sps = 100;
dt  = Tb / sps;
half_sps = sps / 2;

patterns = [
  1 0 1 0 1 0 1 0;
  1 1 1 1 1 1 1 1;
  0 0 0 0 0 0 0 0
];
pattern_names = {"10101010", "11111111", "00000000"};
N_bits = size(patterns, 2);
t = (0:N_bits * sps - 1) * dt;

%% Encode All Patterns
P_NRZ = zeros(3, N_bits * sps);
AMI   = zeros(3, N_bits * sps);

for n = 1:3
  bits = patterns(n, :);

  % Polar NRZ
  P_NRZ(n, :) = reshape(repmat((2 * bits - 1) * A, sps, 1), 1, []);

  % Bipolar AMI (resetting polarity to +A for each pattern)
  ami_levels = zeros(1, N_bits);
  ones_idx   = find(bits == 1);
  ami_levels(ones_idx) = A * (-1).^(0:length(ones_idx) - 1);
  AMI(n, :)  = reshape([repmat(ami_levels, half_sps, 1); zeros(half_sps, N_bits)], 1, []);
endfor

%% Plot 2x3 Comparison Grid (Top: Polar NRZ, Bottom: AMI)
figure("Position", [100, 100, 1250, 560]);

for n = 1:3
  % Top row: Polar NRZ
  subplot(2, 3, n);
  plot(t, P_NRZ(n, :), "Color", [0.12, 0.47, 0.71], "LineWidth", 1.8);
  hold on;
  for k = 1:N_bits - 1
    plot([k, k], [-1.35, 1.35], "--", "Color", [0.75, 0.75, 0.75], "LineWidth", 0.8);
  endfor
  hold off;
  ylim([-1.35, 1.35]);
  xlim([0, N_bits]);
  title(["Polar NRZ: " pattern_names{n}]);
  if n == 1
    ylabel("Voltage (V)");
  endif
  grid on;

  % Bottom row: AMI
  subplot(2, 3, n + 3);
  plot(t, AMI(n, :), "Color", [0.84, 0.15, 0.16], "LineWidth", 1.8);
  hold on;
  for k = 1:N_bits - 1
    plot([k, k], [-1.35, 1.35], "--", "Color", [0.75, 0.75, 0.75], "LineWidth", 0.8);
  endfor
  hold off;
  ylim([-1.35, 1.35]);
  xlim([0, N_bits]);
  title(["AMI: " pattern_names{n}]);
  xlabel("Time (s)");
  if n == 1
    ylabel("Voltage (V)");
  endif
  grid on;
endfor

print(fullfile(out_dir, "CLK_Recovery_Patterns.png"), "-dpng", "-r200");
