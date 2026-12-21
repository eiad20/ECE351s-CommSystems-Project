clear; close all; clc;
makeFigs = 1;
outDir1 = 'Analog_PA_I1to4_Figs/';  outDir6 = 'Analog_PA_I6_Figs/';
if makeFigs
  if ~exist(outDir1, 'dir'), mkdir(outDir1); end
  if ~exist(outDir6, 'dir'), mkdir(outDir6); end
end

fs = 4000;  Ts = 1/fs;
T  = 5;     fm = 20;
fc = 200;
t  = 0:Ts:T;
N  = length(t);
sincf = @(x) sin(pi*x + (x==0)*1e-30) ./ (pi*x + (x==0)*1e-30);

m = cos(2*pi*fm*t);
m(1) = 0.5*m(1);  m(end) = 0.5*m(end);

Nfft = 2^20;
f  = (-Nfft/2 : Nfft/2-1) * (fs/Nfft);
M  = Ts * fftshift(fft(m, Nfft));
Ma = (T/2) * exp(-1j*pi*f*T) .* (sincf((f-fm)*T) + sincf((f+fm)*T));
err_FT = max(abs(abs(M) - abs(Ma)));  err_cplx = max(abs(M - Ma));
Mc = Ts * fftshift(fft(m(1:end-1)));  fcoarse = (-(N-1)/2 : (N-1)/2-1) * (fs/(N-1));

absM = abs(M);  pos = (f >= 0);
Bm = f( find(pos & (absM >= 0.01*max(absM)), 1, 'last') );
fprintf('Item 3: complex max error = %.2e\n', err_cplx);
fprintf('Item 3: max |M|-|Ma| = %.2e   peak |M| = %.4f (theory %.4f)\n', err_FT, max(absM), T/2);
fprintf('Item 4: B_m (1%% criterion) = %.2f Hz\n', Bm);

c = cos(2*pi*fc*t);   sn = sin(2*pi*fc*t);
Nf = 2^17;
ff = (-Nf/2 : Nf/2-1) * (fs/Nf);
toTime = @(X) real(ifft(ifftshift(X)));
cut    = @(x) x(1:N);

s_dsb = m .* c;

Bf = 100;
Hlsb = double((abs(ff) >= fc-Bf) & (abs(ff) <= fc));
S_dsb = fftshift(fft(s_dsb, Nf));
s_lsb_filt = cut(toTime(S_dsb .* Hlsb));

Hpi2  = -1j * sign(ff);
Mp    = fftshift(fft(m, Nf));
m_hat = cut(toTime(Mp .* Hpi2));
s_lsb_ph = 0.5 * (m .* c + m_hat .* sn);

d = s_lsb_filt - s_lsb_ph;
rms = @(x) sqrt(mean(x.^2));
in = (t > 0.1 & t < T-0.1);
fprintf('Item 6b interior: rms diff=%.2e (%.3f%%) max diff=%.2e\n', rms(d(in)), 100*rms(d(in))/rms(s_lsb_ph(in)), max(abs(d(in))));
fprintf('Item 6b: rms(filter)=%.4f rms(phasing)=%.4f rms diff=%.2e (%.3f%%) max diff=%.2e\n', ...
        rms(s_lsb_filt), rms(s_lsb_ph), rms(d), 100*rms(d)/rms(s_lsb_ph), max(abs(d)));

spec = @(x) Ts * abs(fftshift(fft(x, Nfft)));
S_ph  = spec(s_lsb_ph);   S_fl = spec(s_lsb_filt);   S_ds = spec(s_dsb);
idxD = find(f > 0 & S_ds >= 0.01*max(S_ds));  dl = f(idxD(1));  dh = f(idxD(end));
idxP = find(f > 0 & S_ph >= 0.01*max(S_ph));  pl = f(idxP(1));  ph_ = f(idxP(end));
idxF = find(f > 0 & S_fl >= 0.01*max(S_fl));  fl = f(idxF(1));  fh = f(idxF(end));
B_dsb      = dh - dl;
B_ssb      = fc - pl;
fprintf('DSB-SC band: %.2f - %.2f Hz  -> B = %.2f Hz\n', dl, dh, B_dsb);
fprintf('SSB   band: %.2f - %.2f Hz (phasing) | %.2f - %.2f Hz (filter)\n', pl, ph_, fl, fh);
fprintf('SSB bandwidth (fc - f_low) = %.2f Hz ; ratio DSB/SSB = %.2f\n', B_ssb, B_dsb/B_ssb);

Hlp = double(abs(ff) <= 60);
demod = @(s) cut(toTime(fftshift(fft(s .* (4*c), Nf)) .* Hlp));
m_rec_ph = demod(s_lsb_ph);   m_rec_fl = demod(s_lsb_filt);
m_ref    = cut(toTime(Mp .* Hlp));
fprintf('Item 6c: rms err (phasing)=%.4f  (filter)=%.4f  | interior max err=%.4f | LPF-only ref err=%.2e\n', ...
        rms(m_rec_ph - m), rms(m_rec_fl - m), max(abs(m_rec_ph(in) - m(in))), rms(m_rec_ph - m_ref));
fprintf('         interior rms err (phasing)=%.4f  (filter)=%.4f\n', rms(m_rec_ph(in)-m(in)), rms(m_rec_fl(in)-m(in)));

if ~makeFigs, return; end
newFig = @(n, h) figure(n, 'Position', [100 100 1000 h], 'PaperPositionMode', 'auto');
lw = {'LineWidth', 1.4};

newFig(1, 740); clf;
subplot(2,1,1); plot(t, m, 'b'); grid on; xlabel('Time (s)'); ylabel('m(t) (V)');
title('Item 1: message m(t) = cos(2\pi20t), 0 < t < 5 s'); axis([-0.5 5.5 -1.3 1.3]);
subplot(2,1,2); plot(t, m, 'b', lw{:}); grid on; xlabel('Time (s)'); ylabel('m(t) (V)');
title('Zoom: first 0.2 s (4 periods of the 20 Hz tone)'); axis([0 0.22 -1.3 1.3]);
print('-dpng', [outDir1 'Item1_message.png']);

newFig(2, 800); clf;
subplot(2,1,1); plot(f, absM, 'b', lw{:}, f, abs(Ma), 'r--', lw{:}); grid on; axis([-60 60 -0.1 2.7]);
xlabel('Frequency (Hz)'); ylabel('|M(f)| (V.s)'); legend('Numerical (zero-padded FFT)', 'Analytical expression', 'Location', 'north');
title('Items 2-3: magnitude spectrum of m(t)');
subplot(2,1,2); plot(f, absM, 'b', lw{:}, f, abs(Ma), 'r--', lw{:}); grid on; axis([18 22 -0.1 2.7]);
xlabel('Frequency (Hz)'); ylabel('|M(f)| (V.s)'); legend('Numerical (zero-padded FFT)', 'Analytical expression');
title('Zoom around f = 20 Hz: main lobe 2/T = 0.4 Hz wide, zeros every 1/T = 0.2 Hz');
print('-dpng', [outDir1 'Item3_spectrum.png']);

newFig(3, 520); clf;
plot(f, absM, 'b', lw{:}, fcoarse, abs(Mc), 'ko', 'MarkerSize', 4); grid on; axis([10 30 -0.1 2.7]);
xlabel('Frequency (Hz)'); ylabel('|M(f)| (V.s)');
legend('Zero-padded FFT, \Deltaf = 0.0038 Hz', 'Plain 20000-point DFT, \Deltaf = 0.2 Hz', 'Location', 'northwest');
title('Item 3: effect of frequency resolution');
print('-dpng', [outDir1 'Item3_resolution.png']);

newFig(4, 800); clf;
thr = 0.01*max(absM);
subplot(2,1,1); plot(f, absM, 'b', lw{:}, [0 60], thr*[1 1], 'r--', lw{:}, Bm*[1 1], [-1 3], 'k:', lw{:}); grid on;
axis([0 50 -0.1 2.7]); xlabel('Frequency (Hz)'); ylabel('|M(f)| (V.s)');
legend('|M(f)|', sprintf('1%% of maximum = %.3f', thr), sprintf('B = %.2f Hz', Bm));
title('Item 4: 1% bandwidth of m(t)');
subplot(2,1,2); plot(f, absM, 'b', lw{:}, [0 60], thr*[1 1], 'r--', lw{:}, Bm*[1 1], [-1 3], 'k:', lw{:}); grid on;
axis([22 32 0 0.09]); xlabel('Frequency (Hz)'); ylabel('|M(f)| (V.s)');
legend('|M(f)|', sprintf('1%% of maximum = %.3f', thr), sprintf('B = %.2f Hz', Bm));
title('Zoom on the last sidelobe crossing the 1% line');
print('-dpng', [outDir1 'Item4_bandwidth.png']);

newFig(5, 800); clf;
subplot(2,1,1); plot(f, S_ds, 'b', lw{:}, ff, 0.7*Hlsb, 'r--', lw{:}); grid on;
axis([60 340 -0.05 1.35]); xlabel('Frequency (Hz)'); ylabel('Magnitude (V.s)');
legend('|S_{DSB}(f)|', 'LSB filter mask (100-200 Hz, scaled)');
title('Item 6(a), method 1: DSB-SC spectrum and ideal LSB band-pass filter');
subplot(2,1,2); plot(f, S_fl, 'b', lw{:}); grid on; axis([60 340 -0.05 1.35]);
xlabel('Frequency (Hz)'); ylabel('Magnitude (V.s)'); legend('|S_{LSB}(f)| after filtering');
title('Filter output: only the lower sideband (below fc = 200 Hz) remains');
print('-dpng', [outDir6 'Item6a_SidebandFiltering.png']);

newFig(6, 800); clf;
subplot(2,1,1); plot(t, m, 'b', lw{:}, t, m_hat, 'r--', lw{:}); grid on; axis([0.5 0.7 -1.4 2.4]);
xlabel('Time (s)'); ylabel('Amplitude (V)'); legend('m(t)', 'm(t) after own 90\circ shifter, H(f) = -j sgn(f)');
title('Item 6(a), method 2: output of the frequency-domain phase shifter');
nz = (ff ~= 0) & (abs(ff) <= 100);
subplot(2,1,2); plot(ff(nz), angle(Hpi2(nz))*180/pi, 'b', lw{:}); grid on; axis([-110 110 -120 120]);
xlabel('Frequency (Hz)'); ylabel('Phase of H(f) (degrees)');
title('Phase response: -90\circ for f > 0, +90\circ for f < 0, |H(f)| = 1');
print('-dpng', [outDir6 'Item6a_Phasing.png']);

newFig(7, 1060); clf;
subplot(3,1,1); plot(t, s_lsb_filt, 'b', lw{:}, t, s_lsb_ph, 'r--', lw{:}); grid on; axis([2.50 2.56 -0.6 1.2]);
xlabel('Time (s)'); ylabel('Amplitude (V)'); legend('Sideband filtering', 'Phasing'); title('Item 6(b): LSB signals in the time domain');
subplot(3,1,2); plot(f, S_fl, 'b', lw{:}, f, S_ph, 'r--', lw{:}); grid on; axis([150 210 -0.05 1.35]);
xlabel('Frequency (Hz)'); ylabel('Magnitude (V.s)'); legend('Sideband filtering', 'Phasing'); title('Spectra');
subplot(3,1,3); plot(t, 1000*d, 'k'); grid on; xlim([-0.25 5.25]); xlabel('Time (s)'); ylabel('Difference (mV)');
title(sprintf('Difference (filtering - phasing): interior rms %.2f mV; large only at the two jumps', 1000*rms(d(in))));
print('-dpng', [outDir6 'Item6b_Comparison.png']);

newFig(8, 560); clf; hold on;
patch([dl dh dh dl], [-0.05 -0.05 1.6 1.6], [0.91 0.91 1.00], 'EdgeColor', 'none');
patch([pl fc fc pl], [-0.05 -0.05 1.6 1.6], [0.93 0.80 0.88], 'EdgeColor', 'none');
h1 = plot(f, S_ds, 'b', lw{:}); h2 = plot(f, S_ph, 'r', lw{:}); h3 = plot([fc fc], [-0.05 1.6], 'k:', lw{:});
grid on; box on; axis([140 260 -0.05 1.6]); xlabel('Frequency (Hz)'); ylabel('Magnitude (V.s)');
legend([h1 h2 h3], sprintf('DSB-SC (B = %.1f Hz)', B_dsb), sprintf('LSB-SSB (B = %.1f Hz)', B_ssb), 'fc = 200 Hz');
title('Item 6(b): occupied bands (shaded) of DSB-SC and SSB, 1% criterion');
print('-dpng', [outDir6 'Item6b_Bandwidth.png']);

newFig(9, 1060); clf;
subplot(3,1,1); plot(t, m, 'b', lw{:}, t, m_rec_ph, 'r--', lw{:}, t, m_rec_fl, 'g:', lw{:}); grid on; axis([0 0.3 -1.1 2.6]);
xlabel('Time (s)'); ylabel('Amplitude (V)'); legend('Original m(t)', 'Recovered (phasing SSB)', 'Recovered (filtered SSB)');
title('Item 6(c): coherent SSB demodulation, start of the message');
subplot(3,1,2); plot(t, m, 'b', lw{:}, t, m_rec_ph, 'r--', lw{:}); grid on; axis([2.4 2.5 -1.1 2.1]);
xlabel('Time (s)'); ylabel('Amplitude (V)'); legend('Original m(t)', 'Recovered'); title('Mid-message detail');
subplot(3,1,3); plot(t, m_rec_fl - m, 'Color', [0.3 0.75 0.3]); hold on; plot(t, m_rec_ph - m, 'k'); grid on;
axis([-0.1 5.1 -0.65 0.15]); xlabel('Time (s)'); ylabel('Error (V)'); legend('Filtering', 'Phasing', 'Location', 'south');
title('Recovery error: ringing at the jumps only (Gibbs, 60 Hz LPF)');
print('-dpng', [outDir6 'Item6c_Demodulation.png']);
