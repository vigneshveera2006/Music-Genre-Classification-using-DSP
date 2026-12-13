function [feat, names] = extractFeatures(x, fs)
% EXTRACTFEATURES  Spectral feature vector for one audio clip.
%   feat  : 1 x 40 row vector  (20 features x [mean, std] over all frames)
%   names : 1 x 40 cell array of feature names
%
% Features per frame: spectral centroid, bandwidth, rolloff(85%), flux,
% flatness, zero-crossing rate, RMS energy, 13 MFCCs.
% Needs MATLAB R2016b+ (implicit expansion). No toolboxes required.

nMfcc = 13;  nMel = 26;

%% 1. Pre-processing
x = mean(x, 2);                 % stereo -> mono
x = x - mean(x);                % remove DC
mx = max(abs(x));
if mx > 0, x = x / mx; end      % amplitude normalisation

%% 2. Framing (about 46 ms frames, 50 % overlap)
frameLen = 2^nextpow2(round(0.046 * fs));
hop      = frameLen / 2;
if numel(x) < frameLen, x(end+1:frameLen, 1) = 0; end
nFrames  = floor((numel(x) - frameLen) / hop) + 1;
idx      = (1:frameLen)' + (0:nFrames-1) * hop;
frames   = x(idx);              % frameLen x nFrames

%% 3. Time-domain features
zcr = sum(abs(diff(sign(frames), 1, 1)), 1) / (2 * frameLen);
rms = sqrt(mean(frames.^2, 1));

%% 4. Windowing + FFT magnitude spectrum
w     = 0.54 - 0.46 * cos(2*pi*(0:frameLen-1)' / (frameLen-1));  % Hamming
X     = abs(fft(frames .* w, frameLen));
X     = X(1:frameLen/2 + 1, :);
freqs = (0:frameLen/2)' * fs / frameLen;
P     = X.^2;
S     = sum(X, 1) + eps;

%% 5. Spectral features
centroid  = sum(freqs .* X, 1) ./ S;
bandwidth = sqrt(sum((freqs - centroid).^2 .* X, 1) ./ S);

cs = cumsum(P, 1) ./ (sum(P, 1) + eps);
[~, ri] = max(cs >= 0.85, [], 1);
rolloff = reshape(freqs(ri), 1, []);

Xn   = X ./ S;
flux = [0, sqrt(sum(diff(Xn, 1, 2).^2, 1))];

flatness = exp(mean(log(X + eps), 1)) ./ (mean(X, 1) + eps);

%% 6. MFCCs (mel filterbank -> log -> DCT)
hz2mel = @(f) 2595 * log10(1 + f/700);
mel2hz = @(m) 700 * (10.^(m/2595) - 1);
melPts = linspace(hz2mel(0), hz2mel(fs/2), nMel + 2);
hzPts  = mel2hz(melPts);
fb = zeros(nMel, numel(freqs));
for m = 1:nMel
    lo = hzPts(m); c = hzPts(m+1); hi = hzPts(m+2);
    up   = (freqs - lo) / (c - lo);
    down = (hi - freqs) / (hi - c);
    fb(m, :) = max(0, min(up, down))';
end
logMel = log(fb * P + eps);

D = zeros(nMfcc, nMel);
for k = 0:nMfcc-1
    D(k+1, :) = sqrt(2/nMel) * cos(pi * k * ((0:nMel-1) + 0.5) / nMel);
end
D(1, :) = D(1, :) / sqrt(2);
mfcc = D * logMel;                          % nMfcc x nFrames

%% 7. Summarise over time: mean and std of every feature
F    = [centroid; bandwidth; rolloff; flux; flatness; zcr; rms; mfcc];
feat = [mean(F, 2); std(F, 0, 2)]';

base  = [{'centroid','bandwidth','rolloff','flux','flatness','zcr','rms'}, ...
         arrayfun(@(k) sprintf('mfcc%d', k), 1:nMfcc, 'UniformOutput', false)];
names = [strcat(base, '_mean'), strcat(base, '_std')];
end
