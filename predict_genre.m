function predict_genre(filePath)
% PREDICT_GENRE  Classify one audio file using the model saved by
% train_genre_classifier.m.
%   predict_genre('mysong.wav')   or   predict_genre()  (opens file dialog)

if nargin < 1
    [f, p] = uigetfile({'*.wav;*.mp3;*.au;*.flac;*.m4a', 'Audio files'});
    if isequal(f, 0), return; end
    filePath = fullfile(p, f);
end

M = load('genre_model.mat');

info = audioinfo(filePath);
n = min(info.TotalSamples, round(30 * info.SampleRate));
[x, fs] = audioread(filePath, [1 n]);

feat = extractFeatures(x, fs);
fz   = (feat - M.mu) ./ M.sigma;
[pred, votes] = knnPredict(M.Xtrain, M.ytrain, fz, M.k, numel(M.classNames));

fprintf('\nPredicted genre: %s\n', upper(M.classNames{pred}));
for c = 1:numel(M.classNames)
    fprintf('  %-12s %d / %d votes\n', M.classNames{c}, votes(c), M.k);
end

% ---- plots ----
mono = mean(x, 2);
t = (0:numel(mono)-1) / fs;
figure('Name', 'Prediction');
subplot(3,1,1); plot(t, mono); xlabel('Time (s)'); ylabel('Amplitude');
title('Waveform'); axis tight;

subplot(3,1,2);
if exist('spectrogram', 'file')
    spectrogram(mono, hamming(1024), 512, 1024, fs, 'yaxis');
    title('Spectrogram');
else
    text(0.1, 0.5, 'Signal Processing Toolbox needed for spectrogram'); axis off;
end

subplot(3,1,3); bar(votes); grid on;
set(gca, 'XTick', 1:numel(M.classNames), 'XTickLabel', M.classNames, 'XTickLabelRotation', 45);
ylabel('kNN votes'); title(['Predicted: ' M.classNames{pred}]);
end
