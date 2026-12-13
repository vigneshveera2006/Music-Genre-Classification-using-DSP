%% MUSIC GENRE CLASSIFICATION USING SPECTRAL FEATURES  (training + testing)
% Folder layout expected:
%   genres/
%       blues/      *.wav
%       classical/  *.wav
%       rock/       *.wav
%       ...         (one sub-folder per genre; folder name = genre label)
clear; clc; close all;

%% ---------------- SETTINGS ----------------
datasetPath   = 'C:\Users\vigne\OneDrive\Desktop\DSP\genres';   % <-- change to your dataset folder
maxSeconds    = 30;         % use first 30 s of each song
k             = 5;          % neighbours for kNN
trainRatio    = 0.8;        % 80 % train, 20 % test
recompute     = true;       % false = reuse features.mat if it exists
rng(1);                     % reproducible split

%% ---------------- 1. FEATURE EXTRACTION ----------------
if ~recompute && isfile('features.mat')
    load('features.mat', 'Xall', 'yall', 'classNames', 'featNames');
else
    d = dir(datasetPath);
    d = d([d.isdir] & ~startsWith({d.name}, '.'));
    classNames = {d.name};
    nC = numel(classNames);
    if nC == 0, error('No genre sub-folders found in "%s".', datasetPath); end

    exts = {'*.wav','*.au','*.mp3','*.flac','*.m4a'};
    Xall = []; yall = [];
    for c = 1:nC
        files = [];
        for e = 1:numel(exts)
            files = [files; dir(fullfile(datasetPath, classNames{c}, exts{e}))]; %#ok<AGROW>
        end
        fprintf('Genre %-12s : %d files\n', classNames{c}, numel(files));
        for i = 1:numel(files)
            fpath = fullfile(files(i).folder, files(i).name);
            try
                info = audioinfo(fpath);
                n    = min(info.TotalSamples, round(maxSeconds * info.SampleRate));
                [x, fs] = audioread(fpath, [1 n]);
                [f, featNames] = extractFeatures(x, fs);
                Xall = [Xall; f];            %#ok<AGROW>
                yall = [yall; c];            %#ok<AGROW>
            catch ME
                fprintf('   skipped %s (%s)\n', files(i).name, ME.message);
            end
        end
    end
    save('features.mat', 'Xall', 'yall', 'classNames', 'featNames');
end
nC = numel(classNames);
fprintf('\nTotal songs: %d, features per song: %d\n', size(Xall,1), size(Xall,2));

%% ---------------- 2. STRATIFIED TRAIN / TEST SPLIT ----------------
trainIdx = []; testIdx = [];
for c = 1:nC
    ids = find(yall == c);
    ids = ids(randperm(numel(ids)));
    nTr = round(trainRatio * numel(ids));
    trainIdx = [trainIdx; ids(1:nTr)];       %#ok<AGROW>
    testIdx  = [testIdx;  ids(nTr+1:end)];   %#ok<AGROW>
end
Xtr = Xall(trainIdx,:);  ytr = yall(trainIdx);
Xte = Xall(testIdx,:);   yte = yall(testIdx);

%% ---------------- 3. NORMALISATION (z-score, train stats only) ----------------
mu    = mean(Xtr, 1);
sigma = std(Xtr, 0, 1);  sigma(sigma == 0) = 1;
Xtr = (Xtr - mu) ./ sigma;
Xte = (Xte - mu) ./ sigma;

%% ---------------- 4. CLASSIFICATION ----------------
pred = knnPredict(Xtr, ytr, Xte, k, nC);
acc  = mean(pred == yte) * 100;
fprintf('\n=== kNN (k=%d) TEST ACCURACY: %.2f %% ===\n', k, acc);

% accuracy for different k
ks = 1:2:15;  accK = zeros(size(ks));
for i = 1:numel(ks)
    accK(i) = mean(knnPredict(Xtr, ytr, Xte, ks(i), nC) == yte) * 100;
end

%% ---------------- 5. CONFUSION MATRIX + PER-CLASS ACCURACY ----------------
C = accumarray([yte pred], 1, [nC nC]);
fprintf('\nPer-genre accuracy:\n');
for c = 1:nC
    fprintf('  %-12s %.1f %%\n', classNames{c}, 100 * C(c,c) / max(sum(C(c,:)), 1));
end

figure('Name','Confusion Matrix');
imagesc(C); colormap(parula); colorbar;
set(gca, 'XTick', 1:nC, 'XTickLabel', classNames, ...
         'YTick', 1:nC, 'YTickLabel', classNames, 'XTickLabelRotation', 45);
xlabel('Predicted genre'); ylabel('True genre');
title(sprintf('Confusion Matrix (accuracy = %.1f %%)', acc));
for r = 1:nC
    for c = 1:nC
        text(c, r, num2str(C(r,c)), 'HorizontalAlignment','center', 'Color','w', 'FontWeight','bold');
    end
end

%% ---------------- 6. FEATURE VISUALISATION ----------------
figure('Name','Spectral features per genre');
sel = [1 3 5 6];      % centroid, rolloff, flatness, zcr  (means)
selNames = {'Spectral centroid (Hz)','Spectral rolloff (Hz)','Spectral flatness','Zero-crossing rate'};
for s = 1:numel(sel)
    m = accumarray(yall, Xall(:, sel(s)), [nC 1], @mean);
    subplot(2,2,s); bar(m); grid on;
    set(gca, 'XTick', 1:nC, 'XTickLabel', classNames, 'XTickLabelRotation', 45);
    title(selNames{s});
end

figure('Name','Accuracy vs k');
plot(ks, accK, '-o', 'LineWidth', 1.5); grid on;
xlabel('k'); ylabel('Test accuracy (%)'); title('Effect of k in kNN');

%% ---------------- 7. SAVE MODEL FOR NEW SONGS ----------------
model.Xtrain = Xtr; model.ytrain = ytr; model.mu = mu; model.sigma = sigma;
model.k = k; model.classNames = classNames; model.featNames = featNames;
save('genre_model.mat', '-struct', 'model');
fprintf('\nModel saved to genre_model.mat. Use predict_genre(''song.wav'') to test a new song.\n');
