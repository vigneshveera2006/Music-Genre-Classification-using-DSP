%% SEGREGATE_DATASET  -  sort audio files into one folder per genre
% The genre is read from the START of each file name, e.g.
%   blues.00000.wav  -> genres\blues\
%   hiphop.00042.wav -> genres\hiphop\
%   rock_song1.mp3   -> genres\rock\      (letters before the first . _ - or digit)
%
% Put ALL downloaded/unzipped audio in:  C:\Users\vigne\OneDrive\Desktop\DSP\raw_audio
% (sub-folders inside raw_audio are searched too)
clear; clc;

baseFolder = 'C:\Users\vigne\OneDrive\Desktop\DSP';
srcFolder  = fullfile(baseFolder, 'raw_audio');
dstFolder  = fullfile(baseFolder, 'genres');

if ~isfolder(srcFolder)
    mkdir(srcFolder);
    error('Created "%s". Copy your audio files into it and run again.', srcFolder);
end

exts  = {'wav','au','mp3','flac','m4a'};
files = [];
for e = 1:numel(exts)
    files = [files; dir(fullfile(srcFolder, '**', ['*.' exts{e}]))]; %#ok<AGROW>
end
fprintf('Found %d audio files in raw_audio\n', numel(files));

counts = containers.Map();
for i = 1:numel(files)
    genre = lower(regexp(files(i).name, '^[A-Za-z]+', 'match', 'once'));
    if isempty(genre)
        fprintf('  skipped (no genre in name): %s\n', files(i).name);
        continue;
    end
    outDir = fullfile(dstFolder, genre);
    if ~isfolder(outDir), mkdir(outDir); end
    copyfile(fullfile(files(i).folder, files(i).name), fullfile(outDir, files(i).name));
    if isKey(counts, genre), counts(genre) = counts(genre) + 1; else, counts(genre) = 1; end
end

fprintf('\nCopied into %s :\n', dstFolder);
k = keys(counts);
for i = 1:numel(k)
    fprintf('  %-12s %d files\n', k{i}, counts(k{i}));
end
fprintf('\nDone. Now run train_genre_classifier\n');
