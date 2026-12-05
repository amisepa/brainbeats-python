function export_eeg_reference(outDir, bbRoot)
% EXPORT_EEG_REFERENCE - MATLAB reference outputs of GET_EEG_FEATURES, for
% the Python parity tests (python/tests/test_eeg_parity.py).
%
% Each case runs GET_EEG_FEATURES of the BrainBeats checkout bbRoot (main)
% on EEG channels of the sample data, high-passed at 0.5 Hz (heart channels
% removed), with one set of options. One .mat file per case in
% outDir/eeg (resumable: existing files are skipped). Also writes
% outDir/eeg/units.mat with MATLAB's resample and rat on test vectors.
%
% Usage (EEGLAB and the ASCENT plugin on the path):
%   matlab -batch "eeglab nogui; export_eeg_reference(outDir)"
%
% Copyright (C) - Cedric Cannard, 2026

if nargin < 2 || isempty(bbRoot)
    bbRoot = fullfile(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath'))))), 'BrainBeats');   % next to this repository
end
outDir = fullfile(outDir, 'eeg');
if ~exist(outDir, 'dir'), mkdir(outDir); end

if ~exist('pop_loadset', 'file'), eeglab; close; end
p = strsplit(path, pathsep);
old = p(contains(p, 'BrainBeats', 'IgnoreCase', true) & ~startsWith(p, bbRoot));
if ~isempty(old), rmpath(old{:}); end
addpath(bbRoot, fullfile(bbRoot, 'functions'), fullfile(bbRoot, 'tests'));
fprintf('get_eeg_features from %s\n', which('get_eeg_features'));
stubs = fullfile(tempdir, 'bb_parity_stubs');
if ~exist(stubs, 'dir'), mkdir(stubs); end
fid = fopen(fullfile(stubs, 'progressbar.m'), 'w');
fprintf(fid, 'function progressbar(varargin)\nend\n');
fclose(fid);
addpath(stubs);

units(outDir);

E = load_eeg(fullfile(bbRoot, 'sample_data'), 'dataset.set');
E60 = crop(E, 60);
all3 = struct('eeg_time', true, 'eeg_frequency', true, 'eeg_nonlinear', true);
fonly = struct('eeg_time', false, 'eeg_frequency', true, 'eeg_nonlinear', false);
run_case(outDir, 'sample_default', E60, all3);
run_case(outDir, 'sample_norm0', E60, setf(fonly, 'eeg_norm', 0));
run_case(outDir, 'sample_norm2', E60, setf(fonly, 'eeg_norm', 2));
run_case(outDir, 'sample_indiv', E60, setf(fonly, 'eeg_freqbounds', 'individualized'));
run_case(outDir, 'sample_asynorm', E60, setf(fonly, 'asy_norm', true));
run_case(outDir, 'sample_opts', E60, setf(setf(setf(setf(fonly, 'eeg_frange', [2 30]), ...
    'eeg_winlen', 4), 'eeg_winoverlap', 25), 'eeg_wintype', 'hann'));
run_case(outDir, 'sample_full_freq', E, fonly);
run_case(outDir, 'sample_1chan', pick(E60, 1), all3);
run_case(outDir, 'sample_100Hz', resample_set(E60, 100), all3);
run_case(outDir, 'sample_512Hz', resample_set(E60, 512), ...
    struct('eeg_time', true, 'eeg_frequency', false, 'eeg_nonlinear', true));

S = load_eeg(fullfile(bbRoot, 'sample_data'), 'sub-047_rest.set');
run_case(outDir, 'sub047_default', crop(S, 60), all3);
run_case(outDir, 'sub047_indiv', crop(S, 120), setf(fonly, 'eeg_freqbounds', 'individualized'));
fprintf('export_eeg_reference done\n');
end

function E = load_eeg(folder, name)
E = pop_loadset('filename', name, 'filepath', folder);
E = highpass_eeg(E, 0.5);
iE = ~contains(lower({E.chanlocs.labels}), {'ecg' 'ekg' 'ppg'});
E = pop_select(E, 'channel', find(iE));
end

function E = crop(E, sec)
E = pop_select(E, 'point', [1 min(E.pnts, round(sec*E.srate))]);
end

function E = pick(E, i)
E = pop_select(E, 'channel', i);
end

function E = resample_set(E, fsNew)
[pp, qq] = rat(fsNew/E.srate);
X = double(E.data);
Y = zeros(size(X,1), ceil(size(X,2)*pp/qq));
for c = 1:size(X,1)
    Y(c,:) = resample(X(c,:), pp, qq);
end
E.data = Y; E.srate = fsNew; E.pnts = size(Y,2);
E.xmax = (E.pnts-1)/fsNew; E.times = (0:E.pnts-1)/fsNew*1000;
E.event = [];
end

function s = setf(s, f, v)
s.(f) = v;
end

function run_case(outDir, name, E, opts)
f = fullfile(outDir, [name '.mat']);
if exist(f, 'file'), fprintf('%s: exists, skipped\n', name); return; end
fprintf('\n===== %s =====\n', name);
X = double(E.data);
loc = rmfield(E.chanlocs, setdiff(fieldnames(E.chanlocs), {'labels' 'X' 'Y' 'Z'}));
R = struct('name', name, 'fs', E.srate, 'opts', opts, 'chanlocs', loc, 'err', '');
R.data = X;
params = opts;  params.fs = E.srate;  params.chanlocs = E.chanlocs;
try
    [F, P] = get_eeg_features(X, params);
    R.features = F;
    R.params = rmfield(P, 'chanlocs');
catch ME
    R.err = ME.message;
    fprintf('error: %s\n', ME.message);
end
save(f, '-struct', 'R', '-v7');
end

function units(outDir)
% MATLAB resample (polyphase, Kaiser-windowed firls) and rat, on test vectors
f = fullfile(outDir, 'units.mat');
if exist(f, 'file'), return; end
rs = RandStream('twister', 'Seed', 7);
x = cumsum(randn(rs, 1, 3001));
x2 = randn(rs, 1, 997);
pq = [90 250; 9 25; 45 128; 90 512; 3 2; 1 3; 5 1; 1 1; 18 25; 90 1000; 9 50];
R = struct('x', x, 'x2', x2, 'pq', pq);
R.y = cell(size(pq,1), 1);  R.y2 = cell(size(pq,1), 1);
for i = 1:size(pq,1)
    R.y{i} = resample(x, pq(i,1), pq(i,2));
    R.y2{i} = resample(x2, pq(i,1), pq(i,2));
end
fsList = [100.5 128 200 250 256 500 512 1000 1024 2048 160 300 1200 2000 333];
R.fs = fsList;  R.rat = zeros(numel(fsList), 2);
for i = 1:numel(fsList)
    [pp, qq] = rat(90/fsList(i), 1e-4);
    R.rat(i,:) = [pp qq];
end
save(f, '-struct', 'R', '-v7');
end
