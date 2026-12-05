function export_hep_reference(outDir, bbRoot)
% EXPORT_HEP_REFERENCE - MATLAB reference outputs of RUN_HEP, COMPUTE_HEP_TF
% and CFA_MAP, for the Python parity tests (python/tests/test_hep_parity.py).
%
% Inputs (outDir/hep/input_<rec>.mat): the EEG channels of a sample
% recording (dataset.set, sub-047_rest.set), high-passed at 0.5 Hz and
% cropped to 150 s, its events, the ECG and PPG channels, and the heartbeats
% as brainbeats_process finds them (get_RR, clean_rr: detected beats and the
% beats kept, 1-based). Each case runs RUN_HEP of the BrainBeats checkout
% bbRoot (main) with clean_eeg off and one set of options, and saves the
% options, the epochs and HEP.brainbeats (outDir/hep/<case>.mat;
% resumable: existing files are skipped). Also: COMPUTE_HEP_TF alone (tf_*),
% and units.mat with RandStream's rand and randperm on several seeds.
%
% Usage (EEGLAB on the path):
%   matlab -batch "eeglab nogui; export_hep_reference(outDir)"
%
% Copyright (C) - Cedric Cannard, 2026

if nargin < 2 || isempty(bbRoot)
    bbRoot = fullfile(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath'))))), 'BrainBeats');   % next to this repository
end
outDir = fullfile(outDir, 'hep');
if ~exist(outDir, 'dir'), mkdir(outDir); end

if ~exist('pop_loadset', 'file'), eeglab; close; end
p = strsplit(path, pathsep);
old = p(contains(p, 'BrainBeats', 'IgnoreCase', true) & ~startsWith(p, bbRoot));
if ~isempty(old), rmpath(old{:}); end
addpath(bbRoot, fullfile(bbRoot, 'functions'), fullfile(bbRoot, 'tests'));
fprintf('run_HEP from %s\n', which('run_HEP'));
stubs = fullfile(tempdir, 'bb_parity_stubs');
if ~exist(stubs, 'dir'), mkdir(stubs); end
fid = fopen(fullfile(stubs, 'progressbar.m'), 'w');
fprintf(fid, 'function progressbar(varargin)\nend\n');
fclose(fid);
addpath(stubs);

units(outDir);

base = struct('heart_signal', 'ecg', 'heart_channels', {{'ECG'}}, 'clean_eeg', false, ...
    'vis_outputs', false, 'vis_cleaning', false, 'save', false, 'analysis', 'hep');

S = make_input(outDir, bbRoot, 'dataset.set', 'sample');
run_case(outDir, 'sample_default', S, base, 'ecg');
run_case(outDir, 'sample_surr', S, setf(base, 'hep_surrogates', 20), 'ecg');
run_case(outDir, 'sample_tfce', S, setf(setf(setf(base, 'hep_surrogates', 10), 'hep_surr_stat', 'tfce'), ...
    'hep_tf_freqs', [6 12]), 'ecg');
run_case(outDir, 'sample_adaptive', S, setf(base, 'hep_window', 'adaptive'), 'ecg');
run_case(outDir, 'sample_keepheart', S, setf(base, 'keep_heart', true), 'ecg');
o = setf(setf(setf(setf(base, 'hep_roi', {'Cz' 'Pz' 'CPz'}), 'hep_baseline_win', [-200 -100]), ...
    'hep_tf_freqs', [5 20]), 'hep_window', [-250 550]);
run_case(outDir, 'sample_roi_bl', S, o, 'ecg');
run_case(outDir, 'sample_nocfa_nodetected', S, setf(setf(base, 'hep_cfa', false), 'no_detected', true), 'ecg');
B = S;   % a data discontinuity in the middle
B.event(end+1) = struct('type', 'boundary', 'latency', 60*S.srate + 0.5, 'duration', 0);
run_case(outDir, 'sample_boundary', B, setf(base, 'hep_surrogates', 5), 'ecg');
run_case(outDir, 'sample_ppg', S, setf(setf(setf(base, 'heart_signal', 'ppg'), 'heart_channels', {'PPG'}), ...
    'ppg_transit', 250), 'ppg');
run_case(outDir, 'sample_ics', S, setf(setf(base, 'hep_level', 'both'), 'hep_surrogates', 5), 'ecg');

U = make_input(outDir, bbRoot, 'sub-047_rest.set', 'sub047');
run_case(outDir, 'sub047_default', U, setf(base, 'hep_surrogates', 10), 'ecg');

% compute_hep_tf alone: excluded spans, boundaries, prestim, TFCE
tf_case(outDir, 'tf_direct', S);
fprintf('export_hep_reference done\n');
end

function S = make_input(outDir, bbRoot, file, rec)
f = fullfile(outDir, ['input_' rec '.mat']);
if exist(f, 'file'), S = load(f); return; end
E = pop_loadset('filename', file, 'filepath', fullfile(bbRoot, 'sample_data'));
E = pop_select(E, 'point', [1 round(150*E.srate)]);
lab = {E.chanlocs.labels};
ecg = double(E.data(strcmpi(lab, 'ECG'), :));
ppg = double(E.data(strcmpi(lab, 'PPG'), :));
iE = ~contains(lower(lab), {'ecg' 'ekg' 'ppg'});
E = pop_select(E, 'channel', find(iE));
E = highpass_eeg(E, 0.5);
S = struct('rec', rec, 'srate', E.srate, 'data', double(E.data), 'ref', char(string(E.ref)));
S.labels = {E.chanlocs.labels};
S.chanlocs = rmfield(E.chanlocs, setdiff(fieldnames(E.chanlocs), {'labels' 'X' 'Y' 'Z' 'theta' 'radius' ...
    'sph_theta' 'sph_phi' 'sph_radius' 'type'}));
S.event = struct('type', {E.event.type}, 'latency', {E.event.latency}, 'duration', {E.event.duration});
S.ecg = ecg;  S.ppg = ppg;
times = (0:numel(ecg)-1) / E.srate * 1000;
for kind = {'ecg' 'ppg'}
    x = S.(kind{1});
    if isempty(x), continue; end
    params = struct('fs', E.srate, 'heart_signal', kind{1});
    [RR, RR_t, peaks, sig, sig_t] = get_RR(x, times, params);
    [~, ~, np, ~, ii] = clean_rr(RR_t, RR, sig(peaks), peaks, 'interpolate_missing', true, ...
        'ecg_signal', sig, 'sig_t', sig_t, 'fs', E.srate);
    S.([kind{1} '_detected']) = peaks(:)';
    S.([kind{1} '_beats']) = np(~ii);
    S.([kind{1} '_beats']) = S.([kind{1} '_beats'])(:)';
end
save(f, '-struct', 'S', '-v7');
end

function s = setf(s, f, v)
s.(f) = v;
end

function E = to_eeg(S)
E = eeg_emptyset;
E.data = single(S.data);  E.srate = S.srate;  E.nbchan = size(S.data,1);
E.pnts = size(S.data,2);  E.trials = 1;  E.xmin = 0;  E.xmax = (E.pnts-1)/E.srate;
E.chanlocs = S.chanlocs;  E.ref = S.ref;
E.event = S.event;
if ~isempty(E.event)
    for i = 1:numel(E.event), E.event(i).urevent = i; end
end
E.setname = S.rec;
E = eeg_checkset(E);
E.data = S.data;   % double, as the Python input
end

function run_case(outDir, name, S, opts, kind)
f = fullfile(outDir, [name '.mat']);
if exist(f, 'file')   % resumable: a case that failed is run again
    o = load(f, 'err');
    if isempty(o.err), fprintf('%s: exists, skipped\n', name); return; end
end
fprintf('\n===== %s =====\n', name);
R = struct('name', name, 'input', S.rec, 'kind', kind, 'err', '');
params = opts;
noDetected = isfield(params, 'no_detected') && params.no_detected;
if isfield(params, 'no_detected'), params = rmfield(params, 'no_detected'); end
R.opts = params;                 % as given to Python (ppg_transit: numeric, unshifted beats)
E = to_eeg(S);
R.event = S.event;
Rpeaks = S.([kind '_beats']);
detected = S.([kind '_detected']);
CARDIO = eeg_emptyset;
CARDIO.data = [S.ecg; S.ppg];  CARDIO.srate = S.srate;  CARDIO.nbchan = 2;
CARDIO.pnts = size(S.data,2);  CARDIO.trials = 1;  CARDIO.xmin = 0;
CARDIO.xmax = (CARDIO.pnts-1)/S.srate;
CARDIO.chanlocs = struct('labels', {'ECG' 'PPG'});
CARDIO = eeg_checkset(CARDIO);
CARDIO = pop_select(CARDIO, 'channel', find(ismember({CARDIO.chanlocs.labels}, cellstr(params.heart_channels))));
if strcmpi(params.heart_signal, 'ppg')
    % brainbeats_process: PPG beats shifted back by the pulse arrival time
    pat = params.ppg_transit;
    Rpeaks = Rpeaks - round(pat/1000*E.srate);  Rpeaks(Rpeaks < 1) = [];
    detected = detected - round(pat/1000*E.srate);  detected(detected < 1) = [];
    E.brainbeats.preprocessings.ppg_transit = struct('median', pat, 'method', 'user');
end
if ~noDetected, params.detected_beats = detected; end
if strcmp(name, 'sample_ics')
    % a fixed decomposition (PCA rotation), so that the ICs are the same in Python
    X = double(S.data);  X = X - mean(X, 2);
    C = (X*X')/size(X,2);  C = (C + C')/2;
    [V, ~] = eig(C);  V = fliplr(V);
    E.icaweights = V';  E.icasphere = eye(size(X,1));
    E.icawinv = pinv(E.icaweights * E.icasphere);  E.icachansind = 1:size(X,1);
    R.icaweights = E.icaweights;
end
try
    HEP = run_HEP(E, CARDIO, params, Rpeaks);
    R.data = double(HEP.data);  R.times = HEP.times;  R.xmin = HEP.xmin;  R.xmax = HEP.xmax;
    R.beat = arrayfun(@(e) epoch_beat(HEP, e), 1:HEP.trials);
    R.labels = {HEP.chanlocs.labels};
    bb = HEP.brainbeats;
    if isfield(bb, 'ics') && isstruct(bb.ics) && isfield(bb.ics, 'chanlocs'), bb.ics = rmfield(bb.ics, 'chanlocs'); end
    R.bb = bb;
catch ME
    R.err = getReport(ME, 'extended', 'hyperlinks', 'off');
    fprintf('error: %s\n', R.err);
end
save(f, '-struct', 'R', '-v7');
end

function b = epoch_beat(E, e)
% run_HEP's epoch_beat: heartbeat number of the R-peak that time-locks epoch e
ev = E.epoch(e).event; lat = E.epoch(e).eventlatency; ty = E.epoch(e).eventtype;
if ~iscell(lat), lat = {lat}; ty = {ty}; end
lat = cell2mat(lat); lat(~strcmp(ty, 'R-peak')) = Inf;
[~, i0] = min(abs(lat));
b = E.event(ev(i0)).beat;
end

function tf_case(outDir, name, S)
f = fullfile(outDir, [name '.mat']);
if exist(f, 'file'), fprintf('%s: exists, skipped\n', name); return; end
fprintf('\n===== %s =====\n', name);
X = S.data([2 13 24 40], :);       % Fz Pz Cz C1
beats = S.ecg_beats;
opts = struct('freqs', 5:2:15, 'nSurr', 30, 'nSurrHep', 200, 'stat', 'tfce', 'seed', 3, ...
    'allBeats', S.ecg_beats, 'boundaries', [20000.5 21000], 'exclude', [5000 5600; 30000 30100], ...
    'prestim', struct('win', [-300 -50], 'bands', [4 8; 8 13; 13 20], 'names', {{'theta' 'alpha' 'beta'}}));
R = struct('name', name, 'X', X, 'fs', S.srate, 'beats', beats, 'win', [-300 600], 'opts', opts, 'err', '');
try
    [tf, surr] = compute_hep_tf(X, S.srate, beats, [-300 600], opts);
    R.tf = tf;  R.surr = surr;
catch ME
    R.err = getReport(ME, 'basic');
end
save(f, '-struct', 'R', '-v7');
end

function units(outDir)
% RandStream('twister') rand and randperm (and the next draw after each call)
f = fullfile(outDir, 'units.mat');
if exist(f, 'file'), return; end
seeds = [0 1 2 7 42 12345];
nk = [10 1; 4 1; 10 3; 12 3; 13 3; 10 10; 100 10; 100 25; 100 26; 600 520; 700 100; 5000 2000; 333 333; 50 0];
R = struct('seeds', seeds, 'nk', nk);
R.rand = zeros(numel(seeds), 10);
R.perm = cell(numel(seeds), size(nk,1));  R.next = zeros(numel(seeds), size(nk,1));
R.full = cell(numel(seeds), 1);  R.full_next = zeros(numel(seeds), 1);
for i = 1:numel(seeds)
    rs = RandStream('twister', 'Seed', seeds(i));  R.rand(i,:) = rand(rs, 1, 10);
    for j = 1:size(nk,1)
        rs = RandStream('twister', 'Seed', seeds(i));
        R.perm{i,j} = randperm(rs, nk(j,1), nk(j,2));  R.next(i,j) = rand(rs);
    end
    rs = RandStream('twister', 'Seed', seeds(i));
    R.full{i} = randperm(rs, 37);  R.full_next(i) = rand(rs);
end
R.lin = {linspace(-952, 1248, 551), linspace(-300, 596, 225), linspace(0, 123, 6), linspace(-1, 1, 7), ...
    linspace(-0.3, 0.3, 4)};
save(f, '-struct', 'R', '-v7');
end
