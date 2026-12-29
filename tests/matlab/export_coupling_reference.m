function export_coupling_reference(outDir, bbRoot)
% EXPORT_COUPLING_REFERENCE - MATLAB reference outputs of the brain-heart
% coupling analysis (GET_COUPLING_SERIES, COMPUTE_COUPLING, COMPUTE_COMOD,
% COUPLING_LINKS, REPORT_COUPLING and the VAR engine), for the Python parity
% tests (tests/test_coupling_parity.py).
%
% outDir/coupling/input_sim.mat: a simulated recording (5 min at 100 Hz: 4 EEG
% channels with planted brain-heart links and a cardiac field, respiration,
% ECG and PPG channels, the heartbeats), stored as int16 with a scale, so both
% languages start from the same numbers. Each sim_* case calls the functions
% as brainbeats_process does (mode 3) with one set of options and saves the
% options, the series S, the coupling results with the comodulation
% coherence, the links, the checks and the report.
%   sim_beat     beat grid, 'auto' regions, respiration channel, ECG
%                reference, windows of 120 s, F-tests only
%   sim_uniform  2-Hz grid, two named regions, cardiac field 'both', ECG-derived
%                respiration, vascular series (PAT, pulse amplitude), gaps in
%                the EEG, synthetic beats
%   sim_ppg      PPG heart signal: one region per channel, cardiac field 'ssp'
%                over [-0.6 0.6] s, PPG-derived respiration, other bands
%   sim_boot     sim_beat with a parametric bootstrap, under a global stream
%                whose Gaussian numbers are drawn by inversion (the rng of this
%                folder's stubs): the bootstrap and the transfer entropy shifts
%                can be matched number for number
%   sim_boot_zig the same with MATLAB's default stream (ziggurat): compared
%                statistically
% engine.mat: var_fit, var_order, var_ssgc, var_spectral on a fixed 4-variable
% series with gaps and an exogenous input.
% sample_*: brainbeats_process on sample_data/dataset.set (public), with the
% outputs of the heart pipeline: compared end to end with pop_run_coupling.
% pop_*: brainbeats_process on the simulated recording with its PPG as heart
% signal: beats at the upslopes shifted back by the default pulse arrival time
% (pop_ppg), at the onsets (pop_ppg_valleys), shifted by the delay measured on
% the ECG (pop_ppg_auto), not shifted (pop_ppg_off); PPG-derived respiration.
%
% Files that exist are skipped. Usage (EEGLAB on the path for the sample):
%   matlab -batch "eeglab; close; export_coupling_reference(outDir)"
%
% Copyright (C) - Cedric Cannard, 2026

if nargin < 2 || isempty(bbRoot)
    up = fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))));
    bbRoot = fullfile(up, 'BrainBeats');
    if ~exist(fullfile(bbRoot, 'functions', 'compute_comod.m'), 'file')
        bbRoot = fullfile(up, 'BrainBeats-bhi');            % the brain-heart branch
    end
end
maxNumCompThreads(1);
outDir = fullfile(outDir, 'coupling');
if ~exist(outDir, 'dir'), mkdir(outDir); end
p = strsplit(path, pathsep);
old = p(contains(p, 'BrainBeats', 'IgnoreCase', true) & ~startsWith(p, bbRoot));
if ~isempty(old), rmpath(old{:}); end
addpath(bbRoot, fullfile(bbRoot, 'functions'));
fprintf('compute_coupling from %s\n', which('compute_coupling'));

I = sim_input(outDir);
engine_case(outDir);
base = struct('grid', 'beat', 'fs_out', 2, 'bands', [1 4; 4 8; 8 13; 13 30], 'regions', 'auto', ...
    'cfa', 'evoked', 'resp', {{'channel'}}, 'vascular', {{}}, 'window', 120, 'maxlag', 5, 'nboot', 0, ...
    'nnull', 100, 'seglen', 'auto', 'heart', 'ecg', 'gaps', false, 'synthetic', []);
sim_case(outDir, 'sim_beat', I, base, false);
o = base; o.grid = 'uniform'; o.regions = {'front', {'Fz' 'C3'}; 'back', {'T7' 'Pz'}}; o.cfa = 'both';
o.resp = {'ecg'}; o.vascular = {'pat' 'pamp'}; o.window = 300; o.nnull = 60; o.seglen = 30; o.gaps = true;
o.synthetic = [40 41 200];
sim_case(outDir, 'sim_uniform', I, o, false);
o = base; o.heart = 'ppg'; o.regions = 'channels'; o.cfa = 'ssp'; o.resp = {'ppg'}; o.bands = [2 4; 8 12; 15 25];
o.window = 300; o.nnull = 40;
sim_case(outDir, 'sim_ppg', I, o, false);
o = base; o.window = 300; o.nboot = 30; o.nnull = 20;
sim_case(outDir, 'sim_boot', I, o, true);
o.nboot = 200;
sim_case(outDir, 'sim_boot_zig', I, o, false);

% The sample recording, end to end
if exist('pop_loadset', 'file')
    E = pop_loadset('filename', 'dataset.set', 'filepath', fullfile(bbRoot, 'sample_data'));
    args = {'analysis', 'coupling', 'heart_signal', 'ecg', 'heart_channels', {'ECG'}, 'clean_eeg', false, ...
        'vis_outputs', false, 'vis_cleaning', false, 'save', false};
    sample_case(outDir, 'sample_ecg', E, [args {'coupling_nboot', 0}], false);
    ppg = args; ppg{4} = 'ppg'; ppg{6} = {'PPG'};
    sample_case(outDir, 'sample_ppg', E, [ppg {'coupling_nboot', 0}], false);
    P = pop_input(I);
    ppg = [ppg {'coupling_nboot', 0, 'coupling_comod_nnull', 40}];
    sample_case(outDir, 'pop_ppg', P, ppg, false);
    sample_case(outDir, 'pop_ppg_valleys', P, [ppg {'ppg_detect_mode', 'valleys'}], false);
    sample_case(outDir, 'pop_ppg_auto', P, [ppg {'ppg_transit', 'auto'}], false);
    sample_case(outDir, 'pop_ppg_off', P, [ppg {'ppg_transit', 'off'}], false);
    sample_case(outDir, 'sample_ecg_boot', E, [args {'coupling_nboot', 100, 'coupling_comod_nnull', 200}], true);
else
    fprintf('No EEGLAB: sample cases skipped\n');
end
fprintf('export_coupling_reference done\n');
end

% ------------------------------------------------------------------ input
function I = sim_input(outDir)
f = fullfile(outDir, 'input_sim.mat');
if exist(f, 'file'), I = dequant(load(f)); return; end
rng(7);
fs = 100; n = 5*60*fs; t = (0:n-1)/fs;
sh = @(x, d) [x(1)*ones(1, round(d*fs)) x(1:end-round(d*fs))];
fr = min(max(0.25 + 0.03*bandnoise(n, fs, [0.002 0.03]), 0.17), 0.35);
resp = sin(2*pi*cumsum(fr)/fs) .* (1 + 0.2*bandnoise(n, fs, [0.002 0.03]));
lf = bandnoise(n, fs, [0.04 0.15]); hf = bandnoise(n, fs, [0.15 0.4]);
per = 0.85 + 0.03*sh(resp, 1) + 0.03*sh(lf, 3) + 0.015*sh(hf, 2) + 0.01*bandnoise(n, fs, [0.01 0.4]);
ph = cumsum(1./per)/fs; bt = interp1(ph, t, ceil(ph(1)):floor(ph(end)));
beats = round(bt*fs); beats = beats(beats >= fs & beats < n - fs);       % 0-based samples
X = 8*pinknoise(4, n);
X(1:2,:) = X(1:2,:) + 6*exp(0.5*lf) .* bandnoise(n, fs, [9 11]);       % alpha led by LF
X(3:4,:) = X(3:4,:) + 4*exp(0.4*sh(resp, 1.5)) .* bandnoise(n, fs, [5 7]);   % theta driven by respiration
X(2:3,:) = X(2:3,:) + 3*exp(0.5*sh(zscore(per), 2)) .* bandnoise(n, fs, [18 22]);   % beta following the heart
k = -10:40; cfa = 4*exp(-((k - 5)/3).^2) - 1.5*exp(-((k - 25)/8).^2);    % cardiac field
w = [1 0.6 -0.4 0.3]';
for b = beats, X(:, b+1+k) = X(:, b+1+k) + w*cfa; end
ecg = 0.03*randn(1, n);
qrs = [zeros(1, 4) -0.1 0.3 1 0.3 -0.35 -0.15 zeros(1, 3)];            % Q R S around the peak (7th sample)
for b = beats
    a = 1 + 0.15*resp(b+1);                     % R-S amplitude follows breathing
    ecg(b+1+(-6:6)) = ecg(b+1+(-6:6)) + a*qrs;
end
on = beats + round(0.22*fs) + round(2*randn(size(beats)));               % pulse onsets
ppg = 0.4*resp + 0.02*randn(1, n);              % baseline: intensity variation
kp = 0:59; pulse = (kp/12).^2 .* exp(-kp/12); pulse = pulse/max(pulse);
for j = 1:numel(on)
    if on(j) + 60 < n, ppg(on(j)+1+kp) = ppg(on(j)+1+kp) + (1 + 0.2*resp(on(j)+1))*pulse; end
end
sc = struct('eeg', 0.01, 'resp', 1e-4, 'ecg', 1e-4, 'ppg', 1e-4);
I = struct('fs', fs, 'eeg_i16', int16(round(X/sc.eeg)), 'resp_i16', int16(round(resp/sc.resp)), ...
    'ecg_i16', int16(round(ecg/sc.ecg)), 'ppg_i16', int16(round(ppg/sc.ppg)), 'scale', sc, ...
    'beats', beats, 'onsets', on, 'labels', {{'Fz' 'C3' 'T7' 'Pz'}}, 'theta', [0 -90 -90 180], ...
    'radius', [0.25 0.25 0.5 0.25]);
save(f, '-struct', 'I', '-v7');
I = dequant(I);
end

function I = dequant(I)
I.X = double(I.eeg_i16)*I.scale.eeg;
I.resp = double(I.resp_i16)*I.scale.resp;
I.ecg = double(I.ecg_i16)*I.scale.ecg;
I.ppg = double(I.ppg_i16)*I.scale.ppg;
I.chanlocs = struct('labels', I.labels, 'theta', num2cell(I.theta), 'radius', num2cell(I.radius));
end

function E = pop_input(I)
% The simulated recording as an EEGLAB dataset: EEG, ECG and PPG (single, as EEGLAB)
E = eeg_emptyset;
E.setname = 'sim'; E.srate = I.fs;
E.data = single([I.X; I.ecg; I.ppg]);
[E.nbchan, E.pnts] = size(E.data); E.trials = 1;
E.xmin = 0; E.xmax = (E.pnts - 1)/E.srate;
E.chanlocs = convertlocs(I.chanlocs, 'topo2all');
E.chanlocs(end+1).labels = 'ECG'; E.chanlocs(end+1).labels = 'PPG';
E = eeg_checkset(E);
end

% ------------------------------------------------------------------ cases
function sim_case(outDir, name, I, o, inversion)
f = fullfile(outDir, [name '.mat']);
if exist(f, 'file'), return; end
fprintf('%s\n', name); tic
fs = I.fs; X = I.X;
if o.gaps
    X(:, 100*fs + (1:50)) = NaN;                % 0.5 s, bridged
    X(:, 200*fs + (1:3*fs)) = NaN;              % 3 s, a separate run
end
Rpeaks = I.beats + 1;
if strcmp(o.heart, 'ppg')                       % the pulses are the heartbeats
    Rpeaks = I.onsets(I.onsets < size(X, 2) - fs) + 1;
end
NN_t = (Rpeaks(2:end) - 1)/fs; NN = diff(Rpeaks)/fs;
synthetic = false(size(NN)); synthetic(o.synthetic) = true;
if strcmp(o.heart, 'ppg')
    ppg = struct('onsets', Rpeaks, 'raw', I.ppg, 'sig', I.ppg, 'window', [-0.02 0.05]);
    cfaWin = [-0.6 0.6];
else
    ppg = struct('onsets', I.onsets + 1, 'raw', I.ppg, 'sig', I.ppg, 'window', [0.04 0.5]);
    cfaWin = [-0.3 0.7];
end
if ~any(strcmp(o.resp, 'ppg')) && isempty(o.vascular), ppg = []; end
resp = struct('source', {}, 'signal', {}, 't', {}, 'amp', {});
for k = 1:numel(o.resp)
    switch o.resp{k}
        case 'channel'
            resp(end+1) = struct('source', 'channel', 'signal', I.resp, 't', [], 'amp', []); %#ok<AGROW>
        case 'ecg'
            sig = I.ecg; w = round(0.06*fs);
            amp = arrayfun(@(b) sig(b) - min(sig(b:min(b+w, numel(sig)))), Rpeaks);
            resp(end+1) = struct('source', 'ecg', 'signal', [], 't', (Rpeaks-1)/fs, 'amp', amp); %#ok<AGROW>
        case 'ppg'
            resp(end+1) = struct('source', 'ppg_riiv', 'signal', [], 't', [], 'amp', []); %#ok<AGROW>
            resp(end+1) = struct('source', 'ppg_riav', 'signal', [], 't', [], 'amp', []); %#ok<AGROW>
    end
end
sopt = struct('grid', o.grid, 'fs_out', o.fs_out, 'bands', o.bands, 'band_names', {band_labels(o.bands)}, ...
    'regions', {o.regions}, 'cfa', o.cfa, 'cfa_window', cfaWin, 'ppg', ppg, 'vascular', {o.vascular});
[S, Xc] = get_coupling_series(X, fs, I.chanlocs, Rpeaks, NN_t, NN, resp, sopt);
copt = struct('window', o.window, 'maxlag', o.maxlag, 'nboot', o.nboot);
if inversion
    stubs = inversion_rng();
    addpath(stubs);
    c = onCleanup(@() rmpath(stubs));
end
out = compute_coupling(S, copt);
if inversion, clear c; end
cr = struct;
if any(strcmp(o.resp, 'channel'))
    cr.signal = I.resp;
elseif ~isempty(S.resp)
    cr.series = S.resp; cr.t = S.t; cr.names = strsplit(S.resp_source, '+');
end
mopt = struct('regions', S.regions, 'bands', o.bands, 'band_names', {S.band_names}, 'nnull', o.nnull, ...
    'seglen', o.seglen, 'synthetic', synthetic);
if strcmp(o.heart, 'ecg'), mopt.ecg = I.ecg; end
out.comod = compute_comod(Xc, fs, NN_t, NN, cr, mopt);
out.comod.chanlocs = I.chanlocs;
out.warnings = [out.warnings out.comod.warnings];
[L, chk, ~, Rr] = coupling_links(out, S);
lines = report_coupling(out, S, false);
R = struct('opts', o, 'sopt', rmfield(sopt, 'ppg'), 'copt', copt, 'mopt', rmfield(mopt, intersect(fieldnames(mopt), {'regions' 'ecg'})), ...
    'S', S, 'coupling', clean(out), 'links', L, 'checks', {chk}, 'resp_links', Rr, 'report', {lines}, ...
    'inversion', inversion, 'seconds', toc);
save(f, '-struct', 'R', '-v7');
close all
end

function sample_case(outDir, name, E, args, inversion)
f = fullfile(outDir, [name '.mat']);
if exist(f, 'file'), return; end
fprintf('%s\n', name); tic
if inversion
    stubs = inversion_rng();
    addpath(stubs);
    c = onCleanup(@() rmpath(stubs));
end
E = brainbeats_process(E, args{:});
if inversion, clear c; end
C = E.brainbeats.coupling;
[L, chk, ~, Rr] = coupling_links(C, C.series);
if isfield(C, 'comod'), C.comod = rmfield(C.comod, 'chanlocs'); end
R = struct('args', {args}, 'coupling', clean(C), 'preprocessings', E.brainbeats.preprocessings, ...
    'links', L, 'checks', {chk}, 'resp_links', Rr, 'inversion', inversion, 'seconds', toc);
save(f, '-struct', 'R', '-v7');
close all
end

function engine_case(outDir)
f = fullfile(outDir, 'engine.mat');
if exist(f, 'file'), return; end
rng(3);
A1 = [0.5 0 0.3 0; 0.2 0.4 0 0; 0 0 1.4 0; 0 0.25 0 0.6]; A2 = zeros(4); A2(3,3) = -0.81; A2(2,1) = 0.3;
X = var_sim([A1 A2], eye(4) + 0.2, 3000, 1, 500);
U = randn(1, 3000);
X(2,:) = X(2,:) + 0.5*[0 U(1:end-1)];
X(:, 700:720) = NaN; X(3, 1500) = NaN; U(2200:2203) = NaN;
R = struct('X', X, 'U', U);
[R.pB, R.pA, R.crit] = var_order(X, 6);
[R.pBu, R.pAu, R.critu] = var_order(X, 6, U, 8, 30);
[R.A, R.V, R.info] = var_fit(X, 2);
[R.Au, R.Vu, R.infou] = var_fit(X, R.critu.P, [], U, R.critu.qx);
[R.F, R.f, R.chk] = var_ssgc(R.A, R.V, 2, 1, [3 4], 64);
[R.Fp, R.fp] = var_ssgc(R.A, R.V, 2, 1, [], 64);
[R.Fm, R.fm] = var_ssgc(R.A, R.V, [2 4], [1 3], [], 64);
R.sp = var_spectral(R.Au, R.Vu, 64);
save(f, '-struct', 'R', '-v7');
end

% ------------------------------------------------------------------ helpers
function d = inversion_rng()
% rng whose streams draw their Gaussian numbers by inversion (one uniform each)
d = fullfile(tempdir, 'bb_parity_rng_inversion');
if ~exist(d, 'dir'), mkdir(d); end
fid = fopen(fullfile(d, 'rng.m'), 'w');
fprintf(fid, '%s\n', ...
    'function out = rng(arg, varargin)', ...
    'g = RandStream.getGlobalStream;', ...
    'if nargout || nargin == 0, out = struct(''Type'', g.Type, ''Seed'', g.Seed, ''State'', g.State); end', ...
    'if nargin == 0, return; end', ...
    'if isstruct(arg)', ...
    '    g.State = arg.State;', ...
    'else', ...
    '    if ischar(arg) || isstring(arg), if strcmpi(arg, ''default''), arg = 0; else, error(''rng stub: %s'', arg); end; end', ...
    '    RandStream.setGlobalStream(RandStream(''mt19937ar'', ''Seed'', arg, ''NormalTransform'', ''Inversion''));', ...
    'end', ...
    'end');
fclose(fid);
rehash path
end

function s = clean(s)
% Tables as structs of columns, for scipy
for fn = fieldnames(s)'
    v = s.(fn{1});
    if istable(v)
        s.(fn{1}) = table2struct(v, 'ToScalar', true);
    elseif isstruct(v) && isscalar(v)
        s.(fn{1}) = clean(v);
    end
end
end

function names = band_labels(bands)
% as in brainbeats_process
std5 = {[1 4] 'delta'; [4 8] 'theta'; [8 13] 'alpha'; [13 30] 'beta'; [30 40] 'gamma'};
names = cell(1, size(bands,1));
for b = 1:size(bands,1)
    hit = find(cellfun(@(x) isequal(x, bands(b,:)), std5(:,1)), 1);
    if isempty(hit), names{b} = sprintf('%g-%gHz', bands(b,1), bands(b,2)); else, names{b} = std5{hit,2}; end
end
end

function x = bandnoise(n, fs, band)
F = fft(randn(1, n)); f = (0:n-1)*fs/n; f = min(f, fs - f);
F(f < band(1) | f > band(2)) = 0;
x = real(ifft(F)); x = x / std(x);
end

function X = pinknoise(m, n)
F = fft(randn(n, m)); f = (0:n-1)'/n; f = max(min(f, 1 - f), 1/n);
X = real(ifft(F ./ sqrt(f)))'; X = X ./ std(X, 0, 2);
end
