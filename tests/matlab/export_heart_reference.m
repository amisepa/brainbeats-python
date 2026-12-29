function export_heart_reference(part, outDir, bbRoot)
% EXPORT_HEART_REFERENCE - MATLAB reference outputs of the BrainBeats heart
% pipeline, for the Python parity tests (python/tests/test_heart_parity.py).
%
% For each case (one ECG or PPG signal and its options) it runs, with the
% MATLAB functions of the BrainBeats checkout bbRoot (main, not this
% branch's older copies): GET_RR; CLEAN_RR with each ectopic rule on those
% beats; RR_ALTERNATION; GET_SQI_ECG or GET_SQI_PPG; RPEAK_QA (ECG); and
% GET_HRV_FEATURES on the default NN series with each spectrum option. One
% .mat file per case (resumable: existing files are skipped).
%
% Usage (EEGLAB on the path, e.g. matlab -batch "eeglab nogui; ..."):
%   export_heart_reference('sample', outDir)   % sample data + synthetic (~2 min)
%   export_heart_reference('ds003838', outDir) % ds003838 ECG and PPG
%   export_heart_reference('mitdb', outDir)    % MIT-BIH Arrhythmia, MLII
%   export_heart_reference('e2e', outDir)      % brainbeats_process heart block + HRV
%
% Inputs are stored as they were passed (single when that is exact), sample
% indices 1-based. Errors are stored too (field err), e.g. for recordings
% shorter than the filters.
%
% Copyright (C) - Cedric Cannard, 2026

if nargin < 3 || isempty(bbRoot)
    bbRoot = fullfile(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath'))))), 'BrainBeats');   % next to this repository
end
if ~exist(outDir, 'dir'), mkdir(outDir); end
dataRoot = fileparts(bbRoot);   % the folder holding BrainBeats

% Paths: EEGLAB first, then bbRoot's functions above any other BrainBeats copy
if ~exist('pop_loadset', 'file'), eeglab; close; end
p = strsplit(path, pathsep);
old = p(contains(p, 'BrainBeats', 'IgnoreCase', true) & ~startsWith(p, bbRoot));
if ~isempty(old), rmpath(old{:}); end
addpath(bbRoot, fullfile(bbRoot, 'functions'));
fprintf('get_RR from %s\n', which('get_RR'));
stubs = fullfile(tempdir, 'bb_parity_stubs');
if ~exist(stubs, 'dir'), mkdir(stubs); end
fid = fopen(fullfile(stubs, 'progressbar.m'), 'w');
fprintf(fid, 'function progressbar(varargin)\nend\n');
fclose(fid);
addpath(stubs);   % get_sqi_ppg's progress bar draws a figure

switch part
    case 'sample'
        E = pop_loadset('filename', 'dataset.set', 'filepath', fullfile(bbRoot, 'sample_data'));
        ecg = double(E.data(strcmpi({E.chanlocs.labels}, 'ECG'), :));
        ppg = double(E.data(strcmpi({E.chanlocs.labels}, 'PPG'), :));
        fs = E.srate;
        run_case(outDir, 'sample_ecg', 'ecg', ecg, fs, struct());
        run_case(outDir, 'sample_ppg', 'ppg', ppg, fs, struct());
        run_case(outDir, 'sample_ecg_inverted', 'ecg', -ecg, fs, struct());
        run_case(outDir, 'sample_ppg_inverted', 'ppg', -ppg, fs, struct());
        run_case(outDir, 'sample_ecg_polneg', 'ecg', ecg, fs, struct('ecg_polarity', -1));
        run_case(outDir, 'sample_ecg_adaptive', 'ecg', ecg, fs, struct('ecg_adaptive_pol', true));
        run_case(outDir, 'sample_ecg_noflip', 'ecg', -ecg, fs, struct('ecg_flip_signal', false));
        run_case(outDir, 'sample_ecg_nosearchback', 'ecg', ecg, fs, struct('ecg_searchback', false, 'ecg_peakthresh', 0.5));
        run_case(outDir, 'sample_ppg_peaks', 'ppg', ppg, fs, struct('ppg_detect_mode', 'peaks'));
        run_case(outDir, 'sample_ppg_upslope', 'ppg', ppg, fs, struct('ppg_detect_mode', 'upslope'));
        run_case(outDir, 'sample_ppg_upslope_inverted', 'ppg', -ppg, fs, struct('ppg_detect_mode', 'upslope'));
        [pp, qq] = rat(128/fs);
        run_case(outDir, 'sample_ppg_upslope_128Hz', 'ppg', resample(ppg - mean(ppg), pp, qq) + mean(ppg), 128, struct('ppg_detect_mode', 'upslope'));
        for m = {'mad' 'std' 'trimmean'}
            run_case(outDir, ['sample_ppg_' m{1}], 'ppg', ppg, fs, struct('ppg_height_method', m{1}));
        end
        run_case(outDir, 'sample_ppg_polforced', 'ppg', ppg, fs, struct('ppg_polarity', 1));
        x = ecg;  x(5001:5040) = NaN;
        run_case(outDir, 'sample_ecg_nan', 'ecg', x, fs, struct());
        % non-finite samples at the ends (nearest finite value), with the
        % band-pass off, and in a PPG
        x = ecg;  x(1:400) = NaN;  x(end-19:end) = Inf;
        run_case(outDir, 'sample_ecg_nan_ends', 'ecg', x, fs, struct());
        x = ecg;  x(5001:5040) = NaN;
        run_case(outDir, 'sample_ecg_nan_nobandpass', 'ecg', x, fs, struct('ecg_bandpass', false));
        x = ppg;  x(1:100) = NaN;  x(5001:5300) = NaN;
        run_case(outDir, 'sample_ppg_nan', 'ppg', x, fs, struct());
        run_case(outDir, 'sample_ecg_3p5s', 'ecg', ecg(1:round(3.5*fs)), fs, struct());
        run_case(outDir, 'sample_ecg_2s', 'ecg', ecg(1:2*fs), fs, struct());          % too short
        run_case(outDir, 'sample_ppg_11s', 'ppg', ppg(1:11*fs), fs, struct());        % too short
        run_case(outDir, 'sample_ppg_20s', 'ppg', ppg(1:20*fs), fs, struct());
        % other sampling rates (mean removed first: resample pads with zeros)
        for fsNew = [128 500]
            [pp, qq] = rat(fsNew/fs);
            run_case(outDir, sprintf('sample_ecg_%dHz', fsNew), 'ecg', resample(ecg - mean(ecg), pp, qq) + mean(ecg), fsNew, struct());
            run_case(outDir, sprintf('sample_ppg_%dHz', fsNew), 'ppg', resample(ppg - mean(ppg), pp, qq) + mean(ppg), fsNew, struct());
        end
        E = pop_loadset('filename', 'sub-047_rest.set', 'filepath', fullfile(bbRoot, 'sample_data'));
        c = find(strcmpi({E.chanlocs.labels}, 'ECG'), 1);
        run_case(outDir, 'sub047_ecg', 'ecg', double(E.data(c, :)), E.srate, struct());
        c = find(strcmpi({E.chanlocs.labels}, 'PPG'), 1);
        if ~isempty(c)
            run_case(outDir, 'sub047_ppg', 'ppg', double(E.data(c, :)), E.srate, struct());
            run_case(outDir, 'sub047_ppg_upslope', 'ppg', double(E.data(c, :)), E.srate, struct('ppg_detect_mode', 'upslope'));
        end

    case 'ds003838'
        d = dir(fullfile(dataRoot, 'ds003838', 'sub-*'));
        for k = 1:numel(d)
            f = fullfile(d(k).folder, d(k).name, 'ecg', [d(k).name '_task-rest_ecg.set']);
            if ~exist(f, 'file'), continue; end
            E = [];
            for kind = {'ecg' 'ppg'}
                name = sprintf('ds_%s_%s', strrep(d(k).name, '-', ''), kind{1});
                if exist(fullfile(outDir, [name '.mat']), 'file'), continue; end
                if isempty(E), [~, E] = evalc('pop_loadset(f)'); end
                c = find(strcmpi({E.chanlocs.labels}, kind{1}), 1);
                if isempty(c), continue; end
                x = double(E.data(c, :));
                run_case(outDir, name, kind{1}, x(isfinite(x)), E.srate, struct());
            end
        end

    case 'e2e'
        % brainbeats_process heart block + HRV features (features mode, EEG
        % off) on the sample data: ECG, PPG, and two ECG channels (the
        % second with a 30-s flat stretch) to test the channel choice
        L = pop_loadset('filename', 'dataset.set', 'filepath', fullfile(bbRoot, 'sample_data'));
        common = {'analysis','features','eeg','off','hrv_features',{'time' 'frequency' 'nonlinear'}, ...
            'vis_cleaning',false,'vis_outputs',false,'save',false};
        run_e2e(outDir, 'e2e_ecg', pop_select(L,'channel',{'ECG'}), [{'heart_signal','ecg','heart_channels',{'ECG'}} common]);
        run_e2e(outDir, 'e2e_ppg', pop_select(L,'channel',{'PPG'}), [{'heart_signal','ppg','heart_channels',{'PPG'}} common]);
        run_e2e(outDir, 'e2e_ppg_valleys', pop_select(L,'channel',{'PPG'}), ...
            [{'heart_signal','ppg','heart_channels',{'PPG'},'ppg_detect_mode','valleys'} common]);
        run_e2e(outDir, 'e2e_ecg_ratio', pop_select(L,'channel',{'ECG'}), ...
            [{'heart_signal','ecg','heart_channels',{'ECG'},'ectopic_rule','ratio'} common]);
        E2 = pop_select(L,'channel',{'ECG'});
        E2.data(2,:) = E2.data(1,:);
        i0 = round(60*E2.srate);  E2.data(2, i0:i0+round(30*E2.srate)) = E2.data(2, i0);
        E2.chanlocs(2) = E2.chanlocs(1);  E2.chanlocs(2).labels = 'ECG2';
        E2.nbchan = 2;  E2 = eeg_checkset(E2);
        run_e2e(outDir, 'e2e_ecg2ch', E2, [{'heart_signal','ecg','heart_channels',{'ECG2','ECG'}} common]);

    case 'mitdb'
        mit = fullfile(dataRoot, 'data', 'mitdb', 'mit-bih-arrhythmia-database-1.0.0');
        recs = strsplit(strtrim(fileread(fullfile(mit, 'RECORDS'))));
        for k = 1:numel(recs)
            [x, fs0] = read_mlii(fullfile(mit, recs{k}));
            run_case(outDir, ['mit_' recs{k}], 'ecg', x, fs0, struct());
        end
    otherwise
        error('part must be ''sample'', ''ds003838'' or ''mitdb''');
end
fprintf('export_heart_reference %s: done\n', part);
end

function run_case(outDir, name, kind, x, fs, opts)
f = fullfile(outDir, [name '.mat']);
if exist(f, 'file'), fprintf('%s: exists, skipped\n', name); return; end
fprintf('\n===== %s =====\n', name);
x = x(:)';
times = (0:numel(x)-1) / fs * 1000;   % ms, as EEG.times
params = opts;  params.fs = fs;  params.heart_signal = kind;
R = struct('name', name, 'kind', kind, 'fs', fs, 'opts', opts, 'err', '');
if isequal(double(single(x)), x), R.x = single(x); else, R.x = x; end

try
    [RR, RR_t, peaks, sig, sig_t, polarity, HR] = get_RR(x, times, params);
catch ME
    R.err = ME.message;  R.err_id = ME.identifier;
    fprintf('get_RR error: %s\n', ME.message);
    save(f, '-struct', 'R', '-v7');
    return
end
R.RR = RR(:);  R.RR_t = RR_t(:);  R.peaks = peaks(:);  R.sig = sig(:);
R.polarity = polarity;  R.HR = HR(:);
if numel(peaks) < 3
    save(f, '-struct', 'R', '-v7');
    return
end
sig = sig(:)';  sig_t = sig_t(:)';

% RR cleaning, each ectopic rule
rules = {'adaptive' 'ratio' 'none'};
for r = 1:numel(rules)
    [nn, nn_t, np, ib, ii] = clean_rr(RR_t, RR, sig(peaks), peaks, 'interpolate_missing', true, ...
        'ecg_signal', sig, 'sig_t', sig_t, 'fs', fs, 'ectopic_rule', rules{r});
    R.(['clean_' rules{r}]) = struct('nn', nn(:), 'nn_t', nn_t(:), 'npeaks', np(:), ...
        'idx_bad', double(ib(:)), 'idx_interp', double(ii(:)));
end
% amplitude check off, and no signal (synthetic beats NaN)
[nn, nn_t, np, ib, ii] = clean_rr(RR_t, RR, [], peaks);
R.clean_nosig = struct('nn', nn(:), 'nn_t', nn_t(:), 'npeaks', np(:), 'idx_bad', double(ib(:)), 'idx_interp', double(ii(:)));
NN = R.clean_adaptive.nn;  NN_t = R.clean_adaptive.nn_t;
R.rr_alternation = rr_alternation(NN);

% Signal quality
try
    if strcmp(kind, 'ecg')
        [sqi, t_sqi] = get_sqi_ecg(peaks, x, fs);
        R.sqi = struct('sqi', sqi(:), 't_sqi', t_sqi(:));
        R.rpeak_qa = rpeak_qa(sig, peaks, fs);
    else
        [sqi, sqi_mu, annot] = get_sqi_ppg(peaks, sig(:), fs);
        R.sqi = struct('sqi', sqi(:), 'sqi_mu', sqi_mu(:), 'annot', [annot{:}]);
    end
catch ME
    R.sqi_err = ME.message;
    fprintf('SQI error: %s\n', ME.message);
end

% HRV features on the default NN series, each spectrum option
specs = {'LombScargle' 'LombScargle_norm' 'welch' 'fft'};
for s = 1:numel(specs)
    for nrm = [false true]
        hp = struct('hrv_time', s == 1 && ~nrm, 'hrv_frequency', true, ...
            'hrv_nonlinear', s == 1 && ~nrm, 'hrv_spec', specs{s}, 'hrv_norm', nrm);
        fld = sprintf('hrv_%s%s', specs{s}, repmat('_hrvnorm', 1, nrm));   % not '_norm': LombScargle + hrv_norm would collide with LombScargle_norm
        try
            [H, hp] = get_hrv_features(NN, NN_t, hp);
            R.(fld) = H;  R.([fld '_params']) = hp;
        catch ME
            R.([fld '_err']) = ME.message;
            fprintf('%s error: %s\n', fld, ME.message);
        end
    end
end
save(f, '-struct', 'R', '-v7');
end

function run_e2e(outDir, name, E, args)
f = fullfile(outDir, [name '.mat']);
if exist(f, 'file'), fprintf('%s: exists, skipped\n', name); return; end
fprintf('\n===== %s =====\n', name);
R = struct('name', name, 'fs', E.srate, 'data', double(E.data), ...
    'labels', {{E.chanlocs.labels}}, 'args', {args});
[E, ~] = brainbeats_process(E, args{:});
R.pre = E.brainbeats.preprocessings;
R.hrv = E.brainbeats.features.HRV;
P = E.brainbeats.parameters;
R.params = rmfield(P, intersect(fieldnames(P), {'chanlocs'}));
save(f, '-struct', 'R', '-v7');
end

function [x, fs] = read_mlii(base)
% MLII lead (or the first signal) of a MIT-BIH record, format 212, in mV
% (as tests/validate_subsample_rr.m)
h = strsplit(strtrim(fileread([base '.hea'])), newline);
h0 = sscanf(h{1}, '%*s %d %f %d');
nsig = h0(1);  fs = h0(2);
lines = strtrim(h(2:nsig+1));
c = find(endsWith(lines, 'MLII'), 1);
if isempty(c), c = 1; end
f = strsplit(lines{c});
gain = str2double(regexp(f{3}, '^[\d.]+', 'match', 'once'));  zero = str2double(f{5});
fid = fopen([base '.dat'], 'r');
B = fread(fid, [3 inf], 'uint8=>double');
fclose(fid);
s = [B(1,:) + 256*mod(B(2,:), 16); B(3,:) + 256*floor(B(2,:) / 16)];
s(s > 2047) = s(s > 2047) - 4096;
x = (s(c,:) - zero) / gain;
end
