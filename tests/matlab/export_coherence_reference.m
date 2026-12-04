function export_coherence_reference(refRoot, bbRoot)
% EXPORT_COHERENCE_REFERENCE - MATLAB get_hrv_coherence outputs for the
% Python parity tests: on the clean NN series (adaptive rule) of every
% reference case of export_heart_reference (sample, ds003838, mitdb), with
% clean_rr's synthetic intervals, and on synthetic series (pure rhythm,
% noise, 64.5 s, 60 s, a 15-s gap left as is or filled by clean_rr, rhythms
% just outside 0.04-0.26 Hz, a NaN interval, constant NN).
% Writes refRoot/coherence/<case>.mat with NN, NN_t, syn and coh
% (resumable: existing files are skipped).
%
% Usage:
%   export_coherence_reference(refRoot, bbRoot)
%   refRoot - folder holding sample/, ds003838/, mitdb/ of export_heart_reference
%   bbRoot  - BrainBeats (MATLAB) repository

addpath(fullfile(bbRoot, 'functions'));
outDir = fullfile(refRoot, 'coherence');
if ~exist(outDir, 'dir'), mkdir(outDir); end
warning('off', 'all');

for part = {'sample' 'ds003838' 'mitdb'}
    d = dir(fullfile(refRoot, part{1}, '*.mat'));
    for k = 1:numel(d)
        f = fullfile(outDir, d(k).name);
        if exist(f, 'file'), continue; end
        c = load(fullfile(d(k).folder, d(k).name), 'clean_adaptive');
        if ~isfield(c, 'clean_adaptive') || numel(c.clean_adaptive.nn) < 2, continue; end
        NN = c.clean_adaptive.nn;  NN_t = c.clean_adaptive.nn_t;
        syn = logical(c.clean_adaptive.idx_interp);
        coh = get_hrv_coherence(NN, NN_t, syn);
        save(f, 'NN', 'NN_t', 'syn', 'coh', '-v7');
    end
end

% synthetic series (fixed seeds)
% last column: 0 as is, 1 15-s gap, 2 15-s gap filled by clean_rr (with its
% synthetic flags), 3 one NaN interval, 4 the last interval NaN, 5 constant
cases = {'syn_pure', 300, [0.1 0.05], 0, 0;
         'syn_noise', 300, [0.1 0.02], 0.02, 0;
         'syn_64p5s', 64.5 + 60/70, [0.08 0.03], 0.01, 0;
         'syn_60s', 60, [0.1 0.03], 0.01, 0;
         'syn_gap', 300, [0.1 0.03], 0.01, 1;
         'syn_filled', 300, [0.1 0.03], 0.01, 2;
         'syn_edge003', 300, [0.03 0.04], 0.005, 0;
         'syn_edge027', 300, [0.27 0.04], 0.005, 0;
         'syn_edge0045', 300, [0.045 0.04], 0.005, 0;
         'syn_nan', 300, [0.1 0.03], 0.01, 3;
         'syn_nanlast', 300, [0.1 0.03], 0.01, 4;
         'syn_const', 300, [0.1 0], 0, 5};
for s = 1:size(cases, 1)
    f = fullfile(outDir, [cases{s,1} '.mat']);
    if exist(f, 'file'), continue; end
    rng(s)
    [NN, NN_t] = nn_series(70, cases{s,2}, cases{s,3}, cases{s,4});
    syn = false(size(NN));
    switch cases{s,5}
        case 1
            keep = ~(NN_t > 150 & NN_t <= 165);
            NN = NN(keep);  NN_t = NN_t(keep);  syn = syn(keep);
        case 2
            gap = NN_t > 150 & NN_t <= 165;
            k = find(gap);
            rr = NN;  rr(k(end) + 1) = NN_t(k(end) + 1) - NN_t(k(1) - 1);
            rr(gap) = [];  rr_t = NN_t(~gap);
            [~, NN, NN_t, ~, ~, syn] = evalc('clean_rr(rr_t, rr, ones(size(rr)), round(rr_t*250) + 1)');
        case 3
            NN(100) = NaN;
        case 4
            NN(end) = NaN;
        case 5
            NN(:) = 0.8;  NN_t = 0.8*(1:numel(NN))';
    end
    coh = get_hrv_coherence(NN, NN_t, syn);
    save(f, 'NN', 'NN_t', 'syn', 'coh', '-v7');
end
fprintf('export_coherence_reference: done\n');
end

function [NN, t] = nn_series(bpm, dur, rhythms, noiseSD)
tb = 0; NN = zeros(ceil(dur*bpm/60*1.5), 1); n = 0;
while tb < dur
    n = n + 1;
    NN(n) = 60/bpm + sum(rhythms(:,2) .* sin(2*pi*rhythms(:,1)*tb)) + noiseSD*randn;
    tb = tb + NN(n);
end
NN = NN(1:n);
t = cumsum(NN);
end
