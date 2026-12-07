"""Real-time heart pipeline: heartbeats from a streamed ECG (or R-R intervals),
NN intervals and heart rhythm coherence, one chunk of samples at a time.

    hs = HeartStream(fs=130)                 # Polar H10 ECG; HeartStream(kind='rr') for its R-R
    for x, t in chunks:                      # samples and their timestamps (LSL clock), as received
        up = hs.push(x, t)
        up.beats                             # new R-peak times (s, on the timestamps' clock)
        up.coherence                         # new coherence windows (every 5 s, last 64 s)

Plain NumPy and SciPy, every step causal with a fixed look-ahead, and no
MATLAB emulation: this is the version to port to another language. The batch
functions (analyze_heart, get_hrv_coherence) stay the reference for offline
analysis; tests/test_stream.py and tests/validate_stream.py measure how close
this one is to them.

Beats (QRSDetector), as get_RR's Pan-Tompkins but causal:
  - 3-Hz Butterworth high-pass (second-order sections) and get_RR's 35-Hz FIR
    low-pass, causal, their state carried from chunk to chunk; first
    difference squared, 150-ms Hann integration;
  - threshold 0.35 x the 98th percentile of that energy over the last 90 s
    (the first second after a start left out), updated at fixed samples (3 s
    after the start, then every second), so the beats do not depend on how
    the samples are chunked; the first 3 s are scanned once the first
    threshold exists;
  - each run of energy above the threshold is a QRS (longer than 2 s: noise);
    of two closer than 250 ms, the one with the larger band-passed deflection
    is kept;
  - search-back: a gap between QRSs longer than 1.5 x their median is
    searched again at half the threshold;
  - each QRS is then located without phase shift, on a stand-in for get_RR's
    zero-phase band-pass: the 35-Hz low-pass applied forward and backward
    (5 x fs/35 samples of look-ahead, ~145 ms) minus its centered 250-ms
    moving average (125 ms more); polarity by get_RR's vote, sign(max - |min|)
    over the QRS, summed over the QRSs so far (or given); the R peak is the
    extremum over the QRS, then within +/- 15 ms, located between samples by
    the parabola through its neighbors.
  A beat is reported once no later QRS can replace it and its look-ahead has
  arrived: 0.40 s after its R peak, plus the wait for the chunk that brings
  that sample (ds003838 sub-034, after the 3-s warm-up: median 0.45 s with
  100-ms chunks; 0.66 s, 95th percentile 0.92 s, with a Polar H10's 73-sample
  frames at 130 Hz). Beat times are interpolated between the
  given timestamps, never rebuilt from the nominal rate. A jump in the
  timestamps (more than 5 samples or 50 ms) or non-finite samples: the filters
  restart after it, and the beats it hid come back as a gap in the NN
  intervals.

NN intervals (NNCleaner), clean_rr's rules on the beats so far:
  - beats more than 15 MAD (median absolute deviation) from the median R-peak
    amplitude of the last 60 beats are removed, and intervals shorter than
    max(median - 10 MAD, 0.3 s) of the last 60, with the interval added to the
    next one; the MADs are at least 1% of the median amplitude and 5 ms (with
    clean_rr's formula, a constant series has a MAD of 0, and every interval
    below the median goes);
  - ectopic beats by the 'ratio' rule (a short-long pair, 20% from the local
    median), so one beat of delay; clean_rr's default ('adaptive', Lipponen &
    Tarvainen) scales its thresholds over the 91 beats around each one;
  - gaps (> 1.5 x the local median) are split by round(gap / local median) - 1
    synthetic beats. The local median is that of the intervals (gaps
    included, before they are split) of the previous 15 s, where clean_rr
    centers its 15 s on the interval; no decision before 3 intervals.

Coherence (CoherenceTracker), as get_hrv_coherence, window by window: 64-s
windows every 5 s from the first NN interval, the NN series resampled at 2 Hz,
detrended, Hann-tapered, 1024-point FFT; peak = highest local maximum in
0.04-0.26 Hz, integrated over 0.0625 Hz (never below 0.04 Hz); windows with
less than 85% of real intervals left out (NaN). A window is reported when the
NN intervals reach its end: ~1-2 s after it.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy import signal as sg

__all__ = ['HeartStream', 'QRSDetector', 'NNCleaner', 'CoherenceTracker',
           'StreamUpdate', 'CoherenceWindow']


# ------------------------------------------------------------------ buffers
class _Buf:
    """Growing 1-D buffer addressed by absolute sample index, trimmed at the front."""

    def __init__(self, cap=4096):
        self.a = np.empty(cap)
        self.i0 = 0          # absolute index of a[0]
        self.n = 0

    @property
    def end(self):
        return self.i0 + self.n

    def append(self, x):
        m = len(x)
        if self.n + m > self.a.size:
            new = np.empty(max(2 * self.a.size, self.n + m))
            new[:self.n] = self.a[:self.n]
            self.a = new
        self.a[self.n:self.n + m] = x
        self.n += m

    def view(self, i, j):
        """Samples [i, j) (absolute indices, clipped to what is kept)."""
        i = max(i, self.i0)
        j = min(j, self.end)
        return self.a[i - self.i0:max(i, j) - self.i0]

    def drop_before(self, i):
        k = min(i - self.i0, self.n)
        if k > 0 and k >= self.n // 2:          # amortized: move only when half is dead
            self.a[:self.n - k] = self.a[k:self.n]
            self.n -= k
            self.i0 += k


# ------------------------------------------------------------------- beats
@dataclass
class _Cand:
    p: int            # extremum of the band-passed QRS, in raw-signal samples
    amp: float        # its |amplitude|
    pol: float        # polarity used
    r0: int           # the QRS in raw-signal samples [r0, r1]
    r1: int
    dropped: bool = False
    emitted: bool = False


class QRSDetector:
    """Causal Pan-Tompkins R-peak detector (see the module docstring).

    push(x, t=None) -> (times, amplitudes): the R peaks confirmed by this
    chunk. x: samples (any unit); t: their timestamps (s), or None for
    sample count / fs from 0.
    """

    def __init__(self, fs, *, band=(3.0, 35.0), peak_thresh=0.35, search_back=True,
                 ref_period=0.25, polarity=None, warmup=3.0, thresh_window=90.0,
                 gap_tolerance=None, max_qrs=2.0):
        self.fs = fs = float(fs)
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError('QRSDetector: fs must be a positive sampling rate (Hz).')
        lo, hi = float(band[0]), min(float(band[1]), 0.45 * fs)
        # band-pass: Butterworth high-pass (second-order sections), then get_RR's
        # fir1 low-pass (>= 50 dB at 50 and 60 Hz; a Butterworth low-pass of
        # this order let the mains through)
        self.sos = sg.butter(2, lo, btype='highpass', fs=fs, output='sos')
        self._zi_unit = sg.sosfilt_zi(self.sos)
        m = 5 * int(np.floor(fs / hi + 0.5))
        self.b_lp = sg.firwin(m + 1, hi, window='hamming', fs=fs)
        self._zi_lp_unit = sg.lfilter_zi(self.b_lp, 1.0)
        nint = max(1, int(np.floor(0.150 * fs + 0.5)))
        w = sg.windows.hann(nint, sym=True)
        self.w_int = w / w.sum()
        self.d_int = (nint - 1) // 2                     # integrator delay (samples)
        # band-pass delay at QRS frequencies: the FIR's m/2, plus the high-pass's
        # median group delay over 8-20 Hz (negative: an advance)
        f = np.linspace(8.0, min(20.0, 0.4 * fs), 25)
        b, a = sg.sos2tf(self.sos)
        self.d_bp = m // 2 + int(np.round(np.median(sg.group_delay((b, a), f, fs=fs)[1])))
        # zero-phase 35-Hz low-pass for the R peak: the same FIR forward and backward
        self.k_lp = np.convolve(self.b_lp, self.b_lp[::-1])   # symmetric, 2m+1 taps
        self.h_lp = m                                    # its half length (look-ahead)
        self.peak_thresh = float(peak_thresh)
        self.search_back = bool(search_back)
        self.refr = int(np.floor(ref_period * fs + 0.5))
        self.micro = max(1, int(np.floor(0.015 * fs + 0.5)))
        self.fixed_pol = None if polarity is None else (1.0 if polarity >= 0 else -1.0)
        self.warmup = int(round(warmup * fs))
        self.n_thr = int(round(thresh_window * fs))
        self.gap_tol = (max(5.0 / fs, 0.05) if gap_tolerance is None else float(gap_tolerance))
        self.max_qrs = int(round(max_qrs * fs))         # longer runs above threshold: noise
        self.h_box = int(np.floor(0.125 * fs + 0.5))    # half of the 250-ms moving average
        self.reset_all()

    # -------------------------------------------------------------- state
    def reset_all(self):
        self.x = _Buf()          # raw samples (finite only)
        self.t = _Buf()          # their timestamps
        self.B = _Buf()          # band-passed (causal)
        self.E = _Buf()          # energy (causal)
        self.thr_hist = _Buf()   # energy for the threshold, NaN in the first second of a run
        self.n_seen = 0          # samples counted for t=None
        self.votes = 0.0
        self.gaps = deque(maxlen=64)       # durations between QRSs (s)
        self.prev = None                   # last candidate (refractory chain)
        self.pending = []                  # candidates not yet confirmed
        self.last_emitted = None           # sample of the last reported R peak
        self.thr = None
        self.thr_next = self.warmup        # sample of the next threshold update: fixed
        self.step = int(round(self.fs))    # samples, so chunk sizes do not change the beats
        self._restart(0)

    def _restart(self, i):
        """A new run of contiguous samples starts at absolute index i."""
        self.run_start = i
        self.zi = None
        self.zi_lp = None
        self.zi_int = np.zeros(self.w_int.size - 1)
        self.b_last = None
        self.scan = max(i, getattr(self, 'scan', 0))   # next energy sample to scan
        self.in_seg = False
        self.seg_start = None
        self.last_seg_end = None            # last sample above threshold (for search-back)
        self.prev = None                    # no refractory comparison across a dropout

    # --------------------------------------------------------------- push
    def push(self, x, t=None):
        x = np.asarray(x, float).ravel()
        if t is None:
            t = (self.n_seen + np.arange(x.size)) / self.fs
        else:
            t = np.asarray(t, float).ravel()
            if t.size != x.size:
                raise ValueError('QRSDetector.push: one timestamp per sample.')
        self.n_seen += x.size
        ok = np.isfinite(x) & np.isfinite(t)
        x, t = x[ok], t[ok]
        times, amps = [], []
        if x.size == 0:
            return np.zeros(0), np.zeros(0)
        if self.t.n:                         # timestamps never go back
            t = np.maximum(t, self.t.a[self.t.n - 1])
        t = np.maximum.accumulate(t)
        # split at jumps (dropouts, removed non-finite samples)
        prev_t = self.t.a[self.t.n - 1] if self.t.n else None
        dt = np.diff(np.concatenate(([t[0] if prev_t is None else prev_t], t)))
        cuts = np.flatnonzero(dt > max(self.gap_tol, 1.5 / self.fs))
        bounds = [0, *cuts.tolist(), x.size]
        for k in range(len(bounds) - 1):
            a, b = bounds[k], bounds[k + 1]
            if a == b:
                continue
            if bounds[k] in cuts:            # a dropout before this piece
                self._finish(times, amps)    # confirm what the samples allow
                self._restart(self.x.end)
            self._feed(x[a:b], t[a:b], times, amps)
        return np.asarray(times), np.asarray(amps)

    def _feed(self, x, t, times, amps):
        i0 = self.x.end
        if self.zi is None:                  # steady state for the first sample
            self.zi = self._zi_unit * x[0]
            self.b_last = None
        y, self.zi = sg.sosfilt(self.sos, x, zi=self.zi)
        if self.zi_lp is None:
            self.zi_lp = self._zi_lp_unit * y[0]
        y, self.zi_lp = sg.lfilter(self.b_lp, 1.0, y, zi=self.zi_lp)
        d = np.diff(np.concatenate(([y[0] if self.b_last is None else self.b_last], y)))
        self.b_last = y[-1]
        e, self.zi_int = sg.lfilter(self.w_int, 1.0, d * d, zi=self.zi_int)
        self.x.append(x)
        self.t.append(t)
        self.B.append(y)
        self.E.append(e)
        h = e.copy()
        h[:max(0, min(e.size, self.run_start + self.step - i0))] = np.nan
        self.thr_hist.append(h)
        self._advance()
        self._confirm(times, amps)
        # trim: keep 90 s of threshold history and a few seconds of the rest
        end = self.x.end
        margin = self.d_int + self.d_bp + self.h_lp + self.h_box + self.micro + 2
        keep = end - int(round(5 * self.fs)) - margin
        if self.in_seg and not self._noise():
            keep = min(keep, self.seg_start - margin)
        if self.last_seg_end is not None:
            keep = min(keep, self.last_seg_end - margin)
        if self.pending:
            keep = min(keep, min(c.r0 for c in self.pending) - margin)
        for buf in (self.x, self.t, self.B, self.E):
            buf.drop_before(keep)
        self.thr_hist.drop_before(self.thr_hist.end - self.n_thr - self.step)

    def _update_threshold(self, b):
        """0.35 x the 98th percentile of the energy over the 90 s before sample b
        (none yet: unchanged)."""
        h = self.thr_hist.view(b - self.n_thr, b)
        h = h[~np.isnan(h)]
        if h.size:
            k = int(np.ceil(0.98 * h.size)) - 1
            self.thr = self.peak_thresh * float(np.partition(h, k)[k])

    # --------------------------------------------------------- QRS search
    def _advance(self):
        """Scan the new energy samples, the threshold updated at fixed samples
        (warm-up, then every second); before the first one, nothing is scanned,
        then everything since the start is."""
        end = self.E.end
        i = self.scan
        while True:
            if self.thr is None:
                if self.thr_next > end:
                    break
                self._update_threshold(self.thr_next)
                self.thr_next += self.step
                continue
            j = min(end, self.thr_next)
            if j > i:
                self._scan(i, j)
                i = j
            if j == self.thr_next:
                self._update_threshold(self.thr_next)
                self.thr_next += self.step
                continue
            break
        self.scan = i

    def _noise(self):
        """The energy has been above the threshold too long for a QRS."""
        return self.in_seg and self.scan - self.seg_start > self.max_qrs

    def _scan(self, i, j):
        """Runs of energy above the threshold over the samples [i, j)."""
        if not self.thr > 0:
            return
        above = self.E.view(i, j) > self.thr
        edges = np.diff(np.concatenate(([self.in_seg], above)).astype(np.int8))
        for k in np.flatnonzero(edges):
            if edges[k] == 1:                # a QRS starts at i + k
                self._seg_start(i + k)
            else:                            # it ended at i + k - 1
                self._seg_end(i + k - 1)

    def _seg_start(self, s):
        a = self.last_seg_end
        if a is not None and s > a + 1:
            gap = self.t.view(s, s + 1)[0] - self.t.view(a, a + 1)[0]
            g = [v for v in self.gaps if v > 0.01]
            if self.search_back and len(g) >= 2 and gap > 1.5 * float(np.median(g)):
                # search-back: half the threshold between the two QRSs
                above = self.E.view(a + 1, s) > 0.5 * self.thr
                ed = np.diff(np.concatenate(([0], above.astype(np.int8), [0])))
                starts = np.flatnonzero(ed == 1)
                stops = np.flatnonzero(ed == -1) - 1
                for u, v in zip(starts, stops):
                    if u == 0:               # contiguous with the last QRS (as one run)
                        continue
                    if v == above.size - 1:  # contiguous with this one: it starts earlier
                        s = a + 1 + u
                        break
                    self._candidate(a + 1 + u, a + 1 + v, searched=True)
            self.gaps.append(gap)
        self.in_seg, self.seg_start = True, s

    def _seg_end(self, e):
        self.in_seg = False
        if e - self.seg_start + 1 <= self.max_qrs:   # longer: noise, no beat from it
            self._candidate(self.seg_start, e)
        self.last_seg_end = e

    def _candidate(self, s, e, searched=False):
        """The R peak of the QRS whose energy is above the threshold over [s, e].
        Of two closer than the refractory period, the larger is kept; one found
        by search-back never replaces the one before it (which may have been
        reported already, depending on chunk sizes)."""
        sb, eb = s - self.d_int, e - self.d_int                 # band-passed signal
        seg = self.B.view(sb, eb + 1)
        if seg.size == 0:
            return
        # largest deflection, either sign (polarity is decided at confirmation),
        # in raw-signal samples (the band-pass delays the QRS by d_bp)
        j = int(np.argmax(np.abs(seg)))
        c = _Cand(sb + j - self.d_bp, abs(float(seg[j])), 0.0, sb - self.d_bp, eb - self.d_bp)
        prev = self.prev
        if prev is not None and c.p - prev.p < self.refr:
            if c.amp > prev.amp and not prev.emitted and not searched:
                prev.dropped = True
            else:
                c.dropped = True
        self.prev = c
        self.pending.append(c)              # dropped ones too: they vote

    def _bandpassed(self, i, j):
        """Zero-phase stand-in for get_RR's band-passed ECG over [i, j): the
        low-passed ECG minus its centered 250-ms moving average."""
        h = self.h_box
        L, l0 = self._lowpassed(i - h, j + h)
        if l0 != i - h or L.size != j - i + 2 * h:
            return np.zeros(0)
        c = np.cumsum(np.concatenate(([0.0], L - L[h])))
        mean = (c[2 * h + 1:] - c[:-2 * h - 1]) / (2 * h + 1) + L[h]
        return L[h:L.size - h] - mean

    def _vote(self, c):
        """get_RR's polarity vote of one QRS: sign(max - |min|)."""
        V = self._bandpassed(c.r0, c.r1 + 1)
        if V.size:
            self.votes += 1.0 if V.max() >= abs(V.min()) else -1.0

    def _lowpassed(self, i, j):
        """Zero-phase 35-Hz low-pass of the raw samples [i, j) (within the run)."""
        i = max(i, self.run_start + self.h_lp, self.x.i0 + self.h_lp)
        j = min(j, self.x.end - self.h_lp)
        if j <= i:
            return np.zeros(0), i
        xs = self.x.view(i - self.h_lp, j + self.h_lp)
        return np.convolve(xs, self.k_lp, mode='valid'), i

    # ------------------------------------------------------ confirmation
    def _confirm(self, times, amps, final=False):
        """Report the pending R peaks no later QRS can replace."""
        nxt = self.seg_start if (self.in_seg and not self._noise()) else self.scan
        horizon = nxt - self.d_int - self.d_bp                   # earliest future peak
        while self.pending:
            c = self.pending[0]
            need = max(c.r1, c.p) + self.micro + 2 + self.h_lp + self.h_box   # look-ahead
            if c.dropped:
                if self.x.end < need and not final:
                    break
                self.pending.pop(0)
                self._vote(c)
                continue
            if not final and (horizon < c.p + self.refr or self.x.end < need):
                break
            self.pending.pop(0)
            c.emitted = True
            if self.x.end < need:            # end of a run: not enough signal after it
                continue
            self._vote(c)
            c.pol = self.fixed_pol or (1.0 if self.votes >= 0 else -1.0)
            r = self._refine(c)
            if r is None or (self.last_emitted is not None and r[0] == self.last_emitted):
                continue
            self.last_emitted = r[0]
            times.append(r[1])
            amps.append(c.amp)

    def _refine(self, c):
        """R peak: extremum of the zero-phase band-passed ECG over the QRS, then
        within +/- 15 ms of it (as get_RR), then the vertex of the parabola
        through it and its neighbors; time interpolated between the timestamps."""
        m = self.micro
        a, b = min(c.r0, c.p) - m - 1, max(c.r1, c.p) + m + 2
        L, l0 = self._bandpassed(a, b), a
        if L.size != b - a:                  # the start of a run: not enough signal before
            return None
        p0 = c.r0 + int(np.argmax(c.pol * L[c.r0 - l0:c.r1 - l0 + 1]))
        lo, hi = max(p0 - m, a + 1) - l0, min(p0 + m, b - 2) - l0
        k = lo + int(np.argmax(c.pol * L[lo:hi + 1]))
        y0, y1, y2 = L[k - 1], L[k], L[k + 1]
        den = y0 - 2 * y1 + y2
        d = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        if not np.isfinite(d) or abs(d) > 0.5:
            d = 0.0
        p = l0 + k
        tt = self.t.view(p - 1, p + 2)
        if tt.size < 3:
            return None
        tr = tt[1] + (d * (tt[2] - tt[1]) if d >= 0 else d * (tt[1] - tt[0]))
        return p, float(tr)

    def _finish(self, times, amps):
        """End of a run of samples: report what can still be located."""
        if self.in_seg:                       # a QRS cut by the dropout: dropped
            self.in_seg = False
        self._confirm(times, amps, final=True)
        self.pending = []

    def flush(self):
        """End of the stream: report the R peaks still pending."""
        times, amps = [], []
        self._finish(times, amps)
        return np.asarray(times), np.asarray(amps)


# --------------------------------------------------------------- NN cleaning
class NNCleaner:
    """Causal clean_rr (see the module docstring). add(time, amplitude) for
    each beat returns the new NN entries: (times, intervals, synthetic)."""

    def __init__(self, *, mad_threshold=10.0, amp_mad_threshold=15.0, win_size=15.0,
                 gap_ratio=1.5, ectopic_ratio=0.2, max_missing=np.inf, history=60):
        self.mad_threshold = float(mad_threshold)
        self.amp_mad_threshold = float(amp_mad_threshold)
        self.win_size = float(win_size)
        self.gap_ratio = float(gap_ratio)
        self.ectopic_ratio = float(ectopic_ratio)
        self.max_missing = max_missing
        self.rr_hist = deque(maxlen=history)     # intervals (s), for the limits
        self.amp_hist = deque(maxlen=history)
        self.recent = deque()                    # (end time, interval), last win_size s: as
                                                 # clean_rr, before gaps are split
        self.t_last = None                       # last kept beat
        self.pend = None                         # (t_end, interval): waiting for the ectopic test

    @staticmethod
    def _mad(v):
        v = np.asarray(v, float)
        return float(np.median(np.abs(v - np.median(v))))

    def _local_median(self, t):
        """Median of the intervals ending in the win_size s before t; of the
        last ones if none; NaN (no decision) before 3 intervals."""
        while self.recent and self.recent[0][0] < t - self.win_size:
            self.recent.popleft()
        if len(self.rr_hist) < 3:
            return np.nan
        if self.recent:
            return float(np.median([v for _, v in self.recent]))
        return float(np.median(self.rr_hist))

    def add(self, t, amp=np.nan):
        out_t, out_v, out_s = [], [], []
        if self.t_last is None:
            self.t_last = float(t)
            if np.isfinite(amp):
                self.amp_hist.append(float(amp))
            return np.zeros(0), np.zeros(0), np.zeros(0, bool)
        rr = float(t) - self.t_last
        # amplitude outliers, too short intervals: the beat is removed
        if np.isfinite(amp) and len(self.amp_hist) >= 10 and np.isfinite(self.amp_mad_threshold):
            ah = np.asarray(self.amp_hist)
            med = float(np.median(ah))
            if abs(amp - med) > self.amp_mad_threshold * max(self._mad(ah), 0.01 * abs(med)):
                return np.zeros(0), np.zeros(0), np.zeros(0, bool)
        min_rr = 0.30
        if len(self.rr_hist) >= 10:
            rh = np.asarray(self.rr_hist)
            min_rr = max(float(np.median(rh)) - self.mad_threshold * max(self._mad(rh), 0.005), 0.30)
        if rr < min_rr:
            return np.zeros(0), np.zeros(0), np.zeros(0, bool)
        if np.isfinite(amp):
            self.amp_hist.append(float(amp))
        self.t_last = float(t)
        new = (float(t), rr)
        # ectopic: a short interval followed by a long one, merged
        if self.pend is not None:
            pt, pv = self.pend
            lm = self._local_median(pt)
            if (np.isfinite(self.ectopic_ratio) and np.isfinite(lm)
                    and pv < (1 - self.ectopic_ratio) * lm and rr > (1 + self.ectopic_ratio) * lm):
                new = (float(t), pv + rr)
            else:
                self._emit(pt, pv, out_t, out_v, out_s)
        self.pend = new
        if not np.isfinite(self.ectopic_ratio):
            self._emit(*self.pend, out_t, out_v, out_s)
            self.pend = None
        return np.asarray(out_t), np.asarray(out_v), np.asarray(out_s, bool)

    def _emit(self, t_end, v, out_t, out_v, out_s):
        """One interval: split into synthetic ones when it is a gap."""
        lm = self._local_median(t_end)
        self.rr_hist.append(v)
        self.recent.append((t_end, v))
        if np.isfinite(lm) and v > self.gap_ratio * lm:
            n_miss = int(np.floor(v / lm + 0.5)) - 1
            if 1 <= n_miss <= self.max_missing:
                sub = v / (n_miss + 1)
                t0 = t_end - v
                for k in range(1, n_miss + 1):
                    out_t.append(t0 + k * sub)
                    out_v.append(sub)
                    out_s.append(True)
                out_t.append(t_end)
                out_v.append(sub)
                out_s.append(False)
                return
        out_t.append(t_end)
        out_v.append(v)
        out_s.append(False)

    def flush(self):
        """End of the stream: the interval held for the ectopic test."""
        out_t, out_v, out_s = [], [], []
        if self.pend is not None:
            self._emit(*self.pend, out_t, out_v, out_s)
            self.pend = None
        return np.asarray(out_t), np.asarray(out_v), np.asarray(out_s, bool)


# ----------------------------------------------------------------- coherence
@dataclass
class CoherenceWindow:
    start: float        # first sample of the window (s)
    center: float       # as get_hrv_coherence's times
    score: float        # coherence score ln(CR + 1); NaN when left out
    ratio: float        # coherence ratio
    freq: float         # peak frequency (Hz)


class CoherenceTracker:
    """get_hrv_coherence one window at a time. add(times, nn, synthetic) with
    the new NN entries returns the windows they complete. Windows start every
    5 s from anchor (s), by default the first NN interval's end, as
    get_hrv_coherence; windows starting before the first interval are skipped."""

    FS, WIN, STEP, NFFT = 2.0, 64.0, 5.0, 1024
    PEAK_RANGE, PEAK_WIDTH, TOTAL_RANGE = (0.04, 0.26), 0.0625, (0.0033, 0.4)
    MIN_COVER, MIN_SD = 0.85, 1e-6

    def __init__(self, anchor=None):
        self.anchor = None if anchor is None else float(anchor)
        n = int(self.WIN * self.FS)
        self.n_samp = n
        k = np.arange(n, dtype=float)
        A = np.column_stack((k, np.ones(n)))
        self.detrend = np.eye(n) - A @ np.linalg.solve(A.T @ A, A.T)   # residual projector
        self.hann = 0.5 - 0.5 * np.cos(2 * np.pi * k / n)             # periodic
        f = np.arange(self.NFFT // 2 + 1) * self.FS / self.NFFT
        tol = 1e-9
        self.f = f
        self.in_range = (f >= self.PEAK_RANGE[0] - tol) & (f <= self.PEAK_RANGE[1] + tol)
        self.in_total = (f >= self.TOTAL_RANGE[0] - tol) & (f <= self.TOTAL_RANGE[1] + tol)
        self.t = []          # NN end times
        self.v = []          # NN intervals
        self.syn = []        # synthetic
        self.t_first = None
        self.j = 0           # next window

    def add(self, times, nn, synthetic=None):
        times = np.atleast_1d(np.asarray(times, float))
        nn = np.atleast_1d(np.asarray(nn, float))
        synthetic = (np.zeros(times.size, bool) if synthetic is None
                     else np.atleast_1d(np.asarray(synthetic, bool)))
        for a, b, c in zip(times, nn, synthetic):
            if self.t and a <= self.t[-1]:
                continue                     # times must increase
            self.t.append(float(a))
            self.v.append(float(b))
            self.syn.append(bool(c))
        if self.t_first is None and self.t:
            if self.anchor is None:
                self.t_first = self.t[0]
            else:                            # first grid window starting at or after the first NN
                self.t_first = self.anchor
                self.j = max(0, int(np.ceil((self.t[0] - self.anchor) / self.STEP - 1e-9)))
        out = []
        while self.t and self.t[-1] >= self._grid_end(self.j):
            out.append(self._window(self.j))
            self.j += 1
        self._trim()
        return out

    def _grid_end(self, j):
        return self.t_first + j * self.STEP + (self.n_samp - 1) / self.FS

    def _window(self, j):
        t0 = self.t_first + j * self.STEP
        grid = t0 + np.arange(self.n_samp) / self.FS
        T = np.asarray(self.t)
        V = np.asarray(self.v)
        S = np.asarray(self.syn)
        ok = np.isfinite(V)
        x = np.interp(grid, T[ok], V[ok], left=np.nan, right=np.nan)
        is_real = ok & ~S & ~np.concatenate(([False], S[:-1]))
        sel = (T > t0) & (T <= t0 + self.WIN) & is_real
        cover = V[sel].sum() / self.WIN
        win = CoherenceWindow(t0, t0 + self.WIN / 2 - 1 / (2 * self.FS), np.nan, np.nan, np.nan)
        if cover < self.MIN_COVER or not np.all(np.isfinite(x)):
            return win
        r = self.detrend @ x
        if np.std(r, ddof=1) < self.MIN_SD:
            return win
        P = np.abs(np.fft.rfft(r * self.hann, self.NFFT)) ** 2
        is_max = np.zeros(P.size, bool)
        is_max[1:-1] = (P[1:-1] > P[:-2]) & (P[1:-1] >= P[2:])
        Pm = np.where(is_max & self.in_range, P, -np.inf)
        i = int(np.argmax(Pm))
        if np.isinf(Pm[i]):
            win.score = win.ratio = 0.0
            return win
        f, fp, tol = self.f, self.f[i], 1e-9
        is_peak = (np.abs(f - fp) <= self.PEAK_WIDTH / 2 + tol) & (f >= self.PEAK_RANGE[0] - tol)
        pk = P[is_peak].sum()
        below = P[self.in_total & ~is_peak & (f < fp)].sum()
        above = P[self.in_total & ~is_peak & (f > fp)].sum()
        with np.errstate(divide='ignore', invalid='ignore'):
            win.score = float(np.log((pk / below) * (pk / above) + 1))
            win.ratio = float(pk / (below + above))
        win.freq = float(fp)
        return win

    def _trim(self):
        """Keep the intervals the next window needs (and one before it)."""
        if not self.t:
            return
        t0 = self.t_first + self.j * self.STEP
        k = int(np.searchsorted(self.t, t0, 'left')) - 2
        if k > 64:
            del self.t[:k], self.v[:k], self.syn[:k]


# -------------------------------------------------------------- the pipeline
@dataclass
class StreamUpdate:
    beats: np.ndarray                       # new R-peak (or beat) times (s)
    amplitudes: np.ndarray                  # their band-passed amplitude (NaN for R-R input)
    nn_times: np.ndarray                    # new NN intervals: end times (s)
    nn: np.ndarray                          # intervals (s)
    synthetic: np.ndarray                   # inserted in a gap
    coherence: list = field(default_factory=list)   # new CoherenceWindow(s)


class HeartStream:
    """Beats, NN intervals and heart rhythm coherence from a stream.

    kind='ecg': push(samples, timestamps) with the ECG at fs Hz.
    kind='rr' : push_rr(rr, arrival_time) with R-R intervals (s), e.g. a Polar
                H10's; beat times are their cumulative sum. With arrival times
                (the time each notification was received), intervals lost in
                transmission are detected and come back as a gap.
    Options: those of QRSDetector (band, peak_thresh, search_back, ref_period,
    polarity, warmup, gap_tolerance) and NNCleaner (mad_threshold,
    amp_mad_threshold, win_size, gap_ratio, ectopic_ratio, max_missing);
    coherence=False to skip it; coherence_anchor: time (s) the 5-s window
    grid starts from (default: the first NN interval).
    """

    _QRS = ('band', 'peak_thresh', 'search_back', 'ref_period', 'polarity', 'warmup',
            'thresh_window', 'gap_tolerance')
    _NN = ('mad_threshold', 'amp_mad_threshold', 'win_size', 'gap_ratio', 'ectopic_ratio',
           'max_missing')

    def __init__(self, fs=None, kind='ecg', *, coherence=True, coherence_anchor=None,
                 rr_gap=1.0, **opts):
        self.kind = str(kind).lower()
        if self.kind not in ('ecg', 'rr'):
            raise ValueError("HeartStream: kind must be 'ecg' or 'rr'.")
        bad = set(opts) - set(self._QRS) - set(self._NN)
        if bad:
            raise TypeError(f'HeartStream: unknown option(s) {sorted(bad)}.')
        if self.kind == 'ecg':
            if fs is None:
                raise ValueError("HeartStream: fs is needed for kind='ecg'.")
            self.qrs = QRSDetector(fs, **{k: v for k, v in opts.items() if k in self._QRS})
        else:
            self.qrs = None
        self.cleaner = NNCleaner(**{k: v for k, v in opts.items() if k in self._NN})
        self.coh = CoherenceTracker(coherence_anchor) if coherence else None
        self.rr_gap = float(rr_gap)
        self._t_beat = None          # R-R input: time of the last beat
        self._lat = deque(maxlen=30)  # arrival - beat time of the last notifications

    def push(self, x, timestamps=None) -> StreamUpdate:
        if self.qrs is None:
            raise RuntimeError("HeartStream.push is for kind='ecg'; use push_rr.")
        times, amps = self.qrs.push(x, timestamps)
        return self._beats(times, amps)

    def push_rr(self, rr, arrival_time=None) -> StreamUpdate:
        """R-R intervals (s) of one notification, oldest first."""
        if self.kind != 'rr':
            raise RuntimeError("HeartStream.push_rr is for kind='rr'.")
        rr = np.atleast_1d(np.asarray(rr, float))
        rr = rr[np.isfinite(rr) & (rr > 0)]
        if rr.size == 0:
            return self._beats(np.zeros(0), np.zeros(0))
        if self._t_beat is None:
            t_end = float(arrival_time) if arrival_time is not None else float(rr.sum())
            self._t_beat = t_end - rr.sum()
            times = self._t_beat + np.cumsum(rr)
            first = np.array([self._t_beat])          # the beat that opens the first interval
            times = np.concatenate((first, times))
        else:
            times = self._t_beat + np.cumsum(rr)
            if arrival_time is not None and self._lat:
                late = float(arrival_time) - times[-1] - min(self._lat)
                if late > self.rr_gap:                # notifications lost: a gap
                    times = times + late
        if arrival_time is not None:
            self._lat.append(float(arrival_time) - times[-1])
        self._t_beat = float(times[-1])
        return self._beats(times, np.full(times.size, np.nan))

    def flush(self) -> StreamUpdate:
        """End of the stream: what is still held back."""
        times, amps = self.qrs.flush() if self.qrs is not None else (np.zeros(0), np.zeros(0))
        up = self._beats(times, amps)
        t, v, s = self.cleaner.flush()
        if t.size:
            up.nn_times = np.concatenate((up.nn_times, t))
            up.nn = np.concatenate((up.nn, v))
            up.synthetic = np.concatenate((up.synthetic, s))
            if self.coh is not None:
                up.coherence += self.coh.add(t, v, s)
        return up

    def _beats(self, times, amps):
        nt, nv, ns = [], [], []
        for t, a in zip(times, amps):
            a_, b_, c_ = self.cleaner.add(t, a)
            nt.append(a_)
            nv.append(b_)
            ns.append(c_)
        nt = np.concatenate(nt) if nt else np.zeros(0)
        nv = np.concatenate(nv) if nv else np.zeros(0)
        ns = np.concatenate(ns).astype(bool) if ns else np.zeros(0, bool)
        coh = self.coh.add(nt, nv, ns) if (self.coh is not None and nt.size) else []
        return StreamUpdate(np.asarray(times, float), np.asarray(amps, float), nt, nv, ns, coh)
