"""Shared tools for the step-detection pipeline (no taps needed at prediction time).

Pipeline:  ‖a‖ (5 Hz) → candidate peaks → logistic regression keeps the real steps
           → per-step Weinberg feature (max−min)^¼ → step length = K × feature → distance = Σ steps
           stride length = two consecutive steps (left + right).

Taps are used only to make training labels and to score the detector:
  left heel strike  = a tap                                (±0.3 s)
  right heel strike = midpoint of each valid stride (0.5–2.5 s)  (±min(0.25 s, stride/4))
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'strideestimator'))
import stride_tools as st          # noqa: E402  (bag reading, 5 Hz filter, route lengths, person names)

# ── settings ──
CAND_DISTANCE_S = 0.25            # candidate peaks: at least 0.25 s apart ...
CAND_PROMINENCE = 0.1             # ... and 0.1 m/s² prominent (deliberately loose: the classifier removes false ones)
HAND_THRESHOLDS = (0.5, 0.35, 0.3)  # original detect_steps: height above mean, min spacing (s), prominence
TAP_TOL_S, MID_TOL_S = 0.3, 0.25
STEP_MIN_S, STEP_MAX_S = 0.25, 1.25   # a valid step lasts 0.25–1.25 s; longer gaps are pauses (no distance)
MYBAG_TRAIN_TAPS = 70                 # my_bag: only its first 70 taps are used for training
GROUPS = ['nov10', 'Amber', 'Lena', 'Manasa']   # held-out groups (nov10 walker is unnamed)
NOV16_PERSON = {'rosbag2_2026_11_16-14_40_01': 'Amber', 'rosbag2_2026_11_16-14_42_14': 'Amber',
                'rosbag2_2026_11_16-14_49_18': 'Lena', 'rosbag2_2026_11_16-14_50_49': 'Lena'}
NOV16_ROUTE_M = 48.77
GROUP_COLORS = {'nov10': 'tab:gray', **st.PERSON_COLORS}

REL_FEATURES = ['height_rel', 'prom_rel', 'local_prom_rel', 'dominance', 'dt_prev_rel', 'dt_next_rel', 'rhythm',
                'width_rel', 'local_energy', 'gyro_rel', 'skew', 'kurt', 'gyro_acc_corr']
REL_DESCRIPTION = {
    'height_rel': 'peak height above the median ‖a‖ ÷ typical step prominence',
    'prom_rel': 'prominence ÷ typical step prominence of the recording',
    'local_prom_rel': 'prominence ÷ median prominence of peaks within ±2 s',
    'dominance': 'prominence ÷ largest prominence within half a step (1 = biggest nearby peak)',
    'dt_prev_rel': 'time since previous candidate ÷ typical step time',
    'dt_next_rel': 'time to next candidate ÷ typical step time',
    'rhythm': '|dt_prev − dt_next| ÷ typical step time (0 = perfectly regular)',
    'width_rel': 'peak width at half prominence ÷ typical step time',
    'local_energy': 'std of ‖a‖ within ±1 s ÷ typical step prominence (walking vs standing)',
    'gyro_rel': 'std of ‖ω‖ within ±1 s ÷ std of ‖ω‖ over the recording',
    'skew': 'skewness of ‖a‖ within ±0.25 s', 'kurt': 'kurtosis of ‖a‖ within ±0.25 s',
    'gyro_acc_corr': 'correlation of ‖a‖ and ‖ω‖ within ±0.25 s'}
ABS_FEATURES = ['peak_acc', 'prominence', 'win_mean', 'win_std', 'win_range', 'gyro_mean', 'gyro_std',
                'peak_to_mean', 'skew', 'kurt', 'gyro_acc_corr', 'sharpness']   # original world_frame_test features


# ─────────────────────────── labels ───────────────────────────

def true_steps(taps):
    """Every heel strike: taps (left) + midpoints of valid strides (right). Returns times, tolerances, is_left."""
    taps = np.sort(np.asarray(taps, float))
    if len(taps) < 2:
        return np.array([]), np.array([]), np.array([], bool)
    g = np.diff(taps)
    ok = (g >= st.MIN_STRIDE_S) & (g <= st.MAX_STRIDE_S)
    t = np.concatenate([taps, (taps[:-1] + g / 2)[ok]])
    tol = np.concatenate([np.full(len(taps), TAP_TOL_S), np.minimum(MID_TOL_S, g[ok] / 4)])
    left = np.concatenate([np.ones(len(taps), bool), np.zeros(ok.sum(), bool)])
    o = np.argsort(t)
    return t[o], tol[o], left[o]


def match(times, targets, tol):
    """One-to-one matching of detected times to true events within tolerance. Returns 1/0 per detected time."""
    tol = np.broadcast_to(tol, len(targets))
    y, used = np.zeros(len(times), int), set()
    if len(targets) == 0:
        return y
    for i, s in enumerate(times):
        j = int(np.argmin(np.abs(targets - s)))
        if abs(targets[j] - s) <= tol[j] and j not in used:
            used.add(j)
            y[i] = 1
    return y


def label_candidates(pt, prom, targets, tol):
    """Training labels: each true event goes to the MOST PROMINENT candidate within its tolerance."""
    y = np.zeros(len(pt), int)
    for tg, tl in zip(targets, tol):
        c = np.flatnonzero((np.abs(pt - tg) <= tl) & (y == 0))
        if len(c):
            y[c[np.argmax(prom[c])]] = 1
    return y


# ─────────────────────────── features ───────────────────────────

def relative_features(t, am, gm, pk, prom, widths, fs):
    """Scale-free features: amplitudes ÷ the recording's typical step prominence, times ÷ its typical step time.
    A gentle walker and a heavy walker look the same to the classifier."""
    if len(pk) == 0:
        return np.zeros((0, len(REL_FEATURES)))
    ref_p = np.percentile(prom, 75)
    strong = pk[prom > 0.5 * ref_p]
    ref_dt = float(np.clip(np.median(np.diff(t[strong])) if len(strong) > 2 else 0.55, 0.3, 1.2))
    tp, med_a, sd_g = t[pk], np.median(am), np.std(gm) + 1e-9
    X = []
    for i, k in enumerate(pk):
        near2 = np.abs(tp - tp[i]) <= 2.0
        nearh = np.abs(tp - tp[i]) <= 0.5 * ref_dt
        dprev = tp[i] - tp[i - 1] if i > 0 else 3 * ref_dt
        dnext = tp[i + 1] - tp[i] if i < len(pk) - 1 else 3 * ref_dt
        w1 = slice(max(0, k - int(fs)), k + int(fs) + 1)
        w10 = slice(max(0, k - 10), k + 11)
        a, g = am[w10], gm[w10]
        z = (a - a.mean()) / max(a.std(), 1e-6)
        X.append([(am[k] - med_a) / ref_p, prom[i] / ref_p, prom[i] / np.median(prom[near2]),
                  prom[i] / prom[nearh].max(), min(dprev / ref_dt, 3), min(dnext / ref_dt, 3),
                  min(abs(dprev - dnext) / ref_dt, 3), widths[i] / fs / ref_dt, am[w1].std() / ref_p,
                  gm[w1].std() / sd_g, np.mean(z ** 3), np.mean(z ** 4) - 3,
                  np.corrcoef(a, g)[0, 1] if g.std() > 0 and a.std() > 0 else 0.0])
    return np.nan_to_num(np.array(X))


def absolute_features(pk, am, gm, prom, window=10):
    """The original 12 features from world_frame_test.ipynb (absolute m/s² values) — kept for comparison."""
    X, n = [], len(am)
    for i, k in enumerate(pk):
        wa, wg = am[max(0, k - window):min(n, k + window + 1)], gm[max(0, k - window):min(n, k + window + 1)]
        z = (wa - wa.mean()) / max(wa.std(), 1e-6)
        X.append([am[k], prom[i], wa.mean(), wa.std(), wa.max() - wa.min(), wg.mean(), wg.std(),
                  am[k] / wa.mean() if abs(wa.mean()) > 1e-6 else 1.0, np.mean(z ** 3), np.mean(z ** 4) - 3,
                  np.corrcoef(wa, wg)[0, 1] if wa.std() > 0 and wg.std() > 0 else 0.0,
                  am[k] - 0.5 * (am[max(0, k - 1)] + am[min(n - 1, k + 1)])])
    return np.nan_to_num(np.array(X)) if X else np.zeros((0, 12))


# ─────────────────────────── bags ───────────────────────────

def process(t, acc, gyr, yaw, taps, name='bag', route=np.nan, session='', group=''):
    """Filter, find candidate peaks, compute features and (if taps exist) labels for one recording."""
    fs = len(t) / (t[-1] - t[0])
    am = st.lowpass(np.linalg.norm(acc, axis=1), fs)
    gm = st.lowpass(np.linalg.norm(gyr, axis=1), fs)
    pk, pr = find_peaks(am, distance=max(1, int(CAND_DISTANCE_S * fs)), prominence=CAND_PROMINENCE, width=0)
    prom = pr['prominences']
    tgt, tol, left = true_steps(taps)
    return {'name': name, 'route': route, 'session': session, 'group': group,
            't': t, 'am': am, 'gm': gm, 'yaw': np.degrees(np.unwrap(np.radians(yaw))), 'fs': fs,
            'taps': np.asarray(taps), 'pk': pk, 'pt': t[pk], 'prom': prom, 'height': am[pk] - am.mean(),
            'X_rel': relative_features(t, am, gm, pk, prom, pr['widths'], fs),
            'X_abs': absolute_features(pk, am, gm, prom),
            'tgt': tgt, 'tol': tol, 'is_left': left,
            'y': label_candidates(t[pk], prom, tgt, tol) if len(tgt) else np.zeros(len(pk), int)}


def load_bag(path, route=np.nan, session='', group='', max_taps=None):
    """path: a bag folder or an .mcap file. Times start at 0. max_taps trims to the first N taps (±2 s)."""
    path = Path(path)
    mcap = path if path.suffix == '.mcap' else next(path.glob('*.mcap'))
    t, acc, gyr, yaw, taps = st.read_bag(mcap)
    t0 = t[0]
    t, taps = t - t0, np.sort(taps - t0)
    if max_taps and len(taps) > max_taps:
        taps = taps[:max_taps]
        k = (t >= taps[0] - 2) & (t <= taps[-1] + 2)
        t, acc, gyr, yaw = t[k], acc[k], gyr[k], yaw[k]
        taps, t = taps - t[0], t - t[0]
    name = path.parent.name if path.suffix == '.mcap' else path.name
    return process(t, acc, gyr, yaw, taps, name, route, session, group)


def load_all(data_dir):
    """nov10 (7 bags, detector training only) + nov19 (18 walks) for training; nov16 (4 walks) for the final test."""
    data_dir = Path(data_dir)
    train, test = [], []
    n10 = data_dir / 'nov10_bags'
    for d in sorted(p for p in n10.iterdir() if p.is_dir()):
        b = load_bag(d, session='nov10', group='nov10', max_taps=MYBAG_TRAIN_TAPS if d.name == 'my_bag' else None)
        b['name'] = 'nov10/' + d.name
        train.append(b)
    for d in sorted(p for p in (data_dir / 'nov19_bags').iterdir() if p.is_dir() and any(p.glob('*.mcap'))):
        b = load_bag(d, st.route_length(d.name), 'nov19', st.person_for(d.name))
        if len(b['taps']) >= 2:
            train.append(b)
    for d in sorted((data_dir / 'nov16_bags').iterdir()):
        test.append(load_bag(d, NOV16_ROUTE_M, 'nov16', NOV16_PERSON[d.name]))
    return train, test


# ─────────────────────────── detectors ───────────────────────────
# Each detector: .fit(list of bags) → self ; .keep(bag) → boolean mask over the bag's candidates.

def _thr_mask(b, h, d, p):
    key = ('thr', h, d, p)
    cache = b.setdefault('_cache', {})
    if key not in cache:
        ok = (b['height'] >= h) & (b['prom'] >= p)
        idx = np.flatnonzero(ok)
        keep = np.zeros(len(ok), bool)
        for i in idx[np.argsort(-b['prom'][idx])]:            # strongest first; drop weaker peaks closer than d
            if not np.any(keep & (np.abs(b['pt'] - b['pt'][i]) < d)):
                keep[i] = True
        cache[key] = keep
    return cache[key]


class HandThresholds:
    """Plain peak detection with the original hand-set thresholds (no learning)."""
    label = 'Plain peaks (hand-set)'

    def fit(self, bags):
        self.hdp, self.setting = HAND_THRESHOLDS, 'height {} m/s², spacing {} s, prominence {}'.format(*HAND_THRESHOLDS)
        return self

    def keep(self, b):
        return _thr_mask(b, *self.hdp)


class TunedThresholds(HandThresholds):
    """Same rules, but the 3 thresholds are chosen by grid search (mean F1 over training groups)."""
    label = 'Tuned thresholds'
    GRID = list(itertools.product([0.0, 0.25, 0.5, 0.75, 1.0], [0.25, 0.3, 0.35, 0.4, 0.45],
                                  [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]))

    def fit(self, bags):
        groups = sorted({b['group'] for b in bags})
        def score(hdp):
            return np.mean([det_scores([b for b in bags if b['group'] == g], lambda b: _thr_mask(b, *hdp))['F1']
                            for g in groups])
        self.hdp = max(self.GRID, key=score)
        self.setting = 'height {} m/s², spacing {} s, prominence {}'.format(*self.hdp)
        return self


class CandidateClassifier:
    """Classifies each candidate peak as step / not step. Hyperparameter chosen by inner leave-one-group-out log-loss."""

    def __init__(self, kind='logreg', features='X_rel'):
        self.kind, self.features = kind, features
        self.label = {'logreg': 'LogReg', 'rf': 'RF (limited)'}[kind] + \
            (', relative features' if features == 'X_rel' else ', absolute features')

    def grid(self):
        if self.kind == 'logreg':
            return [dict(C=c) for c in np.logspace(-3, 2, 11)]
        return [dict(min_samples_leaf=l, max_depth=d) for l, d in itertools.product([5, 10], [8, 12])]

    def make(self, hp):
        if self.kind == 'logreg':
            return LogisticRegression(class_weight='balanced', max_iter=2000, **hp)
        return RandomForestClassifier(n_estimators=200, class_weight='balanced', max_features='sqrt',
                                      random_state=42, n_jobs=-1, **hp)

    def _xy(self, bags):
        return np.vstack([b[self.features] for b in bags]), np.concatenate([b['y'] for b in bags])

    def _fit(self, bags, hp):
        X, y = self._xy(bags)
        sc = StandardScaler().fit(X)
        return sc, self.make(hp).fit(sc.transform(X), y)

    def inner_logloss(self, bags, hp):
        groups = sorted({b['group'] for b in bags})
        L = []
        for g in groups:
            sc, m = self._fit([b for b in bags if b['group'] != g], hp)
            X, y = self._xy([b for b in bags if b['group'] == g])
            L.append(log_loss(y, np.clip(m.predict_proba(sc.transform(X))[:, 1], 1e-6, 1 - 1e-6), labels=[0, 1]))
        return float(np.mean(L))

    def fit(self, bags, hp=None):
        if hp is None and len({b['group'] for b in bags}) < 2:   # one group: nothing to hold out → default setting
            hp = {'C': 1.0} if self.kind == 'logreg' else {'min_samples_leaf': 5, 'max_depth': 8}
        self.hp = hp or min(self.grid(), key=lambda h: self.inner_logloss(bags, h))
        self.sc, self.model = self._fit(bags, self.hp)
        self.setting = ', '.join(f'{k}={v:.3g}' if isinstance(v, float) else f'{k}={v}' for k, v in self.hp.items())
        return self

    def proba(self, b):
        if len(b[self.features]) == 0:
            return np.zeros(0)
        return self.model.predict_proba(self.sc.transform(b[self.features]))[:, 1]

    def keep(self, b, threshold=0.5):
        return self.proba(b) > threshold


DETECTORS = {   # name → factory
    'Plain peaks (hand-set)': HandThresholds,
    'Tuned thresholds': TunedThresholds,
    'LogReg, relative features': lambda: CandidateClassifier('logreg', 'X_rel'),
    'LogReg, absolute features (old)': lambda: CandidateClassifier('logreg', 'X_abs'),
    'RF limited, relative features': lambda: CandidateClassifier('rf', 'X_rel'),
}


# ─────────────────────────── scoring ───────────────────────────

def det_scores(bags, keep_fn):
    """Precision / recall / F1 / step-count error of detected steps vs true steps (taps + midpoints)."""
    tp = nd = nt = 0
    cerr, lrec = [], []
    for b in bags:
        keep = keep_fn(b)
        kept = b['pt'][keep]
        tp += int(match(kept, b['tgt'], b['tol']).sum()) if len(kept) else 0
        nd += len(kept)
        nt += len(b['tgt'])
        cerr.append((len(kept) - len(b['tgt'])) / max(len(b['tgt']), 1) * 100)
        lrec.append(match(b['taps'], kept, TAP_TOL_S).mean() if len(kept) and len(b['taps']) else 0)
    p, r = tp / max(nd, 1), tp / max(nt, 1)
    return {'precision': p, 'recall': r, 'F1': 2 * tp / max(nd + nt, 1), 'count_err_%': float(np.mean(np.abs(cerr))),
            'left_recall_vs_taps': float(np.mean(lrec))}


def step_table(b, keep):
    """One row per detected step: interval to the next detected step, its Weinberg feature, gyro std, Scarlet, yaw."""
    ev = b['pt'][keep]
    rows = []
    for i, (s, e) in enumerate(zip(ev[:-1], ev[1:])):
        k = (b['t'] >= s) & (b['t'] < e)
        valid = STEP_MIN_S <= e - s <= STEP_MAX_S and k.sum() >= 3
        seg, g = b['am'][k], b['gm'][k]
        rng = seg.max() - seg.min() if k.any() else 0.0
        rows.append({'step': i + 1, 'start_s': s, 'end_s': e, 'duration_s': e - s, 'valid': valid,
                     'weinberg_f': rng ** 0.25 if valid else 0.0,
                     'gyro_std': g.std() if valid else np.nan,
                     'scarlet_f': (seg.mean() - seg.min()) / rng if valid and rng > 0 else np.nan,
                     'yaw_deg': np.interp(e, b['t'], b['yaw'])})
    return pd.DataFrame(rows, columns=['step', 'start_s', 'end_s', 'duration_s', 'valid', 'weinberg_f',
                                       'gyro_std', 'scarlet_f', 'yaw_deg'])


def walk_table(bags, keep_fn):
    """One row per walk with a known route: F = Σ step Weinberg, label K = route / F, walk-mean step features."""
    rows = []
    for b in bags:
        if not np.isfinite(b['route']):
            continue
        s = step_table(b, keep_fn(b))
        v = s[s.valid]
        rows.append({'bag': b['name'], 'person': b['group'], 'route_length_m': b['route'], 'session': b['session'],
                     'steps': len(v), 'F': v.weinberg_f.sum(), 'gyro_std': v.gyro_std.mean(),
                     'scarlet_f': v.scarlet_f.mean()})
    W = pd.DataFrame(rows).set_index('bag')
    W['K_walk'] = W.route_length_m / W.F
    return W


# ─────────────────────────── step K models ───────────────────────────

class ConstantStepK:
    label = 'Constant step K'

    def fit(self, W):
        self.k = float((W.route_length_m * W.F).sum() / (W.F ** 2).sum())
        self.setting = f'K = {self.k:.4f}'
        return self

    def predict(self, W):
        return np.full(len(W), self.k)


class RidgeStepK:
    """K from walk-mean step features (Ridge); alpha chosen by held-out person inside the training walks."""
    ALPHAS = np.logspace(-3, 3, 25)

    def __init__(self, features=('gyro_std', 'scarlet_f')):
        self.features = list(features)
        self.label = 'Ridge K: ' + ' + '.join(self.features)

    def _fit(self, W, a):
        X = W[self.features].to_numpy(float)
        mu, sd = X.mean(0), X.std(0) + 1e-12
        m = Ridge(alpha=a).fit((X - mu) / sd, W.K_walk)
        return mu, sd, m

    def fit(self, W):
        people = W.person.unique()
        def inner(a):
            e = []
            for p in people:
                tr, ho = W[W.person != p], W[W.person == p]
                mu, sd, m = self._fit(tr, a)
                k = m.predict((ho[self.features].to_numpy(float) - mu) / sd)
                e += list(np.abs(k * ho.F - ho.route_length_m) / ho.route_length_m)
            return np.mean(e)
        self.alpha = min(self.ALPHAS, key=inner) if len(people) > 1 else 1.0
        self.mu, self.sd, self.m = self._fit(W, self.alpha)
        w = self.m.coef_ / self.sd
        self.setting = f'K = {self.m.intercept_ - w @ self.mu:.3f} ' + ' '.join(
            f'{c:+.3f}·{f}' for c, f in zip(w, self.features)) + f'  (alpha {self.alpha:.3g})'
        return self

    def predict(self, W):
        return self.m.predict((W[self.features].to_numpy(float) - self.mu) / self.sd)


# ─────────────────────────── evaluation ───────────────────────────

def evaluate_detector(name, make_det, train, test, k_factory=ConstantStepK):
    """Leave-one-group-out on the training bags (all tuning nested), then refit on everything and score nov16 once.
    Distance: K fitted on the training nov19 walks with the same detector, applied to the held-out walks."""
    per_bag, folds = [], []
    for g in GROUPS:
        tr = [b for b in train if b['group'] != g]
        ho = [b for b in train if b['group'] == g]
        det = make_det().fit(tr)
        s_ho, s_tr = det_scores(ho, det.keep), det_scores(tr, det.keep)
        folds.append({'held_out': g, 'setting': det.setting, 'train_F1': s_tr['F1'], **s_ho})
        Wtr = walk_table([b for b in tr if b['session'] == 'nov19'], det.keep)
        kmod = k_factory().fit(Wtr)
        if g != 'nov10':
            Wh = walk_table(ho, det.keep)
            err = (kmod.predict(Wh) * Wh.F - Wh.route_length_m) / Wh.route_length_m * 100
            for bag, e in err.items():
                per_bag.append({'bag': bag, 'group': g, 'eval': 'held-out person', 'dist_err_%': e,
                                **det_scores([b for b in ho if b['name'] == bag], det.keep)})
    folds = pd.DataFrame(folds).set_index('held_out')
    final = make_det().fit(train)
    Wall = walk_table([b for b in train if b['session'] == 'nov19'], final.keep)
    kfin = k_factory().fit(Wall)
    W16 = walk_table(test, final.keep)
    e16 = (kfin.predict(W16) * W16.F - W16.route_length_m) / W16.route_length_m * 100
    for bag, e in e16.items():
        per_bag.append({'bag': bag, 'group': W16.loc[bag, 'person'], 'eval': 'nov16 (once)', 'dist_err_%': e,
                        **det_scores([b for b in test if b['name'] == bag], final.keep)})
    per_bag = pd.DataFrame(per_bag)
    ho_bags = per_bag[per_bag['eval'] == 'held-out person']
    s16 = det_scores(test, final.keep)
    summary = {'train_F1': folds.train_F1.mean(), 'heldout_F1': folds.F1.mean(),
               'gap': folds.train_F1.mean() - folds.F1.mean(), 'heldout_precision': folds.precision.mean(),
               'heldout_recall': folds.recall.mean(), 'heldout_count_err_%': folds['count_err_%'].mean(),
               'heldout_dist_MAPE_%': ho_bags['dist_err_%'].abs().mean(),
               'heldout_dist_worst_%': ho_bags['dist_err_%'].abs().max(),
               'nov16_precision': s16['precision'], 'nov16_recall': s16['recall'], 'nov16_F1': s16['F1'],
               'nov16_count_err_%': s16['count_err_%'], 'nov16_dist_MAPE_%': np.abs(e16).mean(),
               **{f'F1_{g}': folds.loc[g, 'F1'] for g in GROUPS}}
    return {'name': name, 'summary': summary, 'folds': folds, 'per_bag': per_bag, 'final': final, 'k_final': kfin}


def regularization_curve(train, Cs=np.logspace(-3, 2, 11), features='X_rel'):
    """LogReg: train vs held-out-group log-loss and F1 for each C (overfitting/underfitting check)."""
    rows = []
    for C in Cs:
        clf = CandidateClassifier('logreg', features)
        tr_ll, ho_ll, tr_f1, ho_f1 = [], [], [], []
        for g in GROUPS:
            tr = [b for b in train if b['group'] != g]
            ho = [b for b in train if b['group'] == g]
            clf.fit(tr, hp={'C': C})
            for bags, ll, f1 in [(tr, tr_ll, tr_f1), (ho, ho_ll, ho_f1)]:
                X, y = clf._xy(bags)
                p = np.clip(clf.model.predict_proba(clf.sc.transform(X))[:, 1], 1e-6, 1 - 1e-6)
                ll.append(log_loss(y, p, labels=[0, 1]))
                f1.append(det_scores(bags, clf.keep)['F1'])
        rows.append({'C': C, 'train_logloss': np.mean(tr_ll), 'heldout_logloss': np.mean(ho_ll),
                     'train_F1': np.mean(tr_f1), 'heldout_F1': np.mean(ho_f1)})
    return pd.DataFrame(rows)


def learning_curve(train, make_det, sizes=(1, 2, 3), repeats=None):
    """Held-out-group F1 when training on 1, 2 or 3 of the other groups (all combinations)."""
    rows = []
    for g in GROUPS:
        others = [x for x in GROUPS if x != g]
        ho = [b for b in train if b['group'] == g]
        for n in sizes:
            for combo in itertools.combinations(others, n):
                tr = [b for b in train if b['group'] in combo]
                det = make_det().fit(tr)
                rows.append({'n_groups': n, 'held_out': g, 'train_F1': det_scores(tr, det.keep)['F1'],
                             'heldout_F1': det_scores(ho, det.keep)['F1']})
    return pd.DataFrame(rows).groupby('n_groups')[['train_F1', 'heldout_F1']].agg(['mean', 'std'])


# ─────────────────────────── plots ───────────────────────────

def plot_comparison(results):
    df = pd.DataFrame({n: r['summary'] for n, r in results.items()}).T
    fig, ax = plt.subplots(1, 3, figsize=(20, 4.8))
    df[['train_F1', 'heldout_F1', 'nov16_F1']].plot.barh(ax=ax[0])
    ax[0].set(xlim=(0.5, 1.0), xlabel='F1 (every step)', title='Step detection: training vs held-out vs nov16')
    df[['heldout_precision', 'heldout_recall']].plot.barh(ax=ax[1])
    ax[1].set(xlim=(0.5, 1.0), xlabel='held-out group', title='Precision (no false steps) vs recall (no missed steps)')
    df[['heldout_dist_MAPE_%', 'nov16_dist_MAPE_%']].plot.barh(ax=ax[2], color=['tab:blue', 'tab:red'])
    ax[2].set(xlabel='Mean absolute distance error (%)', title='Distance without taps (constant step K)')
    for a in ax:
        a.invert_yaxis()
        a.grid(axis='x', alpha=0.3)
        a.legend(fontsize=8)
    plt.tight_layout()
    plt.show()
    return df


def plot_detector_report(res, train, reg=None, lc=None):
    """2×3 report: per-group F1 (train vs held-out), regularization curve, learning curve,
    P(step) for true vs false candidates, distance error per walk, coefficients."""
    fig, ax = plt.subplots(2, 3, figsize=(20, 10))
    f = res['folds']
    a = ax[0, 0]
    x = np.arange(len(f))
    a.bar(x - 0.2, f.train_F1, 0.4, label='train (other groups)', color='tab:red', alpha=0.7)
    a.bar(x + 0.2, f.F1, 0.4, label='held-out group', color='tab:blue')
    a.set_xticks(x, f.index)
    a.set(ylim=(0.5, 1.0), ylabel='F1', title='F1 per held-out group (gap = overfitting)')
    a.legend(fontsize=8)
    a.grid(axis='y', alpha=0.3)

    a = ax[0, 1]
    if reg is not None:
        a.semilogx(reg.C, reg.train_logloss, 'o-', color='tab:red', label='train log-loss')
        a.semilogx(reg.C, reg.heldout_logloss, 'o-', color='tab:blue', label='held-out log-loss')
        a2 = a.twinx()
        a2.semilogx(reg.C, reg.heldout_F1, 's--', color='tab:green', label='held-out F1')
        a2.set_ylabel('held-out F1', color='tab:green')
        if hasattr(res['final'], 'hp') and 'C' in res['final'].hp:
            a.axvline(res['final'].hp['C'], color='k', ls=':', label=f"chosen C={res['final'].hp['C']:.3g}")
        a.set(xlabel='C (small = strong regularization)', ylabel='log-loss',
              title='Regularization curve (left: underfit, right: overfit)')
        a.legend(fontsize=8, loc='upper center')
    else:
        a.axis('off')
    a.grid(alpha=0.3)

    a = ax[0, 2]
    if lc is not None:
        for col, c, lab in [('train_F1', 'tab:red', 'train'), ('heldout_F1', 'tab:blue', 'held-out group')]:
            mu, sd = lc[(col, 'mean')], lc[(col, 'std')].fillna(0)
            a.plot(lc.index, mu, 'o-', color=c, label=lab)
            a.fill_between(lc.index, mu - sd, mu + sd, color=c, alpha=0.15)
        a.set(xlabel='Number of training groups (people)', ylabel='F1', title='Learning curve',
              xticks=list(lc.index))
        a.legend(fontsize=8)
    else:
        a.axis('off')
    a.grid(alpha=0.3)

    a = ax[1, 0]
    det = res['final']
    if hasattr(det, 'proba'):
        p = np.concatenate([det.proba(b) for b in train])
        y = np.concatenate([b['y'] for b in train])
        bins = np.linspace(0, 1, 26)
        a.hist(p[y == 1], bins, alpha=0.6, color='tab:green', label='true step candidates')
        a.hist(p[y == 0], bins, alpha=0.6, color='tab:red', label='false candidates')
        a.axvline(0.5, color='k', ls='--')
        a.set(xlabel='P(step)', ylabel='candidates', title='Predicted probability (training data)', yscale='log')
        a.legend(fontsize=8)
    else:
        a.axis('off')
    a.grid(alpha=0.3)

    a = ax[1, 1]
    pb = res['per_bag'].sort_values(['eval', 'group', 'bag'])
    a.bar(range(len(pb)), pb['dist_err_%'], color=[GROUP_COLORS.get(g, 'k') for g in pb.group],
          edgecolor=['k' if e.startswith('nov16') else 'none' for e in pb['eval']])
    a.axhline(0, color='k', lw=0.8)
    a.set_xticks(range(len(pb)), [s.replace('rosbag2_2026_11_16-', 'nov16 ') for s in pb.bag], rotation=80, fontsize=7)
    a.set(ylabel='Distance error (%)', title='Distance error per walk (black edge = nov16)')
    a.grid(axis='y', alpha=0.3)

    a = ax[1, 2]
    if hasattr(det, 'model') and hasattr(det.model, 'coef_'):
        names = REL_FEATURES if det.features == 'X_rel' else ABS_FEATURES
        c = pd.Series(det.model.coef_[0], index=names)
        c = c.reindex(c.abs().sort_values().index)
        c.plot.barh(ax=a, color=['tab:green' if v > 0 else 'tab:red' for v in c])
        a.axvline(0, color='k', lw=0.8)
        a.set(title='Coefficients (standardized): + pushes toward "step"', xlabel='weight')
    elif hasattr(det, 'model') and hasattr(det.model, 'feature_importances_'):
        names = REL_FEATURES if det.features == 'X_rel' else ABS_FEATURES
        pd.Series(det.model.feature_importances_, index=names).sort_values().plot.barh(ax=a, color='tab:green')
        a.set(title='Feature importance')
    else:
        a.axis('off')
    a.grid(axis='x', alpha=0.3)
    fig.suptitle(res['name'], fontsize=15)
    plt.tight_layout()
    plt.show()


# ─────────────────────────── prediction on any bag ───────────────────────────

def predict_bag(path, bundle, true_distance_m=None):
    """Run the saved pipeline on one bag folder/.mcap. Taps are NOT used for prediction (only for scoring)."""
    b = load_bag(path)
    det, kmod = bundle['detector'], bundle['k_model']
    keep = det.keep(b)
    steps = step_table(b, keep)
    v = steps[steps.valid]
    W = pd.DataFrame([{'F': v.weinberg_f.sum(), 'gyro_std': v.gyro_std.mean(), 'scarlet_f': v.scarlet_f.mean()}])
    K = float(kmod.predict(W)[0])
    steps['step_length_m'] = np.where(steps.valid, K * steps.weinberg_f, 0.0)
    steps['distance_m'] = steps.step_length_m.cumsum()
    th = np.radians(steps.yaw_deg)                   # heading from the VN-100 yaw (x = east, y = north)
    steps['x_m'] = (steps.step_length_m * np.sin(th)).cumsum()
    steps['y_m'] = (steps.step_length_m * np.cos(th)).cumsum()
    vi = np.flatnonzero(steps.valid.to_numpy())
    strides = pd.DataFrame({'stride': np.arange(1, len(vi) // 2 + 1),
                            'stride_length_m': [steps.step_length_m.iloc[vi[2 * i]] + steps.step_length_m.iloc[vi[2 * i + 1]]
                                                for i in range(len(vi) // 2)]})
    out = {'bag': b, 'keep': keep, 'proba': det.proba(b) if hasattr(det, 'proba') else keep.astype(float),
           'steps': steps, 'strides': strides, 'K': K, 'distance_m': steps.step_length_m.sum(),
           'true_distance_m': true_distance_m}
    out['scores'] = det_scores([b], lambda _: keep) if len(b['taps']) >= 2 else None
    return out


def report_bag(r):
    b, s = r['bag'], r['steps']
    print(f"Bag: {b['name']}  |  {b['t'][-1]:.0f} s, {len(b['pt'])} candidate peaks")
    print(f"Detected steps: {int(r['keep'].sum())}  (valid steps used for distance: {int(s.valid.sum())}, "
          f"strides ≈ {len(r['strides'])})")
    print(f"Step K = {r['K']:.4f}  →  distance = {r['distance_m']:.2f} m, mean step {s[s.valid].step_length_m.mean():.3f} m, "
          f"mean stride {r['strides'].stride_length_m.mean():.3f} m")
    if r['true_distance_m']:
        e = (r['distance_m'] - r['true_distance_m']) / r['true_distance_m'] * 100
        print(f"True distance {r['true_distance_m']:.2f} m  →  error {r['distance_m'] - r['true_distance_m']:+.2f} m ({e:+.1f}%)")
    if r['scores']:
        sc = r['scores']
        print(f"Vs taps ({len(b['taps'])} taps → {len(b['tgt'])} true steps): precision {sc['precision']:.3f}, "
              f"recall {sc['recall']:.3f}, F1 {sc['F1']:.3f}, step-count error {sc['count_err_%']:+.1f}%, "
              f"left heel strikes found {sc['left_recall_vs_taps'] * 100:.1f}%")
    else:
        print('No taps in this bag: step detection cannot be scored (distance only).')


def plot_bag(r, window_s=15.0, start_s=None):
    b, s, keep, p = r['bag'], r['steps'], r['keep'], r['proba']
    fig = plt.figure(figsize=(20, 10))
    gs = fig.add_gridspec(3, 3)
    if start_s is None:
        start_s = s.start_s.iloc[len(s) // 2] if len(s) else 0.0
    lo, hi = start_s, start_s + window_s
    m = (b['t'] >= lo) & (b['t'] <= hi)
    c = (b['pt'] >= lo) & (b['pt'] <= hi)

    a = fig.add_subplot(gs[0, :2])
    a.plot(b['t'][m], b['am'][m], color='0.3', lw=1, label='‖a‖ (5 Hz)')
    for x in b['taps'][(b['taps'] >= lo) & (b['taps'] <= hi)]:
        a.axvline(x, color='tab:orange', alpha=0.6)
    mids = b['tgt'][~b['is_left']] if len(b['tgt']) else np.array([])
    for x in mids[(mids >= lo) & (mids <= hi)]:
        a.axvline(x, color='tab:purple', ls=':', alpha=0.7)
    pk = b['pk'][c]
    kc = keep[c]
    a.scatter(b['t'][pk][~kc], b['am'][pk][~kc], marker='x', color='tab:red', s=50, label='candidate rejected', zorder=3)
    a.scatter(b['t'][pk][kc], b['am'][pk][kc], facecolors='none', edgecolors='tab:green', s=90, lw=2,
              label='detected step', zorder=3)
    if len(b['taps']):
        a.plot([], [], color='tab:orange', label='tap (left heel)')
        a.plot([], [], color='tab:purple', ls=':', label='right heel (midpoint)')
    a.set(ylabel='m/s²', title=f"{b['name']}: {window_s:.0f} s window")
    a.legend(ncol=5, fontsize=8, loc='upper right')
    a.grid(alpha=0.3)

    a = fig.add_subplot(gs[1, :2], sharex=a)
    a.stem(b['pt'][c], p[c], basefmt=' ')
    a.axhline(0.5, color='k', ls='--', lw=1)
    a.set(ylabel='P(step)', xlabel='time (s)', ylim=(-0.05, 1.05), title='Classifier probability per candidate')
    a.grid(alpha=0.3)

    a = fig.add_subplot(gs[:2, 2])
    a.plot(s.x_m, s.y_m, '-', color='tab:blue', lw=1.5)
    a.scatter(s.x_m[s.valid], s.y_m[s.valid], s=8, color='tab:blue')
    if len(s):
        a.scatter([0], [0], color='tab:green', s=80, label='start', zorder=3)
        a.scatter([s.x_m.iloc[-1]], [s.y_m.iloc[-1]], color='tab:red', s=80, label='end', zorder=3)
    a.set(xlabel='x (m)', ylabel='y (m)', title='Path from step lengths + VN-100 yaw', aspect='equal')
    a.legend(fontsize=8)
    a.grid(alpha=0.3)

    a = fig.add_subplot(gs[2, :2])
    v = s[s.valid]
    a.bar(v.start_s, v.step_length_m, width=0.3, color='tab:blue')
    a.set(xlabel='time (s)', ylabel='step length (m)', title=f"Step lengths (K = {r['K']:.3f})")
    a.axvspan(lo, hi, color='gold', alpha=0.2)
    a.grid(axis='y', alpha=0.3)

    a = fig.add_subplot(gs[2, 2])
    a.plot(s.end_s, s.distance_m, color='tab:blue', lw=2, label=f"estimated {r['distance_m']:.1f} m")
    if r['true_distance_m']:
        a.axhline(r['true_distance_m'], color='k', ls='--', label=f"true {r['true_distance_m']:.1f} m")
    a.set(xlabel='time (s)', ylabel='distance (m)', title='Cumulative distance')
    a.legend(fontsize=8)
    a.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
