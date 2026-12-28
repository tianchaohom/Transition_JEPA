import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

def classification_metrics(labels, scores):
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores)
    valid = len(np.unique(labels)) == 2
    return {'auc': float(roc_auc_score(labels, scores)) if valid else None, 'ap': float(average_precision_score(labels, scores)) if valid else None}

def threshold_metrics(labels, scores, threshold):
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores)
    pred = (scores >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, pred, average='binary', zero_division=0)
    return {'threshold': float(threshold), 'precision': float(precision), 'recall': float(recall), 'f1': float(f1)}

def event_metrics(labels, scores, threshold, window_size=100):
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores)
    predicted = (scores >= threshold).astype(int)

    def segments(mask):
        changes = np.diff(np.concatenate([[0], mask, [0]]))
        return list(zip(np.where(changes == 1)[0], np.where(changes == -1)[0] - 1))
    truth = segments(labels)
    events = segments(predicted)
    matched_truth = set()
    matched_events = set()
    delays = []
    for event_index, (start, end) in enumerate(events):
        for truth_index, (truth_start, truth_end) in enumerate(truth):
            if truth_index in matched_truth:
                continue
            if start <= truth_end and truth_start <= end:
                matched_truth.add(truth_index)
                matched_events.add(event_index)
                delays.append(max(0, start - truth_start) * window_size)
                break
    event_tp = len(matched_events)
    event_precision = event_tp / max(len(events), 1)
    event_recall = event_tp / max(len(truth), 1)
    event_f1 = 2 * event_precision * event_recall / max(event_precision + event_recall, 1e-12)
    normal_windows = int((labels == 0).sum())
    return {'precision': float(event_precision), 'recall': float(event_recall), 'f1': float(event_f1), 'false_alarms_per_10000_normal': float((len(events) - event_tp) / max(normal_windows, 1) * 10000), 'detection_delay_mean_points': float(np.mean(delays)) if delays else None, 'alarm_transitions': int(np.sum(predicted[1:] != predicted[:-1]))}

def select_maxf1_threshold(labels, scores):
    yv = np.asarray(labels).astype(int)
    sv = np.asarray(scores)
    cand = np.unique(sv)
    if len(cand) > 512:
        cand = np.quantile(cand, np.linspace(0, 1, 512))
    pred = sv[:, None] >= cand[None, :]
    tp = (pred & (yv[:, None] == 1)).sum(axis=0)
    fp = (pred & (yv[:, None] == 0)).sum(axis=0)
    fn = (~pred & (yv[:, None] == 1)).sum(axis=0)
    f1 = np.where(2 * tp + fp + fn > 0, 2.0 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    best = -1.0
    best_t = float(cand[0])
    for i, t in enumerate(cand):
        if f1[i] > best:
            best = float(f1[i])
            best_t = float(t)
    return best_t

def metrics_from_scores(yv, sv, yt, st, window=100, thr=None):
    if thr is None:
        thr = select_maxf1_threshold(yv, sv)
    cm = classification_metrics(yt, st)
    tm = threshold_metrics(yt, st, thr)
    em = event_metrics(yt, st, thr, window_size=window)
    pred = (st >= thr).astype(int)
    fpr = float(((pred == 1) & (yt == 0)).sum() / max((yt == 0).sum(), 1))
    p = float(np.mean(yt))
    return {'auc': float(cm['auc']), 'ap': float(cm['ap']), 'pp': float(tm['precision']), 'pr': float(tm['recall']), 'pf1': float(tm['f1']), 'fpr': fpr, 'ep': float(em['precision']), 'er': float(em['recall']), 'ef1': float(em['f1']), 'fa': float(em['false_alarms_per_10000_normal']), 'delay': em['detection_delay_mean_points'], 'trans': float(em['alarm_transitions']), 'allpos_f1': float(2.0 * p / (1.0 + p)), 'prevalence': p, 'threshold': float(thr)}
