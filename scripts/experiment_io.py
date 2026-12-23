"""Result schema and strict serialization shared by the three entry points."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1
SUMMARIES = ('benchmark', 'ablation', 'robustness', 'calibration', 'sensitivity', 'interpretability')
MODEL_NAMES = ('mlp', 'lenet5', 'plain_cnn', 'ds_cnn', 'resnet_light', 'ms_eca_resnet')


def native(value):
    if isinstance(value, dict):
        return {str(k): native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [native(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, 'tolist'):
        return native(value.tolist())
    return value


def write_json(path, value):
    path = Path(path)
    # Reject NaN/Inf before touching an existing result file.
    text = json.dumps(native(value), ensure_ascii=False, indent=2, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(text + '\n', encoding='utf-8')
    temp.replace(path)


def read_json(path):
    def reject(value):
        raise ValueError(f'Non-finite JSON token: {value}')
    return json.loads(Path(path).read_text(encoding='utf-8'), parse_constant=reject)


def fingerprint(value):
    return hashlib.sha256(json.dumps(native(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_csv(path, rows):
    rows = [native(row) for row in rows]
    if not rows:
        raise ValueError(f'Empty table: {path}')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_results(root):
    root = Path(root)
    manifest = read_json(root / 'metrics/run_manifest.json')
    if manifest.get('status') != 'completed':
        raise ValueError('Experiment run is incomplete; finish or resume it first.')
    result = {'manifest': manifest}
    for name in SUMMARIES:
        item = read_json(root / f'metrics/{name}_summary.json')
        if item.get('run_id') != manifest['run_id'] or item.get('schema_version') != SCHEMA_VERSION:
            raise ValueError(f'Mixed run or unsupported schema: {name}')
        result[name] = item['data']
    return result


def pareto_indices(rows, cost):
    """Maximize accuracy and minimize cost; preserve tied non-dominated rows."""
    return [i for i, a in enumerate(rows) if not any(
        b[cost] <= a[cost] and b['accuracy'] >= a['accuracy']
        and (b[cost] < a[cost] or b['accuracy'] > a['accuracy']) for b in rows)]


def threshold_for_target(probs, targets, target_accuracy):
    """Select on validation data; equal confidence observations stay together."""
    import numpy as np
    conf = np.max(probs, axis=1)
    correct = np.argmax(probs, axis=1) == targets
    order = np.argsort(-conf, kind='stable')
    sorted_conf = conf[order]
    counts = np.arange(1, len(conf) + 1)
    accuracy = np.cumsum(correct[order]) / counts
    group_end = np.r_[sorted_conf[:-1] != sorted_conf[1:], True]
    valid = np.flatnonzero(group_end & (accuracy >= target_accuracy))
    if not len(valid):
        return {'target_accuracy': target_accuracy, 'attainable_on_validation': False,
                'threshold': None, 'validation_coverage': 0.0, 'validation_accuracy': None}
    i = int(valid[-1])
    return {'target_accuracy': target_accuracy, 'attainable_on_validation': True,
            'threshold': float(sorted_conf[i]), 'validation_coverage': float((i + 1) / len(conf)),
            'validation_accuracy': float(accuracy[i])}


def evaluate_threshold(probs, targets, threshold):
    import numpy as np
    mask = np.zeros(len(targets), dtype=bool) if threshold is None else probs.max(1) >= threshold
    n = int(mask.sum())
    acc = float((probs.argmax(1)[mask] == targets[mask]).mean()) if n else None
    return {'accepted': n, 'test_coverage': float(mask.mean()), 'test_accuracy': acc,
            'test_risk': None if acc is None else 1.0 - acc}
