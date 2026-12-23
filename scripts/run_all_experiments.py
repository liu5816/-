"""Reproducible member-3 experiment orchestration; no fabricated measurements.

python scripts/run_all_experiments.py --mode smoke
python scripts/run_all_experiments.py --mode full --resume
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import importlib.metadata
import os
from pathlib import Path
import platform
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.experiment_io import (ROOT, MODEL_NAMES, SCHEMA_VERSION, SUMMARIES,
    write_json, read_json, write_csv, fingerprint, file_digest,
    threshold_for_target, evaluate_threshold)


def merge_dict(base, overlay):
    result = copy.deepcopy(base)
    for key, value in overlay.items():
        result[key] = merge_dict(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['smoke', 'full'], default='smoke')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/default.yaml')
    parser.add_argument('--experiment-config', type=Path, default=ROOT / 'configs/experiments.yaml')
    parser.add_argument('--output', type=Path, help='Default: results/smoke or results')
    parser.add_argument('--resume', action='store_true', help='Reuse only matching complete trial caches')
    parser.add_argument('--allow-python-patch-resume', action='store_true',
                        help='Allow a Python patch-version transition; record both environments, require identical scientific libraries and model/data code')
    parser.add_argument('--dry-run', action='store_true', help='Print plan without downloading or training')
    return parser.parse_args()


def make_plan(cfg):
    core = {'width_mult': cfg['model']['width_mult'], 'dropout': cfg['model']['dropout']}
    ls = float(cfg['training']['label_smoothing'])
    trials = []
    references = {'benchmark': {}, 'ablation': {}, 'sensitivity': {}}

    def add(group, label, name='ms_eca_resnet', kwargs=None, aug=True, smoothing=ls):
        spec = {'model': name, 'kwargs': kwargs or {}, 'use_aug': aug, 'label_smoothing': smoothing}
        existing = next((t for t in trials if t['spec'] == spec), None)
        if existing is None:
            existing = {'id': label, 'spec': spec}
            trials.append(existing)
        references[group][label] = existing['id']

    for name in MODEL_NAMES:
        add('benchmark', name, name, core if name == 'ms_eca_resnet' else {})
    add('ablation', 'full', kwargs=core)
    for label, flag in [('without_multiscale', 'use_multiscale'), ('without_eca', 'use_eca'), ('without_residual', 'use_residual')]:
        add('ablation', label, kwargs={**core, flag: False})
    add('ablation', 'without_smoothing_and_aug', kwargs=core, aug=False, smoothing=0.0)
    for value in cfg['experiments']['label_smoothing_values']:
        add('sensitivity', f'label_smoothing_{value:g}', kwargs=core, smoothing=float(value))
    for value in cfg['experiments']['width_mult_values']:
        add('sensitivity', f'width_mult_{value:g}', kwargs={**core, 'width_mult': float(value)})
    return trials, references


def targets_of(dataset):
    import numpy as np
    from torch.utils.data import Subset
    if isinstance(dataset, Subset):
        return targets_of(dataset.dataset)[dataset.indices]
    if hasattr(dataset, 'targets'):
        return np.asarray(dataset.targets)
    return np.asarray([dataset[i][1] for i in range(len(dataset))])


def select_indices(dataset, limit, seed):
    import numpy as np
    from sklearn.model_selection import train_test_split
    indices = np.arange(len(dataset))
    if limit is None or limit >= len(dataset):
        return indices
    selected, _ = train_test_split(indices, train_size=int(limit), random_state=seed,
                                   stratify=targets_of(dataset))
    return np.sort(selected)


def loader_for(dataset, indices, cfg, shuffle=False):
    import torch
    from torch.utils.data import DataLoader, Subset
    return DataLoader(Subset(dataset, indices.tolist()), batch_size=cfg['data']['batch_size'],
                      shuffle=shuffle, num_workers=cfg['data']['num_workers'],
                      generator=torch.Generator().manual_seed(cfg['seed']))


def environment():
    import torch
    versions = {}
    for name in ['torch', 'torchvision', 'numpy', 'scipy', 'scikit-learn', 'matplotlib', 'PyYAML', 'python-docx']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = 'not installed'
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {'python': sys.version, 'platform': platform.platform(), 'processor': platform.processor(),
            'cuda_runtime': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'logical_cpus': os.cpu_count(), 'packages': versions, 'git_commit': commit}


def compatible_resume(previous, identity):
    """Narrow compatibility check for an interrupted run after a host update.

    Original provenance remains immutable. Only interpreter patch versions and
    the audited metadata-only runner upgrade are accepted. Training/model/data
    source hashes, all package versions, hardware and configuration must match.
    """
    import re
    original = {key: previous[key] for key in ['mode', 'config', 'sources', 'environment']}
    if fingerprint(original) != previous['run_id']:
        raise ValueError('Original run identity is inconsistent')
    for key in ['mode', 'config']:
        if original[key] != identity[key]:
            raise ValueError(f'Incompatible resume: {key} changed')
    before, after = original['environment'], identity['environment']
    if set(before) != set(after) or any(before[k] != after[k] for k in before if k != 'python'):
        raise ValueError('Incompatible resume: scientific packages, hardware or Git revision changed')
    if re.match(r'\d+\.\d+', before['python']).group() != re.match(r'\d+\.\d+', after['python']).group():
        raise ValueError('Incompatible resume: Python major/minor version changed')
    runner_key = str(Path('scripts') / 'run_all_experiments.py')
    audited_legacy_runner = '682f468cb7fb133bf7da91b9e7751fed04f38338ae92c32da9482b278f72668a'
    if set(original['sources']) != set(identity['sources']):
        raise ValueError('Incompatible resume: source inventory changed')
    for path, digest in original['sources'].items():
        if digest != identity['sources'][path]:
            if path != runner_key or digest != audited_legacy_runner:
                raise ValueError(f'Incompatible resume: scientific source changed: {path}')
    return original


def run(args, cfg, trials, refs, output):
    import numpy as np
    import torch
    from src.utils.seed import set_seed
    from src.data.dataset import get_dataloaders, CLASS_NAMES
    from src.data.corruptions import get_corrupted_test_loader
    from src.models import build_model
    from src.engine.trainer import train_model, evaluate_model
    from src.utils.complexity import profile_model
    from src.engine.calibration import TemperatureScaler, softmax_numpy, compute_ece, evaluate_selective_prediction
    from src.analysis.interpretability import GradCAM, extract_embeddings, compute_tsne

    options = cfg['experiments']
    torch.set_num_threads(int(options['threads']))
    device = torch.device(options['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA was requested but is unavailable.')
    smoke = options['smoke'] if args.mode == 'smoke' else {}
    cfg['training']['epochs'] = int(smoke.get('epochs', cfg['training']['epochs']))
    if cfg['training']['epochs'] < 1 or options['threads'] < 1:
        raise ValueError('epochs and threads must be positive.')
    versions = environment()
    sources = sorted((ROOT / 'src').rglob('*.py')) + [Path(__file__), ROOT / 'scripts/experiment_io.py']
    source_hashes = {str(p.relative_to(ROOT)): file_digest(p) for p in sources}
    identity = {'mode': args.mode, 'config': cfg, 'sources': source_hashes, 'environment': versions}
    run_id = fingerprint(identity)
    manifest_path = output / 'metrics/run_manifest.json'
    previous = None
    execution_sessions = []
    session_id = 0
    if manifest_path.exists():
        if not args.resume:
            raise FileExistsError(f'{manifest_path} exists; use --resume or a new --output.')
        previous = read_json(manifest_path)
        if previous['run_id'] != run_id:
            if not args.allow_python_patch_resume:
                raise ValueError('Configuration, environment or source changed. Use a new --output directory, or explicitly permit a compatible Python patch transition.')
            original_identity = compatible_resume(previous, identity)
            execution_sessions = previous.get('execution_sessions', [])
            execution_sessions.append({'session_id': len(execution_sessions)+1,
                'started_at': datetime.now(timezone.utc).isoformat(),
                'environment': versions, 'sources': source_hashes,
                'compatibility': 'Python patch transition; unchanged scientific packages, data/model/training code; runner metadata upgrade'})
            session_id = execution_sessions[-1]['session_id']
            identity = original_identity
            run_id = previous['run_id']
    manifest = {**identity, 'schema_version': SCHEMA_VERSION, 'run_id': run_id,
                'status': 'running', 'started_at': datetime.now(timezone.utc).isoformat(),
                'dataset': 'Fashion-MNIST', 'purpose': 'pipeline_validation_only' if args.mode == 'smoke' else 'full_experiment',
                'profiling': {'device': 'cpu', 'threads': torch.get_num_threads(), 'batch_size': 64,
                              'runs': smoke.get('profile_runs', options['profile_runs']),
                              'warmup': smoke.get('profile_warmup', options['profile_warmup']),
                              'macs_scope': 'Conv1d, Conv2d and Linear; excludes normalization, activation and pooling'}}
    if previous:
        manifest['started_at'] = previous['started_at']
    if execution_sessions:
        manifest['execution_sessions'] = execution_sessions
    write_json(manifest_path, manifest)

    def summary(name, data):
        write_json(output / f'metrics/{name}_summary.json',
                   {'schema_version': SCHEMA_VERSION, 'run_id': run_id, 'mode': args.mode, 'data': data})

    try:
        set_seed(cfg['seed'])
        base_loaders = get_dataloaders(cfg, use_aug=True)
        datasets = [x.dataset for x in base_loaders]
        indices = [select_indices(ds, smoke.get(f'{name}_samples'), cfg['seed'])
                   for ds, name in zip(datasets, ['train', 'val', 'test'])]
        val_loader, test_loader = [loader_for(ds, ids, cfg) for ds, ids in zip(datasets[1:], indices[1:])]
        split_records = {}
        for name, ds, ids in zip(['train', 'val', 'test'], datasets, indices):
            original = np.asarray(ds.indices)[ids] if hasattr(ds, 'indices') else ids
            split_records[name] = {'original_indices': original, 'count': len(ids),
                                   'class_counts': np.bincount(targets_of(ds)[ids], minlength=10)}
        write_json(output / 'metrics/splits.json', split_records)
        manifest['sample_counts'] = {k: v['count'] for k, v in split_records.items()}
        raw = Path(cfg['data']['root']) / 'FashionMNIST/raw'
        manifest['data_sha256'] = {p.name: file_digest(p) for p in sorted(raw.glob('*-ubyte'))}
        if previous and previous.get('data_sha256') != manifest['data_sha256']:
            raise ValueError('Dataset contents changed; cached trials cannot be reused.')
        data_signature = fingerprint({'files': manifest['data_sha256'], 'splits': split_records})
        manifest['data_signature'] = data_signature
        write_json(manifest_path, manifest)
        records = {}

        for number, trial in enumerate(trials, 1):
            trial_id, spec = trial['id'], trial['spec']
            print(f'[{number}/{len(trials)}] {trial_id}', flush=True)
            record_path = output / f'metrics/trials/{trial_id}.json'
            state_path = output / f'checkpoints/{trial_id}.pt'
            arrays_path = output / f'arrays/{trial_id}.npz'
            cached = read_json(record_path) if args.resume and record_path.exists() else None
            if (cached and cached['run_id'] == run_id and cached.get('data_signature') == data_signature
                    and state_path.exists() and arrays_path.exists()):
                if cached['checkpoint_sha256'] == file_digest(state_path) and cached['arrays_sha256'] == file_digest(arrays_path):
                    records[trial_id] = cached
                    print('  reused verified trial', flush=True)
                    continue
            set_seed(cfg['seed'])
            model = build_model(spec['model'], num_classes=cfg['data']['num_classes'], **spec['kwargs']).to(device)
            train_dataset = datasets[0] if spec['use_aug'] else get_dataloaders(cfg, use_aug=False)[0].dataset
            # Reset generator and augmentation RNG for every trial.
            set_seed(cfg['seed'])
            train_loader = loader_for(train_dataset, indices[0], cfg, shuffle=True)
            trained = train_model(model, train_loader, val_loader, cfg, str(state_path),
                                  device=device, label_smoothing=spec['label_smoothing'])
            model.load_state_dict(torch.load(state_path, map_location=device, weights_only=True))
            test = evaluate_model(model, test_loader, device=device)
            validation = evaluate_model(model, val_loader, device=device)
            perf = profile_model(model, batch_size=64, runs=manifest['profiling']['runs'],
                                 warmup=manifest['profiling']['warmup'])
            arrays_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(arrays_path, test_logits=test['logits'], test_targets=test['targets'],
                                val_logits=validation['logits'], val_targets=validation['targets'])
            record = {'run_id': run_id, 'data_signature': data_signature,
                      'execution_session_id': session_id,
                      'trial_id': trial_id, 'spec': spec, **trained, **perf,
                      **{k: v for k, v in test.items() if k not in ('logits', 'targets')},
                      'validation_accuracy': validation['accuracy'],
                      'checkpoint_sha256': file_digest(state_path), 'arrays_sha256': file_digest(arrays_path)}
            write_json(record_path, record)
            records[trial_id] = record
        benchmark = {name: records[ref] for name, ref in refs['benchmark'].items()}
        ablation = {name: records[ref] for name, ref in refs['ablation'].items()}
        sensitivity = {name: records[ref] for name, ref in refs['sensitivity'].items()}
        for name, data in [('benchmark', benchmark), ('ablation', ablation), ('sensitivity', sensitivity)]:
            summary(name, data)
            write_csv(output / f'tables/{name}.csv', [{'name': key, **{k: value[k] for k in
                ['accuracy', 'macro_f1', 'validation_accuracy', 'params', 'macs', 'latency_b1_ms', 'latency_b1_std', 'latency_b64_ms', 'fps_b64', 'train_time_sec']}}
                for key, value in data.items()])

        def restore(name):
            trial = records[refs['benchmark'][name]]
            model = build_model(name, num_classes=cfg['data']['num_classes'], **trial['spec']['kwargs']).to(device)
            model.load_state_dict(torch.load(output / f'checkpoints/{trial["trial_id"]}.pt', map_location=device, weights_only=True))
            return model.eval()

        print('Evaluating corruption robustness and calibration', flush=True)
        robustness = []
        corrupt_datasets = {}
        for kind, levels in [('gaussian_noise', cfg['corruptions']['gaussian_sigmas']),
                             ('occlusion', cfg['corruptions']['occlusion_ratios']),
                             ('brightness_contrast', cfg['corruptions']['brightness_shifts'])]:
            for severity in levels:
                corrupt_datasets[(kind, severity)] = get_corrupted_test_loader(kind, severity, cfg).dataset
        calibration = {}
        for name in MODEL_NAMES:
            model = restore(name)
            for (kind, severity), ds in corrupt_datasets.items():
                evaluated = evaluate_model(model, loader_for(ds, indices[2], cfg), device=device)
                robustness.append({'model': name, 'corruption': kind, 'severity': severity,
                                   'accuracy': evaluated['accuracy'], 'macro_f1': evaluated['macro_f1'],
                                   'clean_accuracy': benchmark[name]['accuracy'], 'samples': len(indices[2])})
            with np.load(output / f'arrays/{refs["benchmark"][name]}.npz') as arrays:
                val_logits, val_targets = arrays['val_logits'], arrays['val_targets']
                test_logits, test_targets = arrays['test_logits'], arrays['test_targets']
            scaler = TemperatureScaler()
            temperature = scaler.fit(val_logits, val_targets)
            before_val = compute_ece(softmax_numpy(val_logits), val_targets, cfg['calibration']['n_bins'])
            after_val = compute_ece(scaler.predict_proba(val_logits), val_targets, cfg['calibration']['n_bins'])
            if after_val['nll'] > before_val['nll'] + 1e-6:
                raise RuntimeError(f'Calibration increased validation NLL for {name}')
            test_probs, val_probs = scaler.predict_proba(test_logits), scaler.predict_proba(val_logits)
            operating_points = []
            for target in options['target_accuracies']:
                point = threshold_for_target(val_probs, val_targets, target)
                operating_points.append({**point, **evaluate_threshold(test_probs, test_targets, point['threshold'])})
            calibration[name] = {'temperature': temperature, 'validation_before': before_val, 'validation_after': after_val,
                'before': compute_ece(softmax_numpy(test_logits), test_targets, cfg['calibration']['n_bins']),
                'after': compute_ece(test_probs, test_targets, cfg['calibration']['n_bins']),
                'selective_curve': evaluate_selective_prediction(test_probs, test_targets, cfg['calibration']['coverages']),
                'operating_points': operating_points, 'threshold_selection_split': 'validation',
                'curve_note': 'Test confidence rank curve is descriptive; deployment thresholds use validation only.'}
        summary('robustness', robustness)
        summary('calibration', calibration)
        write_csv(output / 'tables/robustness.csv', robustness)
        write_csv(output / 'tables/calibration.csv', [{'model': name, 'temperature': item['temperature'],
            **{f'{phase}_{metric}': item[phase][metric] for phase in ['before', 'after'] for metric in ['ece', 'nll', 'brier']}}
            for name, item in calibration.items()])
        write_csv(output / 'tables/selective_operating_points.csv', [{'model': name, **point} for name, item in calibration.items() for point in item['operating_points']])

        print('Extracting paired representations, Grad-CAM and ECA weights', flush=True)
        count = min(int(smoke.get('embedding_samples', options['embedding_samples'])), len(indices[2]))
        paired_ds = test_loader.dataset
        paired_indices = select_indices(paired_ds, count, cfg['seed'])
        paired_loader = loader_for(paired_ds, paired_indices, cfg)
        images, labels = zip(*(paired_ds[int(i)] for i in paired_indices))
        x, y = torch.stack(images), np.asarray(labels)
        representations = {'pixels': x.flatten(1).numpy()}
        for name in ['mlp', 'ms_eca_resnet']:
            model = restore(name)
            features, feature_labels = extract_embeddings(model, paired_loader, device, max_samples=count)
            if not np.array_equal(feature_labels, y):
                raise RuntimeError('Representation sample ordering mismatch')
            representations[name] = features
        embeddings = {name: compute_tsne(features, y, random_state=cfg['seed']) for name, features in representations.items()}
        core = restore('ms_eca_resnet')
        prediction_batches, attention_batches = [], {}
        with torch.no_grad():
            for batch in x.split(cfg['data']['batch_size']):
                prediction_batches.append(core(batch.to(device)).argmax(1).cpu())
                for name, weights in core.get_eca_weights().items():
                    attention_batches.setdefault(name, []).append(weights.cpu())
        predictions = torch.cat(prediction_batches).numpy()
        eca = {name: {'mean': torch.cat(batches).mean(0).numpy(),
                      'std': torch.cat(batches).std(0, unbiased=False).numpy()}
               for name, batches in attention_batches.items()}
        cams = []
        with GradCAM(core, core.get_cam_target_layer()) as cam:
            for outcome, mask in [('correct', predictions == y), ('error', predictions != y)]:
                for i in np.flatnonzero(mask)[:options['cam_samples_per_outcome']]:
                    cams.append({'outcome': outcome, 'test_index': int(indices[2][paired_indices[i]]),
                                 'target': int(y[i]), 'prediction': int(predictions[i]),
                                 'image': (x[i, 0] * cfg['data']['std'] + cfg['data']['mean']).clamp(0, 1).numpy(),
                                 'heatmap': cam.generate(x[i:i+1], target_class=int(predictions[i]))})
        class_samples = []
        for label in range(10):
            i = int(np.flatnonzero(y == label)[0])
            original_id = int(indices[2][paired_indices[i]])
            variants = {'clean': (x[i, 0] * cfg['data']['std'] + cfg['data']['mean']).clamp(0, 1).numpy()}
            for kind in ['gaussian_noise', 'occlusion', 'brightness_contrast']:
                levels = [key for key in corrupt_datasets if key[0] == kind]
                key = levels[len(levels) // 2]
                corrupted, _ = corrupt_datasets[key][original_id]
                variants[kind] = {'severity': key[1], 'image': (corrupted[0] * cfg['data']['std'] + cfg['data']['mean']).clamp(0, 1).numpy()}
            class_samples.append({'label': label, 'test_index': original_id, 'images': variants})
        summary('interpretability', {'class_names': CLASS_NAMES, 'embeddings': embeddings,
            'paired_test_indices': indices[2][paired_indices], 'silhouette_space': 'original_feature_space',
            'gradcam': cams, 'eca': eca, 'eca_sample_count': len(y), 'dataset_samples': class_samples})
        manifest['status'] = 'completed'
        manifest['completed_at'] = datetime.now(timezone.utc).isoformat()
        manifest['unique_training_runs'] = len(trials)
        write_json(manifest_path, manifest)
        print(f'Completed {args.mode} run: {output}', flush=True)
    except Exception as exc:
        manifest['status'] = 'failed'
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        write_json(manifest_path, manifest)
        raise


def main():
    args = arguments()
    from src.utils.config import load_config
    cfg = merge_dict(load_config(args.config), load_config(args.experiment_config))
    # All relative data paths are relative to the repository, independent of CWD.
    data_root = Path(cfg['data']['root'])
    cfg['data']['root'] = str(data_root if data_root.is_absolute() else ROOT / data_root)
    output = (args.output or ROOT / ('results/smoke' if args.mode == 'smoke' else 'results')).resolve()
    if args.mode == 'smoke' and output == (ROOT / 'results').resolve():
        raise ValueError('Smoke output must be separate from the full results directory.')
    trials, refs = make_plan(cfg)
    if args.dry_run:
        import json
        print(json.dumps({'mode': args.mode, 'output': str(output), 'trials': trials, 'groups': refs}, indent=2))
        return
    run(args, cfg, trials, refs, output)


if __name__ == '__main__':
    main()
