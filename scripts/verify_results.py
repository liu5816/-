"""Check stored measurements against predictions and verify generated image files."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.experiment_io import ROOT, load_results, read_json, write_json, file_digest, fingerprint, MODEL_NAMES


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=ROOT/'results/smoke')
    args=parser.parse_args()
    import numpy as np
    from PIL import Image
    from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
    data=load_results(args.results)
    manifest=data['manifest']; cfg=manifest['config']
    assert fingerprint({k:manifest[k] for k in ['mode','config','sources','environment']})==manifest['run_id']
    execution_sessions={0:manifest['environment'], **{s['session_id']:s['environment'] for s in manifest.get('execution_sessions',[])}}
    for session in manifest.get('execution_sessions',[]):
        assert session['environment']['packages']==manifest['environment']['packages']
        for path,digest in manifest['sources'].items():
            if Path(path).name!='run_all_experiments.py':
                assert session['sources'][path]==digest
    splits=read_json(args.results/'metrics/splits.json')
    assert not set(splits['train']['original_indices']) & set(splits['val']['original_indices']), 'Train/validation overlap'
    for name,split in splits.items():
        assert len(set(split['original_indices']))==split['count']==sum(split['class_counts'])
        assert split['count']==manifest['sample_counts'][name]
    assert set(data['benchmark'])==set(MODEL_NAMES)
    assert len(data['ablation'])==5 and len(data['sensitivity'])==8
    test_targets=None
    trial_files=list((args.results/'metrics/trials').glob('*.json'))
    assert len(trial_files)==manifest['unique_training_runs']
    for path in trial_files:
        record=read_json(path)
        assert record.get('execution_session_id',0) in execution_sessions
        assert record['run_id']==manifest['run_id']
        assert record['data_signature']==manifest['data_signature']
        assert all(len(values)==cfg['training']['epochs'] for values in record['history'].values())
        assert record['params']>0 and record['macs']>0 and record['latency_b1_ms']>0
        trial_id=record['trial_id']
        checkpoint=args.results/f'checkpoints/{trial_id}.pt'
        arrays=args.results/f'arrays/{trial_id}.npz'
        assert file_digest(checkpoint)==record['checkpoint_sha256']
        assert file_digest(arrays)==record['arrays_sha256']
        with np.load(arrays) as values:
            logits=values['test_logits']; targets=values['test_targets']; predicted=logits.argmax(1)
            assert logits.shape==(manifest['sample_counts']['test'],10)
            assert values['val_logits'].shape==(manifest['sample_counts']['val'],10)
            assert all(np.isfinite(values[key]).all() for key in values.files)
            if test_targets is None:
                test_targets=targets.copy()
            np.testing.assert_array_equal(test_targets,targets)
            np.testing.assert_allclose(record['accuracy'],accuracy_score(targets,predicted))
            np.testing.assert_allclose(record['macro_f1'],f1_score(targets,predicted,labels=range(10),average='macro',zero_division=0))
            np.testing.assert_array_equal(record['confusion_matrix'],confusion_matrix(targets,predicted,labels=range(10)))
    expected_robustness=len(MODEL_NAMES)*sum(len(cfg['corruptions'][key]) for key in ['gaussian_sigmas','occlusion_ratios','brightness_shifts'])
    assert len(data['robustness'])==expected_robustness
    for item in data['calibration'].values():
        assert item['threshold_selection_split']=='validation'
        assert item['temperature']>0
        assert item['validation_after']['nll']<=item['validation_before']['nll']+1e-6
        for phase in ['before','after']:
            assert sum(item[phase]['bin_counts'])==manifest['sample_counts']['test']
    figures=read_json(args.results/'figures/manifest.json')
    assert figures['run_id']==manifest['run_id'] and len(figures['figures'])==12
    for item in figures['figures']:
        path=args.results/'figures'/item['file']
        assert file_digest(path)==item['sha256']
        assert path.with_suffix('.svg').exists()
        with Image.open(path) as image:
            assert all(abs(value-300)<1 for value in image.info['dpi'])
            image.verify()
    result={'status':'passed','run_id':manifest['run_id'],'mode':manifest['mode'],
            'training_runs':len(trial_files),'robustness_conditions':expected_robustness,
            'calibration_models':len(data['calibration']),'figure_pairs':12,
            'execution_python_versions':{str(k):v['python'] for k,v in execution_sessions.items()},
            'checks':['disjoint splits','checkpoint and prediction integrity','recomputed accuracy/F1/confusion matrix',
                      'validation-only temperature and threshold metadata','image integrity and 300 DPI'],
            'docx_pagination_verified':False}
    write_json(args.results/'metrics/verification.json',result)
    print(result)


if __name__=='__main__':
    main()
