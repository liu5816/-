"""Regression checks for scientific validity and result isolation."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from torch.utils.data import TensorDataset

from scripts.experiment_io import (write_json, read_json, load_results, SUMMARIES,
    threshold_for_target, evaluate_threshold, pareto_indices)
from scripts.run_all_experiments import make_plan, merge_dict, select_indices, compatible_resume
from scripts.experiment_io import fingerprint
import copy
from src.utils.config import load_config


class TestExperimentPipeline(unittest.TestCase):
    def test_python_patch_resume_keeps_provenance_and_rejects_scientific_changes(self):
        identity={'mode':'full','config':{'seed':42},'sources':{'src/model.py':'abc'},
                  'environment':{'python':'3.12.16 test','packages':{'torch':'2.10.0'},'gpu':'GPU'}}
        previous={**identity,'run_id':fingerprint(identity)}
        current=copy.deepcopy(identity); current['environment']['python']='3.12.14 test'
        self.assertEqual(compatible_resume(previous,current),identity)
        for change in ['packages','model','config','python']:
            changed=copy.deepcopy(current)
            if change=='packages': changed['environment']['packages']['torch']='2.11.0'
            elif change=='model': changed['sources']['src/model.py']='def'
            elif change=='config': changed['config']['seed']=0
            else: changed['environment']['python']='3.13.0 test'
            with self.assertRaises(ValueError): compatible_resume(previous,changed)

    def test_nan_does_not_replace_valid_output(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'result.json'
            write_json(path,{'accuracy':0.5})
            with self.assertRaises(ValueError):
                write_json(path,{'accuracy':float('nan')})
            self.assertEqual(read_json(path),{'accuracy':0.5})

    def test_results_reject_incomplete_and_mixed_runs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            write_json(root/'metrics/run_manifest.json',{'run_id':'a','status':'failed'})
            with self.assertRaises(ValueError):
                load_results(root)
            write_json(root/'metrics/run_manifest.json',{'run_id':'a','status':'completed'})
            for name in SUMMARIES:
                write_json(root/f'metrics/{name}_summary.json',{'run_id':'a','schema_version':1,'data':{}})
            self.assertIn('benchmark',load_results(root))
            write_json(root/'metrics/ablation_summary.json',{'run_id':'b','schema_version':1,'data':{}})
            with self.assertRaises(ValueError):
                load_results(root)

    def test_threshold_ties_cannot_be_split(self):
        probs=np.array([[.9,.1],[.9,.1],[.6,.4],[.6,.4]])
        labels=np.array([0,1,0,1])
        point=threshold_for_target(probs,labels,.9)
        self.assertFalse(point['attainable_on_validation'])
        self.assertIsNone(point['threshold'])
        empty=evaluate_threshold(probs,labels,None)
        self.assertEqual(empty['accepted'],0)
        self.assertIsNone(empty['test_accuracy'])

    def test_threshold_is_fixed_for_test_evaluation(self):
        probs=np.array([[.95,.05],[.9,.1],[.6,.4],[.55,.45]])
        labels=np.array([0,0,1,1])
        point=threshold_for_target(probs,labels,1.0)
        self.assertEqual(point['threshold'],.9)
        test=evaluate_threshold(probs,1-labels,point['threshold'])
        self.assertEqual(test['test_coverage'],.5)
        self.assertEqual(test['test_accuracy'],0.0)

    def test_stratified_sample_identity(self):
        dataset=TensorDataset(torch.zeros(100,1,28,28),torch.arange(100)%10)
        a=select_indices(dataset,20,42); b=select_indices(dataset,20,42)
        np.testing.assert_array_equal(a,b)
        self.assertEqual(len(set(a)),20)
        np.testing.assert_array_equal(np.bincount((np.arange(100)%10)[a]),[2]*10)

    def test_plan_reuses_only_identical_conditions(self):
        cfg=merge_dict(load_config(),load_config(Path(__file__).resolve().parents[1]/'configs/experiments.yaml'))
        trials,refs=make_plan(cfg)
        self.assertEqual(len(refs['benchmark']),6)
        self.assertEqual(len(refs['ablation']),5)
        self.assertEqual(len(refs['sensitivity']),8)
        self.assertEqual(len(trials),16)
        self.assertEqual(refs['ablation']['full'],refs['benchmark']['ms_eca_resnet'])
        self.assertEqual(refs['sensitivity']['width_mult_1'],refs['ablation']['full'])
        self.assertNotEqual(refs['sensitivity']['label_smoothing_0'],refs['ablation']['without_smoothing_and_aug'])

    def test_pareto_removes_dominated_point(self):
        rows=[{'accuracy':.9,'params':10},{'accuracy':.8,'params':20},
              {'accuracy':.95,'params':30},{'accuracy':.9,'params':10}]
        self.assertEqual(pareto_indices(rows,'params'),[0,2,3])


if __name__=='__main__':
    unittest.main()
