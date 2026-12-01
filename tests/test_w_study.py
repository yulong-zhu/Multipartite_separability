"""The parameter-study plans must keep searches separate from fit controls."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import w_study


class StudyPlanTests(unittest.TestCase):
    def screening_records(self, directory):
        for k,lower in ((16,.09),(32,.091),(64,.0905)):
            config=w_study.config_for(4,k)
            folder=directory/'cases'/f'k{k}'
            folder.mkdir(parents=True)
            (folder/'result.json').write_text(json.dumps(dict(status='completed',n=4,k=k,seed=42,
                stage='screening',variant='medium',config=config,certified_lower=lower)),encoding='utf-8')

    def test_screening_uses_ppt_without_historical_inputs(self):
        with TemporaryDirectory() as folder:
            plan=w_study.build_plan('screening',Path(folder),range(3,11))
        self.assertEqual(len(plan),24)
        self.assertEqual(len({p['id'] for p in plan}),24)
        for p in plan:
            self.assertEqual(p['config']['trial']['p_test'],'ppt')
            self.assertEqual(p['config']['fit']['residual_goal'],1e-9)
            self.assertEqual(p['config']['model']['structure'],'FSEP')

    def test_diagnostics_hold_fixed_target_and_initialization_constant(self):
        with TemporaryDirectory() as folder:
            directory=Path(folder);self.screening_records(directory)
            plan=w_study.build_plan('diagnostics',directory,[4])
        fixed=[p for p in plan if p['config']['mode']=='fixed']
        searches=[p for p in plan if p['config']['mode']=='search']
        self.assertEqual(len(fixed),7)
        self.assertEqual(len(searches),2)
        for p in fixed:
            self.assertEqual(p['config']['model']['k'],32)
            self.assertEqual(p['config']['seed'],42)
            self.assertEqual(p['config']['trial']['p_test'],.95*.091)
        self.assertTrue(all(p['config']['trial']['p_test']=='ppt' for p in searches))

    def test_refinement_and_new_seeds_are_explicit(self):
        with TemporaryDirectory() as folder:
            directory=Path(folder);self.screening_records(directory)
            refined=w_study.build_plan('refinement',directory,[4])[0]['config']
            validation=w_study.build_plan('stability',directory,[4])
        self.assertEqual(refined['model']['k'],32)
        self.assertEqual(refined['fit']['phases'],[[.03,1000],[.003,1000],[.0003,500]])
        self.assertEqual(refined['fit']['lbfgs_steps'],1200)
        self.assertEqual([p['config']['seed'] for p in validation],[43,44])
        self.assertTrue(all(p['config']['fit']['residual_goal']==1e-9 for p in validation))


if __name__=='__main__':unittest.main()
