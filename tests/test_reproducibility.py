import copy
import json
from pathlib import Path
import tempfile
import unittest

from reproducibility.paper import (DEFAULT_MANIFEST, audit_manifest, check_asset,
                                   load_manifest, rerun_config, select_records,
                                   summary_rows, write_json)


class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path, cls.manifest = load_manifest()

    def test_exact_table_II_scan_and_nine_GHZ_subset(self):
        records = select_records(self.manifest, table='II')
        self.assertEqual(len(records), 50)
        self.assertEqual({n: sum(r['n'] == n for r in records) for n in range(7, 11)},
                         {7: 12, 8: 24, 9: 8, 10: 6})
        ghz9 = [r for r in records if r['n'] == 9 and r['state'] == 'GHZ']
        self.assertEqual({r['k_requested'] for r in ghz9}, {32, 64})
        self.assertTrue(all(r['original_settings']['lbfgs_steps'] == 1200 for r in ghz9))
        self.assertAlmostEqual(max(r['historical_lower'] for r in ghz9), .0038905392404806603)

    def test_all_archived_evidence_unchanged(self):
        self.assertEqual(audit_manifest()['status'], 'ok')

    def test_tampering_and_path_escape_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root/'data').write_bytes(b'changed')
            self.assertEqual(check_asset(root, dict(path='data', sha256='0'*64))['status'], 'hash_mismatch')
            with self.assertRaises(ValueError):
                check_asset(root, dict(path='../escape', sha256='0'*64))

    def test_no_implicit_full_rerun_or_arbitrary_record(self):
        with self.assertRaises(ValueError):
            select_records(self.manifest)
        with self.assertRaises(ValueError):
            select_records(self.manifest, ['typo'])

    def test_rerun_does_not_mutate_history_and_uses_visibility(self):
        source = next(r for r in self.manifest['records'] if r['id'] == 'I_N5_W')
        before = copy.deepcopy(source)
        config = rerun_config(source, 'new_results')
        self.assertEqual(config['trial']['p_test'], 1-source['noise_start'])
        override = rerun_config(source, 'new_results', 'ppt')
        self.assertEqual(override['trial']['p_test'], 'ppt')
        self.assertEqual(source, before)
        self.assertEqual(config['fit']['lbfgs_scale'], 1e6)

    def test_all_exported_configs_use_shared_entry_schema(self):
        from run import normalize_config
        for record in self.manifest['records']:
            config = normalize_config(rerun_config(record))
            self.assertEqual(config['model']['n'], record['n'])
            self.assertEqual(config['seed'], record['master_seed'])
            self.assertEqual(config['model']['structure'], record['structure'])

    def test_ambiguous_manuscript_rows_not_silently_selected(self):
        rows = summary_rows(self.manifest)
        ambiguous = [r for r in rows if r['candidate_count'] > 1 and r['table'] in ('III', 'IV', 'V')]
        self.assertEqual(len(ambiguous), 3)
        self.assertTrue(all(r['historical_lower'] is None for r in ambiguous))
        second = [r for r in rows if r['table'] == 'II']
        self.assertEqual(len(second), 16)
        ghz9 = next(r for r in second if r['n'] == 9 and r['state'] == 'GHZ')
        self.assertEqual(ghz9['full_scan_seconds'], 3068.285)
        self.assertAlmostEqual(ghz9['lower_over_ppt'], ghz9['historical_lower']*257)

    def test_outputs_cannot_overwrite_existing_file(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/'result.json'
            write_json(path, {'old': True})
            with self.assertRaises(FileExistsError):
                write_json(path, {'old': False})
            self.assertEqual(json.loads(path.read_text()), {'old': True})
