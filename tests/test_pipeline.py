"""Regression checks for pipeline rejection and honest residual reporting."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import openfoam
from run_pipeline import check_mesh, load_config
from summarize_basic_case import pressure_diagnostics
from make_basic_case import generate


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def config(self, **changes):
        config = dict(schema_version=1, refine=1, iterations=2000,
                      step_timeout_seconds=3600, require_pressure_target=False)
        config.update(changes)
        path = self.root/'config.json'
        path.write_text(json.dumps(config), encoding='utf-8')
        return path

    def test_bad_config_rejected_before_case_creation(self):
        for changes in ({'iterations': 250}, {'iterations': 100}, {'refine': True},
                        {'require_pressure_target': 'false'}, {'gpu': True}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                load_config(self.config(**changes))

    def test_default_config(self):
        self.assertEqual(load_config(self.config())['iterations'], 2000)

    def test_mesh_content_and_cell_count_required(self):
        path = self.root/'mesh.log'
        for content in ('cells: 23600\nFailed 1 mesh checks.\n', 'cells: 1\nMesh OK.\n'):
            path.write_text(content, encoding='utf-8')
            with self.assertRaises(RuntimeError):
                check_mesh(path, 23600)
        path.write_text('cells: 23600\nMesh OK.\n', encoding='utf-8')
        check_mesh(path, 23600)

    def test_pressure_targets_are_read_from_case(self):
        solution = 'p_rgh { tolerance 1e-9; relTol 0.01; maxIter 100; }'
        log = 'Solving for p_rgh, Initial residual = 2.85e-9, Final residual = 2.23e-9, No Iterations 100'
        result = pressure_diagnostics(log, solution)
        self.assertFalse(result['last_target_met'])
        self.assertTrue(result['last_hit_iteration_cap'])
        self.assertTrue(pressure_diagnostics(log, solution.replace('1e-9', '1e-8'))['last_target_met'])

    def test_relative_target_counts_even_above_absolute(self):
        result = pressure_diagnostics(
            'Solving for p_rgh, Initial residual = 1e-3, Final residual = 1e-6, No Iterations 4',
            'p_rgh { tolerance 1e-9; relTol 0.01; maxIter 100; }')
        self.assertTrue(result['last_target_met'])
        self.assertFalse(result['last_absolute_target_met'])
        self.assertFalse(result['last_hit_iteration_cap'])

    def test_earlier_pressure_failure_is_not_hidden_by_final_pass(self):
        log = ('Solving for p_rgh, Initial residual = 3e-9, Final residual = 2e-9, No Iterations 100\n'
               'Solving for p_rgh, Initial residual = 2e-9, Final residual = 8e-10, No Iterations 3')
        result = pressure_diagnostics(log, 'p_rgh { solver PCG; tolerance 1e-9; relTol 0.01; maxIter 100; }')
        self.assertTrue(result['last_target_met'])
        self.assertFalse(result['all_targets_met'])
        self.assertEqual(result['solves_missing_target'], 1)
        self.assertEqual(result['solves_hitting_iteration_cap'], 1)
        self.assertEqual(result['solver'], 'PCG')

    def test_missing_pressure_history_fails(self):
        with self.assertRaises(ValueError):
            pressure_diagnostics('End', 'p_rgh { tolerance 1e-9; relTol 0.01; maxIter 100; }')

    def test_timeout_saved_with_nonzero_exit(self):
        executable = self.root/'fake.exe'
        executable.touch()
        log = self.root/'timeout.log'
        with patch.object(openfoam, 'BIN', self.root), patch.object(openfoam.subprocess, 'run',
                side_effect=subprocess.TimeoutExpired('fake', 1)):
            self.assertEqual(openfoam.run('fake', [], log=log, timeout=1), 124)
        self.assertEqual(json.loads(log.with_suffix('.log.json').read_text())['exit_code'], 124)

    def test_existing_log_preserved(self):
        (self.root/'fake.exe').touch()
        log = self.root/'existing.log'
        log.write_text('original')
        with patch.object(openfoam, 'BIN', self.root), self.assertRaises(FileExistsError):
            openfoam.run('fake', [], log=log)
        self.assertEqual(log.read_text(), 'original')

    def test_parallel_rejected(self):
        with self.assertRaises(ValueError):
            openfoam.run('chtMultiRegionSimpleFoam', ['-parallel'])

    def test_unsaved_end_iteration_rejected(self):
        with self.assertRaises(ValueError):
            generate(self.root/'case', 1, 250, False)
        self.assertFalse((self.root/'case').exists())


if __name__ == '__main__':
    unittest.main()
