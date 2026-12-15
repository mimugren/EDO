"""Controlled short restarts to compare pressure linear solvers on identical saved fields.
Diagnostic only: these runs are not full-pipeline validation results.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
from openfoam import ROOT, run
from summarize_basic_case import pressure_diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--iterations', type=int, default=300)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.name):
        parser.error('Invalid diagnostic name')
    if args.iterations < 1:
        parser.error('iterations must be positive')
    source = args.source.resolve()
    latest = max((p.name for p in source.iterdir() if p.is_dir() and p.name.isdigit()), key=int)
    destination = ROOT/'runs'/args.name
    destination.mkdir()
    results = []
    for label, solver, cap in [('gamg_100', 'GAMG', 100), ('gamg_1000', 'GAMG', 1000), ('pcg_100', 'PCG', 100)]:
        case = destination/label
        case.mkdir()
        for folder in ('constant', 'system', latest):
            shutil.copytree(source/folder, case/folder)
        control = case/'system/controlDict'
        text = control.read_text(encoding='utf-8')
        text = re.sub(r'startFrom\s+startTime;', 'startFrom latestTime;', text)
        text = re.sub(r'endTime\s+\d+;', f'endTime {int(latest)+args.iterations};', text)
        text = text.replace('writeInterval 100;', 'writeInterval 10;')
        control.write_text(text, encoding='utf-8')
        solution = case/'system/fluid/fvSolution'
        text = solution.read_text(encoding='utf-8')
        def pressure_block(match):
            body = match[2]
            body = re.sub(r'\bsolver\s+\w+;', f'solver {solver};', body)
            body = re.sub(r'\bmaxIter\s+\d+;', f'maxIter {cap};', body)
            body = re.sub(r'\b(?:smoother|preconditioner)\s+\w+;',
                          'preconditioner DIC;' if solver == 'PCG' else 'smoother DIC;', body)
            return match[1] + body + match[3]
        text, replacements = re.subn(r'(\bp_rgh\s*\{)([^{}]*)(\})', pressure_block, text)
        if replacements != 1:
            raise ValueError('Expected exactly one explicit p_rgh solver block')
        solution.write_text(text, encoding='utf-8')
        provenance = {'source': str(source), 'restart_iteration': int(latest), 'requested_additional_iterations': args.iterations,
                      'kind': 'controlled_restart_diagnostic', 'solver': solver, 'maxIter': cap}
        (case/'diagnostic.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
        log = case/'logs/solver.log'
        code = run('chtMultiRegionSimpleFoam', [], case, log, timeout=300)
        record = {**provenance, 'exit_code': code, 'case': str(case)}
        if code == 0:
            record['pressure'] = pressure_diagnostics(log.read_text(encoding='utf-8'), text)
            record['actual_additional_iterations'] = record['pressure']['solves_total']
            record['elapsed_seconds'] = json.loads(log.with_suffix('.log.json').read_text(encoding='utf-8'))['elapsed_seconds']
        results.append(record)
        (destination/'comparison.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
        print(json.dumps(record, indent=2), flush=True)
    return 0 if all(r['exit_code'] == 0 for r in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
