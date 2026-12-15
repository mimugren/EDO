"""Use the verified CFD orchestration with an explicit external numerical-source importer."""
import run_heightmap_cfd as runner
from make_external_heightmap_case import load_config, generate

if __name__ == '__main__':
    runner.load_config = load_config
    runner.generate = generate
    raise SystemExit(runner.main())
