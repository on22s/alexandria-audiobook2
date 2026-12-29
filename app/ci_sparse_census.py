"""Run the same unpinned tests against both checkouts of one scheduled commit."""
from pathlib import Path
import sys

from local_unit_shards import run_git
from unit_test_sharding import parse_shard_spec
from verify_release import CI_UNIT_SHARD_TIMEOUT_SECONDS, run_ci_workers


def run_census(full, sparse, shard):
    if run_git(full, 'rev-parse', 'HEAD') != run_git(sparse, 'rev-parse', 'HEAD'):
        raise ValueError('Census checkouts have different commits')
    identities = {}
    failed = []
    for arm, root in (('full', full), ('sparse', sparse)):
        print(f'Checking {arm} checkout', flush=True)
        try:
            # Both arms must meet the exact shard inventory with zero skips,
            # zero runtime accesses and a successful exit from each worker.
            report = run_ci_workers(root / 'app', shard, 4, CI_UNIT_SHARD_TIMEOUT_SECONDS,
                                    clean_ci=True, census=arm)
        except RuntimeError as error:
            print(f'{arm} checkout failed: {error}', file=sys.stderr)
            failed.append(arm)
        else:
            identities[arm] = sorted(report['test_ids'])
    if failed:
        raise RuntimeError(f'Census failed on {", ".join(failed)}')
    if identities['full'] != identities['sparse']:
        raise ValueError('Full and sparse test inventories differ')
    print(f"Both checkouts ran the same {len(identities['full'])} tests.")


if __name__ == '__main__':
    run_census(Path(__file__).resolve().parent.parent, Path(sys.argv[1]).resolve(), parse_shard_spec(sys.argv[2]))
