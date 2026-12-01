"""One isolated process per frozen noise_v1 verification; never import JAX."""
import hashlib
import json
from pathlib import Path
import sys


def main():
    manifest_path = Path(sys.argv[1]).resolve()
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    record = next(r for r in manifest['records'] if r['id'] == sys.argv[2])
    for asset in [record['checkpoint'], *manifest['historical_verifier'].values()]:
        path = (root / asset['path']).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Asset escapes reproduction directory')
        if hashlib.sha256(path.read_bytes()).hexdigest() != asset['sha256']:
            raise ValueError('Historical asset hash changed: ' + str(path))
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / 'historical' / 'verifier'))
    from noise_certify import certify_noise_checkpoint
    result = certify_noise_checkpoint(root / record['checkpoint']['path'])
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
