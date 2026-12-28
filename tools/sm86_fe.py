"""Materialize the isolated 310 W benchmark profile. Does not open a port or run a model."""
import argparse
from hashlib import sha256
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
PINS = {
    'lane134.py': '7920109c61df0b3315bb3a03f9e9b14dac9c23d853f44e9ba01079d7157609f1',
    'lane_bench.py': 'c98ea8f230b32cb6ecc0f2397c1bd56a74988107a9c2dbcea389f9466b49c920',
}
EDITS = {
    'lane134.py': [('"2048"', '"1536"'), ('else 128)', 'else 32)')],
    'lane_bench.py': [('from lane134 import', 'from fe_lane134 import')],
}


def prepare(dest):
    dest.mkdir(parents=True)
    for filename, edits in EDITS.items():
        data = (ROOT / filename).read_bytes()
        if sha256(data).hexdigest() != PINS[filename]:
            raise ValueError('Expected the lane134-v1 benchmark tools')
        text = data.decode()
        for old, new in edits:
            if text.count(old) != 1:
                raise ValueError(old)
            text = text.replace(old, new)
        (dest / ('fe_' + filename)).write_text(text)
    for filename in ['four_clients.py', 'swarm_bench.py', 'assets.py']:
        shutil.copyfile(ROOT / filename, dest / filename)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    prepare(parser.parse_args().out.resolve())
