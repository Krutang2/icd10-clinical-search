import os
import sys

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if(SRC not in sys.path):
    sys.path.insert(0, SRC)

import pytest

import common

TOY_DOCS = { #3 doc toy collection, the hand worked numbers use exactly this
    "D1": "acute heart failure",
    "D2": "chronic heart failure",
    "D3": "acute kidney failure",
}


@pytest.fixture
def make_index(tmp_path):
    count = [0] #never touches the real indexes/ folder

    def _make(docs):
        count[0] += 1
        coll = tmp_path / f"coll{count[0]}"
        idx = tmp_path / f"index{count[0]}"
        common.write_collection(docs, str(coll))
        common.build_index(str(coll), str(idx), overwrite=True)
        return str(idx)

    return _make


@pytest.fixture(scope="session")
def toy_index(tmp_path_factory):
    base = tmp_path_factory.mktemp("toy")
    common.write_collection(TOY_DOCS, str(base/"coll"))
    common.build_index(str(base/"coll"), str(base/"index"), overwrite=True)
    return str(base/"index")
