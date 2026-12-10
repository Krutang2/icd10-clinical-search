import argparse
import os

from pyserini.index.lucene import LuceneIndexReader

import common


def build(codes_file=common.CODES_FILE, collection_dir=common.COLLECTION_DIR, index_dir=common.INDEX_DIR,
          threads=4, overwrite=False):
    codes = common.load_codes(codes_file)
    common.write_collection(codes, collection_dir)
    common.build_index(collection_dir, index_dir, threads, overwrite)

    reader = LuceneIndexReader(index_dir)
    nD = reader.stats()["documents"]
    if(nD != len(codes)): #every code has to make it in, nothing more nothing less
        raise RuntimeError(f"index has {nD} docs but the codes file has {len(codes)} codes")
    return nD


def main(argv=None):
    parser = argparse.ArgumentParser(description="build the icd-10-cm lucene index")
    parser.add_argument("--codes", default=common.CODES_FILE)
    parser.add_argument("--collection", default=common.COLLECTION_DIR)
    parser.add_argument("--index", default=common.INDEX_DIR)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    nD = build(args.codes, args.collection, args.index, args.threads, args.overwrite)
    index_dir = os.path.abspath(args.index)
    if(index_dir.startswith(common.ROOT+os.sep)): #relative path if its inside the repo
        index_dir = os.path.relpath(index_dir, common.ROOT)
    print(f"indexed {nD} documents into {index_dir}")


if __name__ == "__main__":
    main()
