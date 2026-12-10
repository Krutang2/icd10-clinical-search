import argparse
import os
import time

import numpy as np

import common

MODEL_NAME = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
DIM = 768


def cache_paths(embeddings_dir=common.EMBEDDINGS_DIR):
    npy_path = os.path.join(embeddings_dir, "sapbert_icd10cm_2026.npy")
    ids_path = os.path.join(embeddings_dir, "sapbert_icd10cm_2026_ids.txt")
    return npy_path, ids_path


def dense_available(): #torch only imported in here so tier 1 never needs it
    try:
        import torch
        import transformers #just checks it imports
        return True
    except Exception:
        return False


def pick_device():
    import torch
    if(torch.backends.mps.is_available()):
        return "mps"
    if(torch.cuda.is_available()):
        return "cuda"
    return "cpu"


def load_encoder(model_name=MODEL_NAME, device=None, batch_size=128, max_length=64):
    import torch
    from transformers import AutoModel, AutoTokenizer

    if(device == None):
        device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    model.eval()

    def encode(texts):
        texts = list(texts)
        if(len(texts) == 0):
            return np.zeros((0, DIM), dtype=np.float32)
        out = []
        with torch.no_grad():
            for st in range(0, len(texts), batch_size):
                bT = texts[st:st+batch_size]
                toks = tokenizer(bT, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
                toks = {key: val.to(device) for key, val in toks.items()}
                cls = model(**toks).last_hidden_state[:, 0] #cls pooling like the sapbert paper
                out.append(cls.float().cpu().numpy())
        vecs = np.concatenate(out, axis=0).astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (vecs/norms).astype(np.float32)

    return encode


def load_or_build_doc_embeddings(codes, encode, npy_path, ids_path, rebuild=False):
    docids = list(codes)
    if(rebuild == False and os.path.exists(npy_path) and os.path.exists(ids_path)):
        cI = []
        with open(ids_path, "r", encoding="utf-8") as f:
            for line in f:
                if(line.rstrip("\n") != ""):
                    cI.append(line.rstrip("\n"))
        if(cI == docids):
            matrix = np.load(npy_path)
            if(matrix.ndim == 2 and matrix.shape[0] == len(docids)):
                return docids, matrix.astype(np.float32)

    folder = os.path.dirname(os.path.abspath(npy_path)) #cache missing or stale so encode it all again
    os.makedirs(folder, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(ids_path)), exist_ok=True)
    start = time.time()
    matrix = np.asarray(encode([codes[c] for c in docids]), dtype=np.float32)
    np.save(npy_path, matrix)
    with open(ids_path, "w", encoding="utf-8") as f:
        for code in docids:
            f.write(code+"\n")
    print(f"encoded {len(docids)} descriptions in {time.time() - start:.1f}s -> {npy_path}")
    return docids, matrix


def dense_search(query_vec, docids, matrix, k=1000):
    scores = matrix @ np.asarray(query_vec, dtype=matrix.dtype)
    n = len(docids)
    if(k >= n):
        iL = list(range(n))
    else:
        part = np.argpartition(-scores, k-1)[:k]
        kth = scores[part].min()
        iL = list(np.nonzero(scores >= kth)[0]) #kth score can tie w/ stuff outside so take all >= it
    iL.sort(key=lambda i: (-float(scores[i]), docids[i]))
    res = []
    for i in iL[:k]:
        res.append((docids[i], float(scores[i])))
    return res


def dense_search_all(queries, encode, docids, matrix, k=1000):
    run = {}
    if(len(queries) == 0):
        return run
    qV = encode([q["query"] for q in queries]) #one encode call for every query
    for i in range(len(queries)):
        run[queries[i]["qid"]] = dense_search(qV[i], docids, matrix, k=k)
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(description="sapbert dense retrieval over icd-10-cm descriptions")
    parser.add_argument("--build", action="store_true", help="build (or load) the embedding cache")
    parser.add_argument("--rebuild", action="store_true", help="re-encode even if the cache looks fine")
    parser.add_argument("--query", default=None, help="search one query and print the top k")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--codes", default=common.CODES_FILE)
    parser.add_argument("--embeddings-dir", default=common.EMBEDDINGS_DIR)
    args = parser.parse_args(argv)

    if(not args.build and not args.rebuild and args.query == None):
        parser.error("give --build, --rebuild or --query")
    if(dense_available() == False):
        print("torch/transformers not installed, dense retrieval skipped")
        return

    codes = common.load_codes(args.codes)
    npy_path, ids_path = cache_paths(args.embeddings_dir)
    encode = load_encoder()
    start = time.time()
    docids, matrix = load_or_build_doc_embeddings(codes, encode, npy_path, ids_path, rebuild=args.rebuild)
    if(args.build or args.rebuild):
        print(f"embeddings shape {matrix.shape}, {time.time() - start:.1f}s")

    if(args.query != None):
        qvec = encode([args.query])[0]
        for code, score in dense_search(qvec, docids, matrix, k=args.k):
            print(f"{common.format_code(code)}\t{score:.4f}\t{codes[code]}")


if __name__ == "__main__":
    main()
