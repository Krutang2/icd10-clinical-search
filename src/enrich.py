import argparse
import os
import re
import xml.etree.ElementTree as ET

import common

TABULAR_XML = os.path.join(common.DATA_DIR, "icd10cm_tabular_2026.xml")
INDEX_XML = os.path.join(common.DATA_DIR, "icd10cm_index_2026.xml")
VARIANTS = ["tabular", "full"] #tabular = tabular terms only, full = tabular + index paths


def clean(text):
    return re.sub(r"\s+", " ", text).strip()


def node_text(node):
    if(node == None):
        return ""
    return clean(" ".join(node.itertext())) #title + nemod together


def dedup(terms):
    seen = set()
    out = []
    for t in terms:
        key = t.lower()
        if(t and key not in seen): #case insensitive, first spelling wins
            seen.add(key)
            out.append(t)
    return out


def parse_tabular(xml_path=TABULAR_XML):
    root = ET.parse(xml_path).getroot()
    tabular = {}

    def walk(diag, aT):
        code = diag.findtext("name", "").strip().replace(".", "")
        own = []
        for tag in ("inclusionTerm", "includes"):
            for block in diag.findall(tag):
                for note in block.findall("note"):
                    own.append(node_text(note))
        oL = []
        for t in own:
            if(t):
                oL.append(t)
        own = oL
        entry = tabular.setdefault(code, {"own": [], "inherited": []})
        entry["own"] += own
        entry["inherited"] += aT #every ancestor's terms, not just the parent
        for child in diag.findall("diag"):
            walk(child, aT+own)

    for chapter in root.iter("chapter"):
        for section in chapter.findall("section"):
            for diag in section.findall("diag"):
                walk(diag, [])
    return tabular


def norm_words(text):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def plain_title(node):
    t = node.find("title")
    if(t == None):
        return ""
    return clean(t.text or "") #no nemod, for matching see targets


def node_codes(node):
    out = []
    for tag in ("code", "manif"):
        for c in node.findall(tag):
            if(c.text and c.text.strip()):
                out.append(c.text.strip())
    return out


def parse_index(xml_path, billable_codes):
    billable = set(billable_codes)
    children = {}
    for c in billable: #prefix -> billable codes under it, for stuff like S52.5-
        for n in range(3, len(c)):
            children.setdefault(c[:n], []).append(c)

    def to_billable(raw):
        c = raw.replace(".", "").rstrip("-").upper()
        if(c in billable):
            return [c]
        kids = children.get(c, [])
        if(len(kids) == 1): #partial code only counts if theres just one code under it
            return kids
        return []

    root = ET.parse(xml_path).getroot()
    nodes = []
    mBF = {}

    def walk(node, path):
        p = path+[node_text(node.find("title"))]
        nodes.append((" ".join(x for x in p if x), node))
        for child in node.findall("term"):
            walk(child, p)

    for letter in root.findall("letter"):
        for main in letter.findall("mainTerm"):
            first = plain_title(main).split(",")[0]
            mBF.setdefault(norm_words(first), []).append(main)
            walk(main, [])
    #print(len(nodes), len(mBF)) #debug 2

    def find_child(parent, want):
        w = norm_words(want)
        for child in parent.findall("term"):
            if(norm_words(plain_title(child)).startswith(w)):
                return child
        return None

    def resolve(target):
        parts = []
        for x in target.split(","):
            if(x.strip()):
                parts.append(x.strip())
        if(len(parts) == 0):
            return None
        for main in mBF.get(norm_words(parts[0]), []): #"Infarct, myocardium" -> Infarct then myocardium
            node = main
            for i in range(1, len(parts)):
                node = find_child(node, parts[i])
                if(node == None):
                    break
            if(node != None):
                return node
        return None

    iT = {}
    nSee = 0
    nRes = 0
    for text, node in nodes:
        raws = node_codes(node)
        for raw in raws:
            for c in to_billable(raw):
                iT.setdefault(c, []).append(text)
        see = node.find("see")
        if(see != None and len(raws) == 0):
            nSee += 1
            target = resolve(node_text(see))
            if(target == None or not node_codes(target)):
                continue
            nRes+=1
            for raw in node_codes(target):
                for c in to_billable(raw):
                    iT.setdefault(c, []).append(text)
    print(f"see pointers resolved: {nRes} of {nSee}")
    return iT


def tabular_terms(code, tabular):
    for n in range(len(code), 2, -1): #7th char codes like S52502A arent diag nodes, use longest prefix
        entry = tabular.get(code[:n])
        if(entry != None):
            return entry["own"]+entry["inherited"]
    return []


def build_enriched_docs(codes, tabular, index_terms, variant):
    if(variant not in VARIANTS):
        raise ValueError(f"unknown variant {variant}")
    docs = {}
    for code, desc in codes.items():
        extra = tabular_terms(code, tabular)
        if(variant == "full"):
            extra = extra+index_terms.get(code, [])
        terms = dedup([desc]+extra)
        docs[code] = " ; ".join(terms)
    return docs


def enriched_index_dir(variant):
    return os.path.join(common.INDEXES_DIR, "icd10cm_2026_enriched_"+variant)


def enriched_collection_dir(variant):
    return os.path.join(common.INDEXES_DIR, "collection_icd10cm_2026_enriched_"+variant)


def load_all(codes_file=common.CODES_FILE, tabular_xml=TABULAR_XML, index_xml=INDEX_XML):
    codes = common.load_codes(codes_file)
    tabular = parse_tabular(tabular_xml)
    index_terms = parse_index(index_xml, codes)
    return codes, tabular, index_terms


def build(variants, threads=4, overwrite=False):
    from pyserini.index.lucene import LuceneIndexReader

    codes, tabular, index_terms = load_all()
    before = sum(len(d.split()) for d in codes.values())/len(codes)
    print(f"billable codes: {len(codes)}, avg words per doc before: {before:.1f}")
    for variant in variants:
        docs = build_enriched_docs(codes, tabular, index_terms, variant)
        nX = 0
        for c in codes:
            if(docs[c] != codes[c]):
                nX = nX+1
        after = sum(len(d.split()) for d in docs.values())/len(docs)
        cDir = enriched_collection_dir(variant)
        index_dir = enriched_index_dir(variant)
        common.write_collection(docs, cDir)
        common.build_index(cDir, index_dir, threads, overwrite)
        nDocs = LuceneIndexReader(index_dir).stats()["documents"]
        if(nDocs != len(codes)):
            raise RuntimeError(f"{variant} index has {nDocs} docs but the codes file has {len(codes)} codes")
        print(f"[{variant}] indexed {nDocs} documents into {os.path.relpath(index_dir, common.ROOT)}")
        print(f"[{variant}] codes with extra text: {nX} of {len(codes)}, avg words per doc: {after:.1f}")


def show(code, variants):
    codes, tabular, index_terms = load_all()
    code = code.replace(".", "").upper()
    if(code not in codes):
        raise SystemExit(f"{code} is not a billable code")
    for variant in variants:
        docs = build_enriched_docs({code: codes[code]}, tabular, index_terms, variant)
        print(f"[{variant}] {common.format_code(code)}: {docs[code]}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="build enriched documents + indexes from the cdc tabular/index xml")
    parser.add_argument("--build", action="store_true", help="write the enriched collections and build the indexes")
    parser.add_argument("--variant", choices=VARIANTS, help="only this variant (default both)")
    parser.add_argument("--show", metavar="CODE", help="print the enriched text of one code")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    variants = [args.variant] if args.variant else VARIANTS
    if(args.show):
        show(args.show, variants)
    elif(args.build):
        build(variants, args.threads, args.overwrite)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
