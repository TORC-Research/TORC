"""Reconstruct a matched sample from public RAID training data.
Each pair uses variants that already exist in RAID. No operation is applied here.
Both reference and future scoring use the original language-model benchmark splits.
Preserve all source rows in private storage. Do not distribute the text or keys.
"""

from pathlib import Path
import argparse, csv, hashlib, json, time, collections, random, unicodedata, re
import numpy as np, pandas as pd
from transformers import AutoTokenizer
from benchmark import rows as original_rows, SPLITS
from human import entries
from surface import flatten

TRAIN_SHA = "52f04ceebc126064e68fbd22d8b736964065745464f4bfd52e488150b49f84e4"
DOMAINS = (
    "news",
    "books",
    "wiki",
    "abstracts",
    "reddit",
    "recipes",
    "poetry",
    "reviews",
)
SEED = 742711


def clean(t):
    s = unicodedata.normalize("NFKC", t or "")
    return " ".join(re.sub("[\u200b\u200c\u200d\ufeff]", "", s).casefold().split())


def oldrows():
    keys = list(SPLITS) + ["X_ar", "X_es", "X_fr", "X_zh", "E_all"]
    out = {k: original_rows(NTS, k) for k in keys}
    out["L_essay"] = [
        dict(generation=t) for name, texts in entries(ESSAYS) for t in texts
    ]
    if sum(map(len, out.values())) != 34579:
        raise ValueError("wrong input population")
    return out


def csv_rows(path):
    csv.field_size_limit(16 * 2**20)
    with path.open("r", encoding="utf-8", newline="") as f:
        z = csv.reader(f, strict=True)
        assert next(z) == [
            "id",
            "adv_source_id",
            "source_id",
            "model",
            "decoding",
            "repetition_penalty",
            "attack",
            "domain",
            "title",
            "prompt",
            "generation",
        ]
        for i, row in enumerate(z):
            if len(row) != 11:
                raise ValueError((i, len(row)))
            yield row


def expected_meta():
    old = oldrows()
    titles = {clean(r.get("title")) for task in old.values() for r in task} - {""}
    prompts = {clean(r.get("prompt")) for task in old.values() for r in task} - {""}
    ids = {}
    for split in ["R_dev", "R_test"]:
        for i, r in enumerate(old[split]):
            k = r["id"].removeprefix(r["domain"] + "-")
            assert len(k) == 36 and k not in ids
            ids[k] = (split, i, r)
    assert len(ids) == 8000
    return titles, prompts, ids


def scan():
    t = time.perf_counter()
    titles, prompts, ids = expected_meta()
    rng = random.Random(SEED)
    srcs = {}
    records = []
    known = collections.Counter()
    invalid = collections.Counter()
    sizes = collections.Counter()
    excluded = collections.defaultdict(set)
    csvfile = TRAIN
    if csvfile.stat().st_size != 11779491051:
        raise ValueError("wrong RAID file length")
    with csvfile.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != TRAIN_SHA:
            raise ValueError("wrong RAID version")
    tic = time.perf_counter()
    for j, rec in enumerate(csv_rows(csvfile)):
        uid, parent, sid, gen, dec, rep, attack, domain, title, prompt, text = rec
        if domain not in DOMAINS:
            raise ValueError(domain)
        if not sid or not uid or not parent or not gen or not attack:
            raise ValueError(("null fields", j))
        sizes[domain] += 1
        if uid in ids:
            split, i, r = ids[uid]
            known[uid] += 1
            records.append(
                dict(
                    split=split,
                    row=i,
                    key=uid,
                    source=sid,
                    parent=parent,
                    domain=domain,
                    match_domain=r["domain"] == domain,
                    match_text=r["generation"].strip() == text.strip(),
                    match_label=bool(r["task_level2"]) == (gen != "human"),
                    match_title=clean(r.get("title")) == clean(title),
                    match_attack=r["note"].split(",")[0] == "attack(" + attack + ")",
                )
            )
            excluded[sid].add("id")
        if sid not in srcs:
            srcs[sid] = [domain, set(), set(), {}, {}]
        dom, tt, pp, h, m = srcs[sid]
        assert dom == domain
        if title and title not in tt:
            u = clean(title)
            if u in titles:
                excluded[sid].add("title")
            tt.add(title)
        if prompt and prompt not in pp:
            u = clean(prompt)
            if u in prompts:
                excluded[sid].add("prompt")
            pp.add(prompt)
        if not text.strip():
            invalid[(domain, gen, attack)] += 1
        if gen == "human":
            if attack in h:
                raise ValueError(
                    ("multiple human passages for same source and view", j)
                )
            h[attack] = [uid, parent]
        else:
            bucket = m.setdefault(attack, [0])
            bucket[0] += 1
            if rng.randrange(bucket[0]) == 0:
                bucket[1:] = [uid, parent, gen]
        if j % 500000 == 0:
            print(
                "source rows",
                j,
                "families",
                len(srcs),
                "mapped",
                len(records),
                "seconds",
                round(time.perf_counter() - tic, 1),
                flush=True,
            )
    print(
        "totals",
        dict(sizes),
        "old ids",
        len(records),
        "dup ids",
        sum(x != 1 for x in known.values()),
        "empty",
        sum(invalid.values()),
        flush=True,
    )
    dest = R / "index"
    dest.mkdir(parents=True, exist_ok=False)
    z = pd.DataFrame(records).sort_values(["split", "row"])
    z.to_csv(dest / "family_lookup.csv", index=False)
    print("matching", z.filter(like="match_").sum().to_dict(), flush=True)
    print(
        "titles",
        collections.Counter(len(x[1]) for x in srcs.values()).most_common(5),
        "prompts",
        collections.Counter(len(x[2]) for x in srcs.values()).most_common(5),
    )
    coverage = collections.Counter()
    table = []
    with (dest / "candidates.jsonl").open("x") as out:
        for sid, (dom, tt, pp, h, m) in sorted(srcs.items()):
            if sid in excluded:
                for reason in excluded[sid]:
                    coverage[reason] += 1
                continue
            if "none" not in h or "none" not in m:
                coverage["missing_parent"] += 1
                continue
            common = sorted(set(h) & set(m))
            pick = rng.choice(common)
            key = dict(
                sid=sid,
                domain=dom,
                tt=sorted(set(map(clean, tt)) - {""}),
                pp=sorted(set(map(clean, pp)) - {""}),
                attack=pick,
                h=h[pick],
                m=m[pick][1:],
                num_attacks=len(common),
                n_options=m[pick][0],
            )
            table.append([dom, len(common), len(key["tt"]), len(key["pp"])])
            out.write(json.dumps(key, ensure_ascii=False) + "\n")
    df = pd.DataFrame(table, columns=["domain", "n_views", "n_titles", "n_prompts"])
    print(
        "eligible for further checks",
        df.groupby("domain").size().to_dict(),
        coverage,
        flush=True,
    )
    check = dict(
        total=sum(sizes.values()),
        domain=dict(sizes),
        empty_generations=sum(invalid.values()),
        old_mapping=len(records),
        matching={k: int(x) for k, x in z.filter(like="match_").sum().items()},
        n_sources=len(srcs),
        excluded=dict(coverage),
        phase_one=df.groupby("domain").size().to_dict(),
        duration=time.perf_counter() - t,
    )
    (dest / "summary.json").write_text(json.dumps(check, indent=2))
    assert len(known) == 8000 and max(known.values()) == 1
    assert (
        z[["match_text", "match_label", "match_domain", "match_title", "match_attack"]]
        .all()
        .all()
    )
    (dest / "complete").write_text("all 8000 original records map uniquely\n")


def tokens(tk, seq):
    result = []
    for i in range(0, len(seq), 384):
        q = tk(
            seq[i : i + 384],
            return_attention_mask=False,
            return_token_type_ids=False,
            max_length=512,
            truncation=True,
        )
        assert len(q["input_ids"]) == len(seq[i : i + 384])
        result.extend(np.asarray(a, dtype="<i4").tobytes() for a in q["input_ids"])
    return result


def material():
    src = R / "index"
    assert (src / "complete").is_file()
    cases = [json.loads(l) for l in (src / "candidates.jsonl").read_text().splitlines()]
    byid = {k: r["sid"] for r in cases for k in r["h"] + r["m"][:2]}
    print("prepare", len(cases), len(byid), flush=True)
    hits = {}
    tic = time.perf_counter()
    for i, row in enumerate(csv_rows(TRAIN)):
        if row[0] in byid:
            assert byid[row[0]] == row[2] and row[0] not in hits
            hits[row[0]] = row
        if i % 1000000 == 0:
            print(
                "matches", i, len(hits), round(time.perf_counter() - tic, 1), flush=True
            )
    assert set(hits) == set(byid)
    dest = R / "chosen_inputs.jsonl"
    with dest.open("x") as out:
        for key in sorted(hits):
            out.write(json.dumps(hits[key], ensure_ascii=False) + "\n")
    print("mapped all", len(hits), flush=True)


def exact():
    candidates = [
        json.loads(l) for l in (R / "index/candidates.jsonl").read_text().splitlines()
    ]
    hits = {
        x[0]: x for x in (json.loads(l) for l in (R / "chosen_inputs.jsonl").open())
    }
    old = oldrows()
    tk = AutoTokenizer.from_pretrained(
        F, local_files_only=True, trust_remote_code=False
    )
    original = set()
    prev = set()
    for k, rows in old.items():
        originals = [r["generation"] for r in rows]
        original.update(clean(t) for t in originals)
        prev.update(tokens(tk, originals))
        if k in SPLITS:
            prev.update(tokens(tk, [flatten(text) for text in originals]))
    print(
        "old normalized texts and retained sequences",
        len(original),
        len(prev),
        flush=True,
    )
    strings = {k: raw[-1].strip() for k, raw in hits.items()}
    keys = sorted(strings)
    enc = dict(zip(keys, tokens(tk, [strings[k] for k in keys]), strict=True))
    print("encoded", len(enc), flush=True)
    parent = {r["sid"]: r["sid"] for r in candidates}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def fit(a, b):
        a = find(a)
        b = find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    memory = {}
    why = collections.defaultdict(set)
    for r in candidates:
        uid = r["sid"]
        terms = [("title", t) for t in r["tt"]] + [("prompt", p) for p in r["pp"]]
        for k in set(r["h"] + r["m"][:2]):
            text = clean(strings[k])
            vec = enc[k]
            if len(vec) < 8 or not text:
                why[uid].add("too_short")
            if text in original:
                why[uid].add("old_text")
            if vec in prev:
                why[uid].add("old_prefix")
            terms.extend([("clean", text), ("retained", vec)])
        for key, value in terms:
            if value:
                fit(uid, memory.setdefault((key, value), uid))
        for typ in ("h", "m"):
            a, b = r[typ][:2]
            assert hits[a][1] == b and hits[b][0] == hits[b][1] and hits[b][6] == "none"
            assert hits[a][2] == hits[b][2] == uid
            assert hits[a][3] == hits[b][3] and (hits[a][3] == "human") == (typ == "h")
            assert hits[a][6] == r["attack"] and hits[a][7] == r["domain"]
    reason = {k: len(v) for k, v in why.items()}
    reasons = collections.Counter(x for v in why.values() for x in v)
    blocked = set(find(x) for x in reason)
    groups = collections.defaultdict(list)
    for r in candidates:
        groups[find(r["sid"])].append(r)
    rng = random.Random(SEED)
    rows = collections.defaultdict(list)
    for k in sorted(groups):
        if k in blocked:
            continue
        entry = rng.choice(groups[k])
        rows[entry["domain"]].append(entry)
    assert set(rows) == set(DOMAINS)
    names = {d: len(rows[d]) for d in DOMAINS}
    per = min(384, min(names.values()) // 2)
    print(
        "reasons",
        dict(reasons),
        "groups",
        len(groups),
        "blocked",
        len(blocked),
        "support",
        names,
        "main size",
        per,
        flush=True,
    )
    if per < 1:
        raise ValueError("no support")
    dest = R / "panel"
    dest.mkdir(exist_ok=False)

    def output_file(chosen, stem):
        metadata = []
        alltext = []
        tokens_list = []
        for ix, r in enumerate(chosen):
            for label, key in [(0, "h"), (1, "m")]:
                uid = r[key][0 if stem == "matched" else 1]
                doc = hits[uid]
                metadata.append(
                    dict(
                        row=len(metadata),
                        pair=ix,
                        id=uid,
                        family=r["sid"],
                        component=find(r["sid"]),
                        domain=r["domain"],
                        model=doc[3],
                        decoding=doc[4],
                        repeat=doc[5],
                        attack=doc[6],
                        machine=label,
                    )
                )
                alltext.append(strings[uid])
                tokens_list.append(np.frombuffer(enc[uid], dtype="<i4"))
        meta = pd.DataFrame(metadata)
        assert len(meta) == 16 * per and meta.component.nunique() == 8 * per
        assert meta.groupby(["domain", "machine"]).size().eq(per).all()
        assert meta.groupby("pair").attack.nunique().eq(1).all()
        assert meta.id.is_unique and all(2 <= len(item) <= 512 for item in tokens_list)
        assert not original.intersection(map(clean, alltext))
        assert not prev.intersection(x.tobytes() for x in tokens_list)
        meta.to_csv(dest / f"{stem}_key.csv", index=False, mode="x")
        (dest / f"{stem}_texts.json").write_text(
            json.dumps(alltext, ensure_ascii=False)
        )
        np.savez(
            dest / f"{stem}_inputs.npz",
            ids=np.concatenate(tokens_list),
            offset=np.r_[0, np.cumsum(list(map(len, tokens_list)))],
        )
        print(stem, len(meta), meta.attack.value_counts().to_dict(), flush=True)
        print(
            "machines",
            meta.query("machine==1").model.value_counts().to_dict(),
            flush=True,
        )

    primary = []
    spare = []
    for d in DOMAINS:
        rng.shuffle(rows[d])
        primary += rows[d][:per]
        spare += rows[d][per:]
    assert not set(find(x["sid"]) for x in primary) & set(find(x["sid"]) for x in spare)
    (R / "reserved_ids.txt").write_text("\n".join(r["sid"] for r in spare) + "\n")
    output_file(primary, "matched")
    output_file(primary, "parent")
    out = dict(
        seed=SEED,
        source_candidates=len(candidates),
        components=len(groups),
        excluded=dict(reasons),
        blocked=len(blocked),
        eligible=names,
        domains=len(DOMAINS),
        pairs_per_domain=per,
        retained_pairs=len(primary),
        spare=len(spare),
        old_input_overlap=0,
        old_normalized_overlap=0,
    )
    (dest / "manifest.json").write_text(json.dumps(out, indent=2))


def make_order(P):
    tk = AutoTokenizer.from_pretrained(
        F, local_files_only=True, trust_remote_code=False
    )
    assert (P / "manifest.json").exists()
    raw = []
    index = []
    lengths = []
    unique = {}
    vectors = []
    for stem in ["matched", "parent"]:
        z = np.load(P / (stem + "_inputs.npz"), allow_pickle=False)
        texts = json.loads((P / (stem + "_texts.json")).read_text())
        assert (
            len(texts) + 1 == len(z["offset"])
            and z["offset"][0] == 0
            and z["offset"][-1] == len(z["ids"])
        )
        seq = []
        for x, a, b in zip(texts, z["offset"][:-1], z["offset"][1:]):
            ids = z["ids"][a:b]
            k = tuple(ids.tolist())
            assert tk(
                x,
                return_attention_mask=False,
                return_token_type_ids=False,
                truncation=True,
                max_length=512,
            )["input_ids"] == list(k)
            if k not in unique:
                unique[k] = len(raw)
                raw.append(x)
                vectors.append(ids)
                lengths.append(len(ids))
            seq.append(unique[k])
        index.append(seq)
        print(stem, len(seq), len(set(seq)), len(unique), flush=True)
    perm = np.random.default_rng(774205).permutation(len(raw))
    ids = np.concatenate([vectors[k] for k in perm])
    remap = np.argsort(perm)[np.array(index)]
    ptr = np.r_[0, np.cumsum(np.array(lengths)[perm])]
    assert ptr[-1] == len(ids) and (np.diff(ptr) >= 2).all()
    assert np.array_equal(np.unique(remap), np.arange(len(raw)))
    with (P / "unlabeled_inputs.npz").open("xb") as f:
        np.savez(f, ids=ids, offset=ptr)
    with (P / "unlabeled_inputs.json").open("x") as f:
        json.dump([raw[i] for i in perm], f)
    with (P / "mapping.npz").open("xb") as f:
        np.savez(f, matched=remap[0], parent=remap[1])
    print(
        "validated sequences", len(raw), "length", np.percentile(lengths, [0, 50, 100])
    )


def main():
    global NTS, ESSAYS, TRAIN, F, R
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("nts", "essays", "train", "model", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    a = p.parse_args()
    NTS, ESSAYS, TRAIN, F, R = a.nts, a.essays, a.train, a.model, a.output
    if not __debug__:
        raise RuntimeError("please run without -O")
    if not all(d.is_dir() for d in (NTS, ESSAYS, F)):
        raise FileNotFoundError("check asset roots")
    R.mkdir(parents=True, exist_ok=False)
    scan()
    material()
    exact()
    make_order(R / "panel")
    want = json.loads(
        (Path(__file__).resolve().parents[1] / "protocols/sample.json").read_text()
    )
    got = json.loads((R / "panel/manifest.json").read_text())
    assert got == want, (got, want)


if __name__ == "__main__":
    main()
