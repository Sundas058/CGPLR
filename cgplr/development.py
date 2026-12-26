import math
import random
from types import SimpleNamespace

def split_source(dataset, role, seed=42):
    rows = sorted(dataset.train)
    ids = sorted({r[1] for r in rows})
    if len(ids) < 5:
        raise ValueError('at least five source identities required')
    random.Random(seed).shuffle(ids)
    a = math.ceil(0.6 * len(ids))
    b = a + math.floor(0.2 * len(ids))
    groups = dict(fit=set(ids[:a]), adapt=set(ids[a:b]), validate=set(ids[b:]))
    query, gallery = ([], [])
    for pid in sorted(groups['validate']):
        members = [r for r in rows if r[1] == pid]
        cameras = sorted({r[2] for r in members})
        if len(cameras) < 2:
            continue
        query.append(min((r for r in members if r[2] == cameras[0]), key=lambda r: r[0]))
        gallery.extend((r for r in members if r[2] != cameras[0]))
    if not query or not gallery:
        raise ValueError('validation requires cross-camera identities')
    train = [r for r in rows if r[1] in groups['fit' if role == 'fit' else 'adapt']]
    view = SimpleNamespace(train=train, query=query, gallery=gallery)
    manifest = dict(seed=seed, role=role, identities={k: sorted(v) for k, v in groups.items()}, query_filenames=[r[0] for r in query], gallery_filenames=[r[0] for r in gallery])
    return (view, manifest)

def select_configuration(results):
    order = {'A': 0, 'B': 1, 'C': 2}
    grouped = {}
    for row in results:
        grouped.setdefault(row['candidate'], []).append(row)
    if set(grouped) != set(order):
        raise ValueError('A, B and C results required')
    seeds = None
    ranked = []
    for name, rows in grouped.items():
        current = {r['seed'] for r in rows}
        if len(rows) != 5 or len(current) != 5 or (seeds is not None and current != seeds):
            raise ValueError('five paired seeds required')
        seeds = current
        n = len(rows)
        ranked.append((-sum((r['mAP'] for r in rows)) / n, -sum((r['R1'] for r in rows)) / n, sum((r['seconds'] for r in rows)) / n, order[name], name))
    return min(ranked)[-1]
