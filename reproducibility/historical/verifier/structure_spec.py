"""Explicit qubit partitions; no optimizer or literature threshold imports."""
from __future__ import annotations
import itertools
import json


def canonical_partition(partition, n):
    groups = tuple(sorted((tuple(sorted(int(q) for q in g)) for g in partition)))
    flat = [q for g in groups for q in g]
    if any(not g for g in groups) or sorted(flat) != list(range(n)):
        raise ValueError(f"A partition must contain each qubit 0..{n-1} exactly once")
    return groups


def all_partitions(n):
    """Each labelled set partition once (restricted growth recursion)."""
    def visit(q, groups):
        if q == n:
            yield tuple(tuple(g) for g in groups)
            return
        for i in range(len(groups)):
            groups[i].append(q)
            yield from visit(q + 1, groups)
            groups[i].pop()
        groups.append([q])
        yield from visit(q + 1, groups)
        groups.pop()
    yield from visit(0, [])


def bipartitions(n):
    """Put qubit 0 in the first block to remove complement duplicates."""
    for mask in range(2 ** (n - 1) - 1):
        a = (0,) + tuple(q for q in range(1, n) if mask & (1 << (q - 1)))
        b = tuple(q for q in range(n) if q not in a)
        yield (a, b)


def _allowed(sizes, kind, value):
    if kind == 'HPROD':
        return max(sizes) <= value
    if kind == 'TOUGHNESS':
        return min(sizes) <= value
    if kind == 'SQUARE':
        return sum(s*s for s in sizes) <= value
    raise ValueError(kind)


def _maximal(sizes, kind, value):
    # If an allowed merging exists, this finer partition adds no new states
    # to the convex hull of the maximal allowed partitions.
    for i, j in itertools.combinations(range(len(sizes)), 2):
        merged = [s for t, s in enumerate(sizes) if t not in (i, j)]
        merged.append(sizes[i] + sizes[j])
        if _allowed(merged, kind, value):
            return False
    return True


def make_spec(n, kind='FSEP', value=None, cut=None, partitions=None,
              max_partitions=2048):
    n = int(n)
    if not 2 <= n <= 10:
        raise ValueError('This implementation accepts 2..10 qubits; large grouped cases can be expensive')
    kind = kind.upper()
    if kind == 'FSEP':
        selected = [tuple((q,) for q in range(n))]
        rule = 'convex hull of single-qubit product states'
    elif kind == 'BSEP':
        selected = list(bipartitions(n))
        rule = 'convex hull over ALL bipartitions; different mixture terms may use different cuts'
    elif kind == 'KPART':
        value = int(value)
        if not 1 <= value <= n:
            raise ValueError('KPART requires 1 <= value <= n')
        selected = [p for p in all_partitions(n) if len(p) == value]
        rule = 'at least value product blocks; exactly-value partitions generate the same convex set'
    elif kind in ('HPROD', 'TOUGHNESS', 'SQUARE'):
        value = int(value)
        lo, hi = (n, n*n) if kind == 'SQUARE' else (1, n)
        if not lo <= value <= hi:
            raise ValueError(f'{kind} requires {lo} <= value <= {hi}')
        selected = []
        for p in all_partitions(n):
            sizes = [len(g) for g in p]
            if _allowed(sizes, kind, value) and _maximal(sizes, kind, value):
                selected.append(p)
        rule = {'HPROD': 'max block size <= value',
                'TOUGHNESS': 'min block size <= value',
                'SQUARE': 'sum of squared block sizes <= value'}[kind]
    elif kind == 'FIXED':
        if cut is None:
            raise ValueError('FIXED requires cut, e.g. ((0,), (1,2))')
        selected = [canonical_partition(cut, n)]
        rule = 'separability across this one fixed partition'
    elif kind == 'PATTERN':
        sizes = sorted(int(s) for s in value)
        if not sizes or min(sizes) < 1 or sum(sizes) != n:
            raise ValueError('PATTERN sizes must be positive and sum to n')
        value = sizes
        selected = [p for p in all_partitions(n) if sorted(map(len, p)) == sizes]
        rule = 'convex hull of all labelled partitions with this exact block-size pattern'
    elif kind == 'CUSTOM':
        if not partitions:
            raise ValueError('CUSTOM requires an explicit nonempty partition list')
        selected = sorted(set(canonical_partition(p, n) for p in partitions))
        rule = 'convex hull over the explicitly saved partition family'
    else:
        raise ValueError(f'Unknown structure {kind}; FBSEP is an intersection handled by search_case')
    selected = [canonical_partition(p, n) for p in selected]
    if not selected or len(selected) > max_partitions:
        raise ValueError(f'{len(selected)} partitions exceeds max_partitions={max_partitions}; adjust the explicit resource budget')
    return dict(n=n, kind=kind, value=value, rule=rule,
                partitions=[[list(g) for g in p] for p in selected])


def validate_spec(spec):
    """Reconstruct the declared mathematical family; reject forged labels."""
    spec = json.loads(json.dumps(spec))
    p = spec['partitions']
    expected = make_spec(spec['n'], spec['kind'], spec.get('value'),
                         cut=p[0] if spec['kind'] == 'FIXED' else None,
                         partitions=p if spec['kind'] == 'CUSTOM' else None,
                         max_partitions=max(2048, len(p)))
    if p != expected['partitions']:
        raise ValueError('Saved partitions do not match the declared structure')
    return expected
