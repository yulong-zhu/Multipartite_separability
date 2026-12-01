"""Eq. (1): explicit admissible partition families defining S_P.

Qubits are labelled 0..N-1 in code (1..N in the paper). A convex mixture
may use a different admissible partition in every term. Finer partitions
are omitted when their product states are already represented by a coarser
allowed partition. Such omission preserves the full convex structure set.
"""
from __future__ import annotations
import itertools
import operator


def _integer(value, label):
    if isinstance(value, bool):
        raise ValueError(f'{label} must be an integer')
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f'{label} must be an integer') from exc


def canonical_partition(partition, n):
    n = _integer(n, 'n')
    groups = tuple(sorted(tuple(sorted(_integer(q, 'qubit label') for q in block))
                          for block in partition))
    flat = [q for block in groups for q in block]
    if not groups or any(not block for block in groups) or sorted(flat) != list(range(n)):
        raise ValueError('A partition must contain each qubit 0..n-1 exactly once')
    return groups


def all_partitions(n):
    """Generate each labelled set partition once by restricted growth."""
    n = _integer(n, 'n')
    if n < 1:
        raise ValueError('n must be positive')

    def visit(q, groups):
        if q == n:
            yield tuple(tuple(block) for block in groups)
            return
        for index in range(len(groups)):
            groups[index].append(q)
            yield from visit(q + 1, groups)
            groups[index].pop()
        groups.append([q])
        yield from visit(q + 1, groups)
        groups.pop()

    yield from visit(0, [])


def bipartitions(n):
    """Each unordered nontrivial bipartition, with qubit 0 on the first side."""
    n = _integer(n, 'n')
    if n < 2:
        raise ValueError('Bipartitions require n >= 2')
    for mask in range(2**(n - 1) - 1):
        left = (0,) + tuple(q for q in range(1, n) if mask & (1 << (q - 1)))
        right = tuple(q for q in range(n) if q not in left)
        yield left, right


def _allowed(sizes, kind, value):
    if kind == 'HPROD':
        return max(sizes) <= value
    if kind == 'TOUGHNESS':
        return min(sizes) <= value
    if kind == 'SQUARE':
        return sum(size * size for size in sizes) <= value
    raise ValueError(kind)


def _maximal(sizes, kind, value):
    for i, j in itertools.combinations(range(len(sizes)), 2):
        merged = [size for index, size in enumerate(sizes) if index not in (i, j)]
        merged.append(sizes[i] + sizes[j])
        if _allowed(merged, kind, value):
            return False
    return True


def make_spec(n, kind='FSEP', value=None, cut=None, partitions=None, max_partitions=2048):
    """Return a JSON-compatible, explicit definition of the requested S_P.

    FSEP: full separability. BSEP: convex hull over all bipartitions.
    KPART: at least value blocks. HPROD: maximum block size <= value.
    TOUGHNESS: minimum block size <= value. SQUARE: sum(block_size^2) <= value.
    FIXED, PATTERN and CUSTOM define a cut, all cuts with chosen block sizes,
    and an explicit partition family, respectively. FBSEP (an intersection
    over cuts) is intentionally not interpreted as a convex-hull family.
    """
    n = _integer(n, 'n')
    if not 2 <= n <= 10:
        raise ValueError('This implementation accepts 2..10 qubits')
    max_partitions = _integer(max_partitions, 'max_partitions')
    if max_partitions < 1:
        raise ValueError('max_partitions must be positive')
    if not isinstance(kind, str):
        raise ValueError('kind must be a structure name')
    kind = kind.upper()
    if kind == 'FSEP':
        selected = [tuple((q,) for q in range(n))]
        rule = 'convex hull of single-qubit product states'
    elif kind == 'BSEP':
        selected = list(bipartitions(n))
        rule = 'convex hull over ALL bipartitions; mixture terms may use different cuts'
    elif kind == 'KPART':
        value = _integer(value, 'value')
        if not 1 <= value <= n:
            raise ValueError('KPART requires 1 <= value <= n')
        selected = [p for p in all_partitions(n) if len(p) == value]
        rule = 'at least value blocks; exactly-value partitions generate the same convex set'
    elif kind in ('HPROD', 'TOUGHNESS', 'SQUARE'):
        value = _integer(value, 'value')
        lower, upper = (n, n * n) if kind == 'SQUARE' else (1, n)
        if not lower <= value <= upper:
            raise ValueError(f'{kind} requires {lower} <= value <= {upper}')
        selected = []
        for partition in all_partitions(n):
            sizes = [len(block) for block in partition]
            if _allowed(sizes, kind, value) and _maximal(sizes, kind, value):
                selected.append(partition)
        rule = {'HPROD': 'max block size <= value',
                'TOUGHNESS': 'min block size <= value',
                'SQUARE': 'sum of squared block sizes <= value'}[kind]
    elif kind == 'FIXED':
        if cut is None:
            raise ValueError('FIXED requires an explicit partition in cut')
        selected = [canonical_partition(cut, n)]
        rule = 'separability across this one fixed partition'
    elif kind == 'PATTERN':
        if value is None:
            raise ValueError('PATTERN requires a list of block sizes')
        value = sorted(_integer(size, 'block size') for size in value)
        if not value or min(value) < 1 or sum(value) != n:
            raise ValueError('PATTERN sizes must be positive and sum to n')
        selected = [p for p in all_partitions(n) if sorted(map(len, p)) == value]
        rule = 'convex hull over all labelled partitions with this exact block-size pattern'
    elif kind == 'CUSTOM':
        if partitions is None:
            raise ValueError('CUSTOM requires an explicit nonempty partition family')
        selected = sorted(set(canonical_partition(p, n) for p in partitions))
        rule = 'convex hull over the explicitly saved partition family'
    else:
        raise ValueError(f'Unknown structure {kind!r}; FBSEP is an intersection, not BSEP')
    selected = [canonical_partition(p, n) for p in selected]
    if not selected or len(selected) > max_partitions:
        raise ValueError(f'{len(selected)} partitions is outside budget 1..{max_partitions}')
    return dict(n=n, kind=kind, value=value, rule=rule,
                partitions=[[list(block) for block in p] for p in selected])


def validate_spec(spec):
    """Rebuild the declared family and reject missing, extra or forged cuts."""
    if not isinstance(spec, dict):
        raise ValueError('Structure specification must be a dictionary')
    try:
        saved = spec['partitions']
        if not isinstance(saved, (list, tuple)) or not saved:
            raise ValueError('Saved partition family must be nonempty')
        kind = spec['kind'].upper()
        expected = make_spec(spec['n'], kind, spec.get('value'),
                             cut=saved[0] if kind == 'FIXED' else None,
                             partitions=saved if kind == 'CUSTOM' else None,
                             max_partitions=max(2048, len(saved)))
        canonical = [[list(block) for block in canonical_partition(p, expected['n'])]
                     for p in saved]
        if canonical != expected['partitions']:
            raise ValueError('Saved partitions do not match the declared structure')
        return expected
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError('Malformed structure specification') from exc


def permutation_invariant(spec):
    """Check closure of P under adjacent swaps, generators of all permutations.

    This is a sufficient, literal family check for the full permutation average
    in Eqs. (9)-(13). A custom list with redundant refinements may fail even if
    its convex hull happens to be invariant; such an average is not assumed.
    """
    spec = validate_spec(spec)
    n = spec['n']
    family = {canonical_partition(p, n) for p in spec['partitions']}
    for q in range(n - 1):
        for partition in family:
            swapped = [[q + 1 if label == q else q if label == q + 1 else label
                        for label in block] for block in partition]
            if canonical_partition(swapped, n) not in family:
                return False
    return True
