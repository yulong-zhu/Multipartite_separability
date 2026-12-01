"""Input conventions shared by the target-state definitions."""
import operator


def qubit_count(n):
    """Accept an integer number of qubits, never silently truncate a float."""
    if isinstance(n, bool):
        raise ValueError('n must be a positive integer')
    try:
        n = operator.index(n)
    except TypeError as exc:
        raise ValueError('n must be a positive integer') from exc
    if n < 1:
        raise ValueError('n must be a positive integer')
    return n
