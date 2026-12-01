"""Independent identities for target states, partition families and references."""
import copy
import unittest
import numpy as np
from separability.states import pure_state, state_basis
from separability.structures import make_spec, validate_spec, permutation_invariant
from separability.metrics import ppt_reference, ghz_exact_threshold, coverage_ratio


class DomainTests(unittest.TestCase):
    def test_targets_and_stabilizer_bases(self):
        for n in (2, 3, 4, 5):
            for name in ('GHZ', 'W', 'Dicke', 'Cluster'):
                ket = pure_state(n, name)
                self.assertAlmostEqual(np.vdot(ket, ket).real, 1)
                basis = state_basis(n, name)
                if basis is not None:
                    np.testing.assert_allclose(basis[:, 0], ket, atol=1e-14)
                    np.testing.assert_allclose(basis.conj().T @ basis, np.eye(2**n), atol=1e-14)
            np.testing.assert_array_equal(pure_state(n, 'W'), pure_state(n, 'Dicke', 1))

    def test_cluster_independent_cz_construction(self):
        for n in (2, 3, 5):
            direct = np.ones(2**n, dtype=complex) / np.sqrt(2**n)
            for label in range(2**n):
                bits = [(label >> (n - 1 - q)) & 1 for q in range(n)]
                for q in range(n - 1):
                    if bits[q] and bits[q + 1]:
                        direct[label] *= -1
            np.testing.assert_array_equal(pure_state(n, 'Cluster'), direct)

    def test_structure_equivalences(self):
        self.assertEqual(make_spec(5, 'SQUARE', 13)['partitions'], make_spec(5, 'HPROD', 3)['partitions'])
        self.assertEqual(len(make_spec(5, 'KPART', 4)['partitions']), 10)
        self.assertEqual(len(make_spec(5, 'BSEP')['partitions']), 15)
        for kind, value in [('FSEP', None), ('BSEP', None), ('KPART', 3), ('HPROD', 2),
                            ('TOUGHNESS', 1), ('SQUARE', 11), ('PATTERN', [3, 2])]:
            spec = make_spec(5, kind, value)
            self.assertEqual(validate_spec(spec), spec)
            self.assertTrue(permutation_invariant(spec))
        self.assertFalse(permutation_invariant(make_spec(3, 'FIXED', cut=[[0], [1, 2]])))

    def test_reject_invalid_or_forged_structure(self):
        spec = make_spec(4, 'BSEP')
        forged = copy.deepcopy(spec)
        forged['partitions'].pop()
        with self.assertRaises(ValueError):
            validate_spec(forged)
        for kwargs in [dict(n=3.2), dict(n=3, kind='KPART', value=1.5),
                       dict(n=3, kind='FIXED', cut=[[0], [0, 1]]),
                       dict(n=3, kind='CUSTOM', partitions=[]), dict(n=3, kind='FBSEP')]:
            with self.assertRaises(ValueError):
                make_spec(**kwargs)

    def test_reference_bounds(self):
        for n in (2, 3, 4, 5):
            for name in ('GHZ', 'Cluster'):
                self.assertAlmostEqual(ppt_reference(pure_state(n, name))['p_ppt'],
                                       1 / (1 + 2**(n - 1)), places=14)
            self.assertAlmostEqual(ghz_exact_threshold(n), 1 / (1 + 2**(n - 1)))
        product = np.zeros(8); product[0] = 1
        self.assertEqual(ppt_reference(product)['p_ppt'], 1.)
        self.assertEqual(coverage_ratio(.1, .2), .5)


if __name__ == '__main__':
    unittest.main()
