"""Independent checks of Appendix B enclosures and invalid-record rejection."""
import json
import math
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

from separability import intervals as iv
from separability.certification import certify, load_record, interval_ensemble, target_density
from separability.structures import make_spec


def write_record(path, factors, name='GHZ', p=.2, symmetry='none', spec=None, weights=None, m=-1):
    n = sum(len(b) for b in spec['partitions'][0]) if spec else len(factors[0])
    spec = spec or make_spec(n, 'FSEP')
    r = factors[0][0].shape[0]
    fields = dict(format_version='paper_v1', n=n, name=name, excitations=m, p=p,
                  symmetry=symmetry, terms_per_partition=r, spec_json=json.dumps(spec),
                  weights_rational=np.ones(r*len(factors)) if weights is None else weights)
    for pi, row in enumerate(factors):
        for bi, raw in enumerate(row):
            fields[f'factor_{pi}_{bi}'] = raw
    np.savez(path, **fields)


class IntervalTests(unittest.TestCase):
    def test_fraction_enclosures(self):
        values = [.1, -.3, math.pi, 1.e-200, 1.e100]
        for a in values:
            for b in values:
                qa, qb = Fraction.from_float(a), Fraction.from_float(b)
                for enclosed, exact in ((iv.add(iv.point(a), iv.point(b)), qa+qb),
                                        (iv.mul(iv.point(a), iv.point(b)), qa*qb),
                                        (iv.div(iv.point(a), iv.point(b)), qa/qb)):
                    if np.all(np.isfinite(enclosed)):
                        self.assertLessEqual(Fraction.from_float(float(enclosed[0])), exact)
                        self.assertGreaterEqual(Fraction.from_float(float(enclosed[1])), exact)

    def test_constant_encloses_exact_sqrt(self):
        for n in range(2,11):
            D = 2**n
            low, high = iv.sqrt(iv.point(D*(D*D-1)))
            exact_square = D*(D*D-1)
            self.assertLessEqual(Fraction.from_float(float(low))**2, exact_square)
            self.assertGreaterEqual(Fraction.from_float(float(high))**2, exact_square)


class CertificateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)/'record.npz'

    def tearDown(self):
        self.temp.cleanup()

    def test_exact_fraction_state_is_inside_dense_enclosure(self):
        # Fractions provide an independent exact calculation of every entry.
        raw = [np.array([[[.1,.2],[.3,-.4]]]),
               np.array([[[.7,-.2],[-.1,.5]]])]
        write_record(self.path,[raw],p=.2)
        rec = load_record(self.path)
        interval = interval_ensemble(rec)
        projectors = []
        for block in raw:
            z = [(Fraction.from_float(float(a)),Fraction.from_float(float(b))) for a,b in block[0]]
            norm = sum(a*a+b*b for a,b in z)
            projectors.append([[(a*c+b*d, b*c-a*d) for c,d in z] for a,b in z])
            projectors[-1] = [[(a/norm,b/norm) for a,b in row] for row in projectors[-1]]
        for row in range(4):
            for col in range(4):
                a,b = projectors[0][row//2][col//2]
                c,d = projectors[1][row%2][col%2]
                exact = (a*c-b*d,a*d+b*c)
                for component in (0,1):
                    low,high = interval[component]
                    self.assertLessEqual(Fraction.from_float(float(low[row,col])),exact[component])
                    self.assertGreaterEqual(Fraction.from_float(float(high[row,col])),exact[component])

    def test_known_two_qubit_boundary_decomposition(self):
        # Equal mixture: |00>, |11>, |++>, |-->, |+i,-i>, |-i,+i>.
        # Its exact rational projectors give (|Phi+><Phi+|)/3 + I/6.
        z0 = np.array([[1,0],[0,1],[1,1],[1,-1],[1,1j],[1,-1j]],complex)
        z1 = np.array([[1,0],[0,1],[1,1],[1,-1],[1,-1j],[1,1j]],complex)
        factors = [[np.stack((z.real,z.imag),axis=-1) for z in (z0,z1)]]
        for symmetry in ('none','stabilizer'):
            write_record(self.path, factors, p=1/3, symmetry=symmetry)
            methods = ('dense','compressed') if symmetry == 'stabilizer' else ('dense',)
            for method in methods:
                result = certify(self.path,method)
                self.assertLessEqual(result['certified_lower'], 1/3)
                self.assertGreater(result['certified_lower'], 1/3-1.e-12)
                self.assertLess(result['residual_frobenius_upper'], 1.e-13)
                self.assertEqual(result['selected_bound'], 'paper_eq14_generic')

    def test_compressed_and_dense_residuals_for_four_targets(self):
        rng = np.random.default_rng(149)
        factors = [[rng.normal(size=(4,2,2)) for _ in range(3)]]
        weights = rng.random(4)
        for name, symmetry, m in [('GHZ','stabilizer',-1),('Cluster','stabilizer',-1),
                                  ('W','orbit',1),('Dicke','orbit',2)]:
            write_record(self.path,factors,name=name,symmetry=symmetry,m=m,weights=weights)
            dense, compact = certify(self.path,'dense'), certify(self.path,'compressed')
            self.assertAlmostEqual(dense['residual_frobenius_upper'],
                                   compact['residual_frobenius_upper'],places=12)
            self.assertAlmostEqual(dense['certified_lower'],compact['certified_lower'],places=12)

    def test_noncontiguous_grouped_partition_and_twirl(self):
        rng = np.random.default_rng(27)
        spec = make_spec(3,'FIXED',cut=((0,2),(1,)))
        factors = [[rng.normal(size=(2,4,2)),rng.normal(size=(2,2,2))]]
        # Validate full matrix enclosure against a separate numerical tensor construction.
        for symmetry in ('none','stabilizer'):
            write_record(self.path,factors,p=.1,symmetry=symmetry,spec=spec)
            rec = load_record(self.path)
            enclosed = interval_ensemble(rec)
            sig = np.zeros((8,8),complex)
            for t in range(2):
                z = [f[t,:,0]+1j*f[t,:,1] for f in factors[0]]
                z = [x/np.linalg.norm(x) for x in z]
                ket = np.kron(z[0],z[1]).reshape((2,2,2)).transpose(0,2,1).reshape(8)
                sig += np.outer(ket,ket.conj())/2
            if symmetry == 'stabilizer':
                from separability.states import state_basis
                basis = state_basis(3,'GHZ')
                sig = (basis*np.diag(basis.conj().T@sig@basis)[None,:])@basis.conj().T
            self.assertTrue(np.all(sig.real >= enclosed[0][0]-2.e-16))
            self.assertTrue(np.all(sig.real <= enclosed[0][1]+2.e-16))
            self.assertTrue(np.all(sig.imag >= enclosed[1][0]-2.e-16))
            self.assertTrue(np.all(sig.imag <= enclosed[1][1]+2.e-16))
            self.assertGreaterEqual(certify(self.path)['certified_lower'],0)

    def test_saved_block_and_qubit_order_cannot_be_silently_normalized(self):
        zero = np.array([[[1.,0.],[0.,0.]]])
        one = np.array([[[0.,0.],[1.,0.]]])
        # Equal dimensions do not reveal this error: these factors describe
        # |10> in the saved [1], [0] order, but |01> after silent sorting.
        reversed_blocks = make_spec(2, 'FSEP')
        reversed_blocks['partitions'] = [[[1], [0]]]
        write_record(self.path, [[zero, one]], spec=reversed_blocks)
        with self.assertRaisesRegex(ValueError, 'order must be canonical'):
            load_record(self.path)

        # Coordinates |01> on block [2,0] mean q2=0, q0=1. Sorting the
        # labels to [0,2] without permuting coordinates changes |100> to |001>.
        block01 = np.zeros((1,4,2), dtype=np.float64)
        block01[0,1,0] = 1.
        reversed_qubits = make_spec(3, 'FIXED', cut=((0,2), (1,)))
        reversed_qubits['partitions'] = [[[2,0], [1]]]
        write_record(self.path, [[block01, zero]], spec=reversed_qubits)
        with self.assertRaisesRegex(ValueError, 'order must be canonical'):
            certify(self.path)

    def test_saved_partition_family_order_cannot_be_reassigned(self):
        spec = make_spec(3, 'BSEP')
        spec['partitions'].reverse()
        rng = np.random.default_rng(45)
        factors = [[rng.normal(size=(1, 2**len(block), 2)) for block in partition]
                   for partition in spec['partitions']]
        write_record(self.path, factors, spec=spec)
        with self.assertRaisesRegex(ValueError, 'Saved partitions do not match'):
            load_record(self.path)

    def test_canonical_saved_factors_keep_their_labelled_state(self):
        zero = np.array([[[1.,0.],[0.,0.]]])
        one = np.array([[[0.,0.],[1.,0.]]])
        block10 = np.zeros((1,4,2), dtype=np.float64)
        block10[0,2,0] = 1.
        examples = [
            (make_spec(2, 'FSEP'), [[one, zero]], 2),  # |10>
            (make_spec(3, 'FIXED', cut=((0,2), (1,))), [[block10, zero]], 4),
        ]
        for spec, factors, index in examples:
            with self.subTest(structure=spec['kind']):
                write_record(self.path, factors, spec=spec)
                rec = load_record(self.path)
                self.assertEqual(rec['spec']['partitions'], spec['partitions'])
                exact = np.zeros((2**rec['n'], 2**rec['n']))
                exact[index,index] = 1.
                enclosed = interval_ensemble(rec)
                self.assertTrue(np.all(exact >= enclosed[0][0]))
                self.assertTrue(np.all(exact <= enclosed[0][1]))
                self.assertEqual(certify(self.path)['status'], 'certified')

    def test_rejects_invalid_weights_factors_and_symmetry(self):
        rng = np.random.default_rng(1)
        factors = [[rng.normal(size=(2,2,2)) for _ in range(3)]]
        for weights in (np.array([1.,-1.]),np.array([0.,0.]),np.array([np.inf,1.])):
            write_record(self.path,factors,weights=weights)
            with self.assertRaises((ValueError,ArithmeticError)):
                certify(self.path)
        factors[0][1][0] = 0
        write_record(self.path,factors)
        with self.assertRaises(ArithmeticError):
            certify(self.path)
        spec = make_spec(3,'FIXED',cut=((0,1),(2,)))
        grouped = [[rng.normal(size=(2,4,2)),rng.normal(size=(2,2,2))]]
        write_record(self.path,grouped,name='W',m=1,symmetry='orbit',spec=spec)
        with self.assertRaises(ValueError):
            certify(self.path)

    def test_missing_fields_and_inexact_dtype_casts_are_rejected(self):
        rng = np.random.default_rng(51)
        factors = [[rng.normal(size=(2,2,2)) for _ in range(2)]]
        write_record(self.path,factors)
        with np.load(self.path) as f:
            valid = {key: f[key] for key in f.files}
        for missing in ('p','weights_rational','factor_0_1'):
            fields = {key:value for key,value in valid.items() if key != missing}
            np.savez(self.path,**fields)
            with self.assertRaises(ValueError):
                certify(self.path)
        for field, value in [('weights_rational', np.array([2**63+1,1],dtype=np.uint64)),
                             ('p', np.asarray(.2,dtype=np.float32)),
                             ('factor_0_0', factors[0][0].astype(np.float32))]:
            fields = dict(valid)
            fields[field] = value
            np.savez(self.path,**fields)
            with self.assertRaises(ValueError):
                certify(self.path)


if __name__ == '__main__':
    unittest.main()
