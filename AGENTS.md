# Paper source maintenance

The source of truth is now the visible `separability/*.py` package. The root
`00_开始.ipynb` imports those modules; never synchronize notebook cells back into
`.runtime`. This replaces the earlier notebook-as-source layout at the user's request.

Keep NumPy 1.26.3, SciPy 1.11.4, QuTiP 5.0.0a2 and the original root `.venv`.
The paper training stack is JAX/JAXlib 0.5.3 and Optax 0.2.8 in x64 mode.
The independent certificate uses NumPy only and always applies paper Eq. (14).
Do not substitute tighter, unpublished-in-this-version bounds in the default path.

Preserve `.runtime` historical records/frozen verifier hashes and `archive` originals.
New calculations belong in unique directories below `results/`. Never overwrite
certificates. Preserve the upstream license and attribution notice.

Validate reduced losses against independent dense expressions, and certificates
against known states/invalid records. Run `python -m unittest discover -s tests -v`.
