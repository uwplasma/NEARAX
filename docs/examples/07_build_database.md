# Build a near-axis database

Run `JAX_ENABLE_X64=true python examples/07_build_database.py` from the repository
root. The script writes a CSV table and a scatter plot under `examples/output/`.
Change the grid, axis, pressure and current at the top of the script.

The grid varies $\bar\eta$ and $B_{2c}$ at fixed axis. Each row reports the
squared weighted $B_{20}$ residual and its derivative with respect to
$\bar\eta$ at fixed $B_{2c}$. The compiled calculation differentiates the
continuous loss before applying any selection filters.

Cases keep their input index, with $B_{2c}$ varying fastest. Changing the batch
size preserves these IDs. Only one batch of solutions is needed at a time.
The final batch repeats the last input to avoid recompilation, then drops
the extra results. The host retains all summary rows, including rejected cases.

A valid row requires both solves to converge and the reported metrics to be
finite. The example selects valid rows with maximum elongation at most 3,
singular radius at least 0.08 m and positive near-axis $r^2 D_{\rm Merc}$.
These illustrative filters do not certify finite-radius stability. Check radial
validity and resolution before using candidates in an equilibrium calculation.

```{literalinclude} ../../examples/07_build_database.py
:language: python
:caption: examples/07_build_database.py
```
