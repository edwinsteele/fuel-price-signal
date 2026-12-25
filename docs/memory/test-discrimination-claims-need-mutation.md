---
name: test-discrimination-claims-need-mutation
description: A claim that a test catches X, or that code is this way because of Y, is never executed — run the mutation, and clear __pycache__ around it.
metadata:
  type: feedback
---

Prose claims survive review because nothing executes them. PR #361 shipped three wrong ones
beside correct code, such as "this test fails if anyone reintroduces the second mechanism"
(it didn't) and "three of these cases fail" (five did).

- **"This test catches X":** write it only after running the mutation. Read the count from
  pytest's summary line, not from a `tail -n` that truncates the FAILED list. If the claim
  carries a number, put the mutation command beside it.
- **"X is this way because Y":** ask what would fail if Y were false. If nothing would,
  delete the sentence or attach the measurement.

**Clear `__pycache__` between the mutation and the restore.** CPython validates bytecode on
(mtime, size), so a same-length edit restored within the same second leaves a stale `.pyc`:
the source reads correct while pytest runs the mutant. The tell is an assertion message
quoting a value that isn't in the file. The reverse also happens: a mutation that never took
effect looks like a test that doesn't discriminate.
`find . -name __pycache__ -type d -exec rm -rf {} +`, or use a mutated value of a different
length.
