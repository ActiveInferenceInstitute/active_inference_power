# Worked case for plan a seeded policy power replay

A constructed three-repeat policy run reports success on repeats 1 and 3. The decision rate is 2/3 because all three terminal records are present.

Duplicate repeat 1 and omit repeat 2 to preserve the total row count. A proper count rejects the unsupported denominator.

```pycon
>>> from fractions import Fraction as Q
>>> def decision_rate(rows, repeats):
...     ids = [repeat for repeat, _ in rows]
...     if len(set(ids)) != len(ids) or set(ids) != repeats:
...         return None
...     return Q(sum(success for _, success in rows), len(repeats))
>>> rows = [(1, True), (2, False), (3, True)]
>>> decision_rate(rows, {1, 2, 3})
Fraction(2, 3)
>>> decision_rate([rows[0], rows[0], rows[2]], {1, 2, 3}) is None
True

```

This is an original, synthetic exercise. The [pinned public entry point](https://github.com/ActiveInferenceInstitute/active_inference_power/blob/291d701449020475e95c704a82a17a44b6e448ea/examples/01_reference_power.py) supplies project context for the method. Execute a native path separately if a claim depends on that path.
