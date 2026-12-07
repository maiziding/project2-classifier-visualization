"""Measured negative-input tests and labelled fault-injection experiments."""
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
import traceback
from datetime import datetime, timezone
import os
# Keep font cache writable in restricted or lab environments.
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent/'.cache'/'matplotlib'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from tasks import plot_regions, plot_probabilities, plane_points, binary_parameters

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT/'outputs')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []

    def case(name, action, expected=None, repair=''):
        row = {'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'case': name,
               'category': 'constructed_negative_input' if expected else 'numerical_regression',
               'expected': expected.__name__ if expected else 'success', 'repair': repair}
        try:
            action()
            row['passed'] = expected is None
            row['observed'] = 'success'
        except Exception as exc:
            row.update(passed=expected is not None and isinstance(exc, expected),
                       observed=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
        rows.append(row)
        print(('PASS' if row['passed'] else 'FAIL'), name, row['observed'])

    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(150), test_size=.3, stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])
    lr = LogisticRegression(max_iter=500).fit(scaler.transform(X[train]), y[train])
    X3, y3 = iris.data[y > 0][:, [1, 2, 3]], y[y > 0]
    binary = LogisticRegression(max_iter=1000).fit(X3, y3)
    xx, yy = np.meshgrid([1., 3., 5., 7.], [.2, 1.2, 2.2])
    p = lr.predict_proba(scaler.transform(np.c_[xx.ravel(), yy.ravel()])).reshape(3, 4, 3)
    region = lr.classes_[p.argmax(-1)]
    fig, ax = plt.subplots()
    fig2, axes = plt.subplots(1, 3)
    try:
        case('valid_regions', lambda: plot_regions(ax, xx, yy, region, X, y))
        case('valid_probabilities', lambda: plot_probabilities(axes, xx, yy, p, iris.target_names))
        case('transposed_region', lambda: plot_regions(ax, xx, yy, region.T, X, y), ValueError,
             'reshape predictions using xx.shape without transposing')
        bad = p.copy(); bad[0, 0, 0] = np.nan
        case('nan_probability', lambda: plot_probabilities(axes, xx, yy, bad, iris.target_names), ValueError,
             'reject nonfinite upstream predictions; do not silently replace NaN')
        case('probability_out_of_range', lambda: plot_probabilities(axes, xx, yy, p+1, iris.target_names), ValueError,
             'use predict_proba output; reject values outside [0,1]')
        case('probability_not_normalized', lambda: plot_probabilities(axes, xx, yy, p*.5, iris.target_names), ValueError,
             'verify class probabilities sum to one')
        case('missing_panel', lambda: plot_probabilities(axes[:2], xx, yy, p, iris.target_names), ValueError,
             'provide one axis for each class')
        case('wrong_feature_count', lambda: plot_regions(ax, xx, yy, region, X[:, :1], y), ValueError,
             'preserve [petal length, petal width] feature order')
        case('empty_samples', lambda: plot_regions(ax, xx, yy, region, X[:0], y[:0]), ValueError,
             'check data source before plotting')
        case('binary_column_2_fault', lambda: binary.predict_proba(X3)[:, 2], IndexError,
             'lookup species 2 in classes_: column 1 for binary model')
        zero = SimpleNamespace(coef_=np.zeros((1, 3)), intercept_=np.zeros(1), classes_=np.array([1, 2]))
        case('degenerate_plane', lambda: plane_points(zero, X3), ValueError,
             'reject zero normal vector; no unique plane exists')
        reversed_classes = SimpleNamespace(coef_=binary.coef_, intercept_=binary.intercept_, classes_=np.array([2, 1]))
        case('wrong_binary_class_order', lambda: binary_parameters(reversed_classes), ValueError,
             'require known binary species order instead of giving a false probability label')

        def plane_regression():
            for model in [binary, SimpleNamespace(coef_=np.array([[1., 2., 0.]]),
                          intercept_=np.array([-3.]), classes_=np.array([1, 2]))]:
                points = np.column_stack([g.ravel() for g in plane_points(model, X3)])
                residual = float(np.max(np.abs(points@model.coef_[0]+model.intercept_[0])))
                if residual > 1e-10:
                    raise AssertionError(f'plane residual={residual}')
        case('plane_geometry_including_zero_w4', plane_regression)

        def grid_roundtrip():
            restored = p.reshape(-1, 3)
            for r in range(3):
                for c in range(4):
                    direct = lr.predict_proba(scaler.transform([[xx[r, c], yy[r, c]]]))[0]
                    if not np.allclose(restored[r*4+c], direct, atol=1e-12, rtol=0):
                        raise AssertionError(f'probe mapping incorrect at {(r,c)}')
        case('grid_pointwise_model_crosscheck', grid_roundtrip)

        correct = lr.predict(scaler.transform(X[val]))
        wrong = lr.predict(X[val])
        faults = {'category': 'deliberately_injected_fault_not_historical_debugging',
                  'fault': 'omit scaler.transform at validation inference',
                  'wrong_correct': int((wrong == y[val]).sum()), 'fixed_correct': int((correct == y[val]).sum()),
                  'changed_predictions': int((wrong != correct).sum()),
                  'mechanism': 'model learned standardized units; raw centimeters shift scores and boundaries',
                  'repair': 'reuse the training-only scaler for validation and all synthetic probes'}
        (args.out/'fault_injection.json').write_text(json.dumps(faults, indent=2), encoding='utf-8')
    finally:
        plt.close(fig); plt.close(fig2)
    with (args.out/'checks.jsonl').open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False)+'\n')
    print(f'SUMMARY {sum(r["passed"] for r in rows)}/{len(rows)} passed')
    raise SystemExit(0 if all(r['passed'] for r in rows) else 1)


if __name__ == '__main__':
    main()
