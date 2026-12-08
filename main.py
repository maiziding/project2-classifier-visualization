"""训练 Iris 分类器，保存七张图及可追溯的运行记录。"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import logging
import platform
import sys
from contextlib import contextmanager
from datetime import datetime, timezone

import os
# 将字体缓存放在项目目录，避免受限环境下写入用户缓存失败。
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent/'.cache'/'matplotlib'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss
from tasks import (plot_regions, plot_probabilities, plot_boundary_3d,
                   plot_probability_3d, plot_slices, plane_points)

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger('project2')


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


@contextmanager
def figure_scope(*, panels=False, three_d=False):
    """绘图和保存共用同一作用域，中途报错也会关闭图对象。"""
    if three_d:
        fig = plt.figure(figsize=(8.5, 6))
    else:
        fig = plt.figure(figsize=(12, 3.6) if panels else (7, 4.8), layout='constrained')
    try:
        axes = fig.subplots(1, 3) if panels else fig.add_subplot(projection='3d' if three_d else None)
        yield fig, axes
    finally:
        plt.close(fig)


def save_figure(fig, path):
    fig.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
    LOG.info('SAVED %s', path.name)


def experiment(out):
    iris = load_iris()
    # 二维输入依次为花瓣长、花瓣宽；图中坐标始终使用原始厘米单位。
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=.3, stratify=y, random_state=42)
    # 只在训练集拟合；验证集与合成网格复用同一个变换，防止泄漏和单位错配。
    scaler = StandardScaler().fit(X[train])
    xx, yy = np.meshgrid(np.linspace(.6, 7.3, 160), np.linspace(-.1, 2.8, 120))
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    summary = {'split': {'seed': 42, 'train_n': len(train), 'validation_n': len(val),
                         'train_indices': train.tolist(), 'validation_indices': val.tolist()},
               'scaler_mean': scaler.mean_.tolist(), 'scaler_scale': scaler.scale_.tolist(),
               'models': {}, 'errors': []}
    models = [('logistic', LogisticRegression(max_iter=500)),
              ('forest', RandomForestClassifier(n_estimators=100, random_state=42))]
    predictions = []
    for name, model in models:
        model.fit(scaler.transform(X[train]), y[train])
        p = model.predict_proba(scaler.transform(grid))
        region = model.classes_[p.argmax(1)].reshape(xx.shape)
        pv = model.predict_proba(scaler.transform(X[val]))
        pred = model.classes_[pv.argmax(1)]
        predictions.append(pred)
        result = {'model': type(model).__name__, 'parameters': model.get_params(),
                  'classes': model.classes_.tolist(), 'correct': int((pred == y[val]).sum()),
                  'accuracy': accuracy_score(y[val], pred), 'macro_f1': f1_score(y[val], pred, average='macro'),
                  'log_loss': log_loss(y[val], pv, labels=[0, 1, 2]),
                  'confusion_matrix': confusion_matrix(y[val], pred, labels=[0, 1, 2]).tolist(),
                  'probability_sum_max_error': float(np.max(np.abs(p.sum(1)-1)))}
        summary['models'][name] = result
        LOG.info('METRIC %s correct=%d/45 accuracy=%.6f macro_f1=%.6f log_loss=%.6f',
                 name, result['correct'], result['accuracy'], result['macro_f1'], result['log_loss'])
        for j in np.flatnonzero(pred != y[val]):
            row = {'model': name, 'sample_index_0based': int(val[j]),
                   'petal_length_cm': float(X[val[j], 0]), 'petal_width_cm': float(X[val[j], 1]),
                   'true_species': str(iris.target_names[y[val[j]]]),
                   'predicted_species': str(iris.target_names[pred[j]]),
                   'p_setosa': float(pv[j, 0]), 'p_versicolor': float(pv[j, 1]), 'p_virginica': float(pv[j, 2]),
                   'top_two_margin': float(np.diff(np.sort(pv[j]))[-1])}
            summary['errors'].append(row)
            LOG.warning('MISCLASSIFIED %s', json.dumps(row))
        with figure_scope() as (fig, ax):
            plot_regions(ax, xx, yy, region, X, y)
            ax.scatter(*X[val].T, facecolors='none', edgecolors='#222222', s=45, linewidths=.7, label='Validation')
            wrong = val[pred != y[val]]
            ax.scatter(*X[wrong].T, c='red', marker='x', s=70, linewidths=1.5, label='Validation error')
            ax.legend(fontsize=7, loc='upper left')
            ax.set_title(f'{name}: {result["correct"]}/45 validation correct')
            save_figure(fig, out/f'{name}_regions.png')
        with figure_scope(panels=True) as (fig, axes):
            plot_probabilities(axes, xx, yy, p.reshape(*xx.shape, -1), iris.target_names[model.classes_])
            fig.suptitle(name)
            save_figure(fig, out/f'{name}_probabilities.png')
    summary['paired_validation'] = {
        'both_correct': int(np.sum((predictions[0] == y[val]) & (predictions[1] == y[val]))),
        'logistic_only_correct': int(np.sum((predictions[0] == y[val]) & (predictions[1] != y[val]))),
        'forest_only_correct': int(np.sum((predictions[0] != y[val]) & (predictions[1] == y[val]))),
        'both_wrong': int(np.sum((predictions[0] != y[val]) & (predictions[1] != y[val])))}
    # 三维模型用全部两个类别样本解释几何；验证指标来自上面的二维留出集。
    mask = y > 0
    X3, y3 = iris.data[mask][:, [1, 2, 3]], y[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)
    plane = np.column_stack([g.ravel() for g in plane_points(model3, X3)])
    residual = float(np.max(np.abs(model3.decision_function(plane))))
    probability_error = float(np.max(np.abs(model3.predict_proba(plane)[:, 1]-.5)))
    if residual > 1e-10 or probability_error > 1e-10:
        raise RuntimeError('Decision-plane numerical verification failed')
    widths = np.quantile(X3[:, 0], [.1, .5, .9])
    probes = np.column_stack([widths, np.full(3, 5.), np.full(3, 1.6)])
    summary['binary_geometry'] = {'fit_n': 100, 'evaluation': 'fitted geometry only; no held-out test',
        'feature_order': ['sepal width', 'petal length', 'petal width'],
        'classes': model3.classes_.tolist(), 'coef': model3.coef_[0].tolist(),
        'intercept': float(model3.intercept_[0]), 'plane_max_score_residual': residual,
        'plane_max_probability_error': probability_error, 'slice_widths_cm': widths.tolist(),
        'fixed_probe_petal_length_cm': 5., 'fixed_probe_petal_width_cm': 1.6,
        'slice_probe_probabilities': model3.predict_proba(probes)[:, 1].tolist()}
    LOG.info('GEOMETRY %s', json.dumps(summary['binary_geometry']))
    for name, draw in [('boundary_3d', plot_boundary_3d), ('probability_3d', plot_probability_3d)]:
        with figure_scope(three_d=True) as (fig, ax):
            draw(ax, model3, X3, y3)
            save_figure(fig, out/f'{name}.png')
    with figure_scope(panels=True) as (fig, axes):
        plot_slices(axes, model3, X3)
        fig.suptitle('Task 4: conditional probability slices; white line P(virginica)=0.5')
        save_figure(fig, out/'extension_slices.png')
    with (out/'misclassifications.csv').open('w', encoding='utf-8-sig', newline='') as f:
        fields = ['model', 'sample_index_0based', 'petal_length_cm', 'petal_width_cm', 'true_species',
                  'predicted_species', 'p_setosa', 'p_versicolor', 'p_virginica', 'top_two_margin']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary['errors'])
    dump(out/'metrics.json', summary)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT/'outputs')
    ap.add_argument('--completed', action='store_true', help='Verify all seven required/extension figures exist')
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.StreamHandler()], force=True)
    manifest = {'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat()}
    output_ready = False
    try:
        args.out.mkdir(parents=True, exist_ok=True)
        output_ready = True
        handler = logging.FileHandler(args.out/'run.log', mode='w', encoding='utf-8')
        handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        logging.getLogger().addHandler(handler)
        # 初始化也在异常处理范围内，源文件缺失等问题会留下失败记录。
        manifest.update({'status': 'running', 'started_utc': datetime.now(timezone.utc).isoformat(),
                    'python': platform.python_version(), 'platform': platform.platform(),
                    'versions': {'numpy': np.__version__, 'matplotlib': matplotlib.__version__, 'scikit-learn': sklearn.__version__},
                    'argv': sys.argv, 'seed': 42,
                    'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in [ROOT/'main.py', ROOT/'tasks.py', ROOT/'check.py', ROOT/'requirements.txt']},
                    'provided_data_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'data').glob('*') if p.is_file()}})
        dump(args.out/'manifest.json', manifest)
        LOG.info('START environment=%s', json.dumps(manifest['versions']))
        experiment(args.out)
        names = ['logistic_regions', 'logistic_probabilities', 'forest_regions', 'forest_probabilities',
                 'boundary_3d', 'probability_3d', 'extension_slices']
        if args.completed and not all((args.out/f'{n}.png').is_file() for n in names):
            raise RuntimeError('Missing expected figures')
        manifest['status'] = 'success'
        LOG.info('COMPLETE figures=7 unfinished=0')
    except Exception:
        manifest['status'] = 'failed'
        LOG.exception('RUN_FAILED: see traceback for root cause')
        raise
    finally:
        manifest['finished_utc'] = datetime.now(timezone.utc).isoformat()
        if output_ready:
            dump(args.out/'manifest.json', manifest)


if __name__ == '__main__':
    main()
