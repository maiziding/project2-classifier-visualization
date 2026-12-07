"""Plotting functions; fitting and evaluation belong to main.py."""
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm

NAMES = np.array(['setosa', 'versicolor', 'virginica'])
COLORS = ['#2878b5', '#e58b24', '#9b4395']
CMAP = ListedColormap(COLORS)
NORM = BoundaryNorm([-.5, .5, 1.5, 2.5], 3)
LABELS = ['Sepal width (cm)', 'Petal length (cm)', 'Petal width (cm)']


def finite(value, name):
    a = np.asarray(value, dtype=float)
    if not a.size or not np.isfinite(a).all():
        raise ValueError(f'{name}: expected nonempty finite numeric values')
    return a


def grid_check(xx, yy):
    xx, yy = finite(xx, 'xx'), finite(yy, 'yy')
    if xx.ndim != 2 or min(xx.shape) < 2 or xx.shape != yy.shape:
        raise ValueError('xx/yy: expected matching 2D grids, each axis >= 2')
    return xx, yy


def observations(X, y, dimensions):
    X, y = finite(X, 'X'), finite(y, 'y')
    if X.ndim != 2 or X.shape[1] != dimensions or y.shape != (len(X),):
        raise ValueError(f'X/y: expected (n,{dimensions}) and (n,)')
    if not np.isin(y, [0, 1, 2]).all():
        raise ValueError('y: species IDs must be 0, 1 or 2')
    return X, y.astype(int)


def probability_check(p, shape):
    p = finite(p, 'probabilities')
    if p.shape != shape or (p < 0).any() or (p > 1).any():
        raise ValueError(f'probabilities: expected shape {shape} and range [0,1]')
    if not np.allclose(p.sum(axis=-1), 1, atol=1e-7, rtol=0):
        raise ValueError('probabilities: class sums must equal 1')
    return p


def flowers(ax, X, y):
    for k in np.unique(y):
        style = dict(marker=['o', 's', '^'][k], color=COLORS[k], edgecolors='white', linewidths=.5, s=24, label=NAMES[k])
        if X.shape[1] == 3:
            style['depthshade'] = False
        ax.scatter(*X[y == k].T, **style)


def plot_regions(ax, xx, yy, region, X, y):
    xx, yy = grid_check(xx, yy)
    X, y = observations(X, y, 2)
    region = finite(region, 'region')
    if region.shape != xx.shape or not np.isin(region, [0, 1, 2]).all():
        raise ValueError('region: expected grid shape and species IDs 0/1/2')
    ax.contourf(xx, yy, region, levels=[-.5, .5, 1.5, 2.5], cmap=CMAP, norm=NORM, alpha=.22)
    flowers(ax, X, y)
    ax.set(xlabel=LABELS[1], ylabel=LABELS[2], xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()))
    ax.legend(loc='upper left', fontsize=8)


def plot_probabilities(axes, xx, yy, probabilities, class_names):
    xx, yy = grid_check(xx, yy)
    axes = np.asarray(axes, dtype=object).ravel()
    if len(axes) != len(class_names) or len(class_names) < 2:
        raise ValueError('axes/class_names: expected one panel per class')
    p = probability_check(probabilities, (*xx.shape, len(class_names)))
    for k, ax in enumerate(axes):
        im = ax.contourf(xx, yy, p[..., k], levels=np.linspace(0, 1, 21), cmap='viridis', vmin=0, vmax=1)
        ax.set(title=f'P({class_names[k]})', xlabel=LABELS[1], ylabel=LABELS[2])
        ax.figure.colorbar(im, ax=ax, ticks=[0, .5, 1], label='Probability')


def binary_parameters(model):
    w, b = finite(model.coef_, 'coef'), finite(model.intercept_, 'intercept')
    if w.shape != (1, 3) or b.shape != (1,) or not np.array_equal(model.classes_, [1, 2]):
        raise ValueError('model: expected binary linear classifier, classes [1,2], 3 features')
    if np.max(np.abs(w)) < 1e-12:
        raise ValueError('model: zero normal vector has no unique decision plane')
    return w[0], float(b[0])


def plane_points(model, X, resolution=35):
    """Solve for the largest coefficient, avoiding division by a near-zero w4."""
    w, b = binary_parameters(model)
    X = finite(X, 'X')
    if X.ndim != 2 or X.shape[1] != 3:
        raise ValueError('X: expected (n,3)')
    if not isinstance(resolution, int) or resolution < 2:
        raise ValueError('resolution: expected integer >= 2')
    solve = int(np.argmax(np.abs(w)))
    other = [j for j in range(3) if j != solve]
    lo, hi = X.min(0)-.15, X.max(0)+.15
    a, c = np.meshgrid(*(np.linspace(lo[j], hi[j], resolution) for j in other))
    result = [None]*3
    result[other[0]], result[other[1]] = a, c
    result[solve] = -(w[other[0]]*a + w[other[1]]*c + b)/w[solve]
    return result


def finish3d(ax, X):
    ax.set(xlabel=LABELS[0], ylabel=LABELS[1], zlabel=LABELS[2],
           xlim=(X[:, 0].min()-.15, X[:, 0].max()+.15),
           ylim=(X[:, 1].min()-.15, X[:, 1].max()+.15),
           zlim=(X[:, 2].min()-.15, X[:, 2].max()+.15))
    ax.view_init(elev=22, azim=-55)
    ax.set_box_aspect((1, 1.2, 1))


def plot_boundary_3d(ax, model, X, y):
    X, y = observations(X, y, 3)
    ax.plot_surface(*plane_points(model, X), color='gray', alpha=.3, linewidth=0)
    flowers(ax, X, y)
    finish3d(ax, X)
    ax.legend(fontsize=8)
    ax.set_title('Fitted geometry: P(virginica) = 0.5')


def plot_probability_3d(ax, model, X, y):
    X, y = observations(X, y, 3)
    binary_parameters(model)
    grids = np.meshgrid(*(np.linspace(X[:, j].min(), X[:, j].max(), n)
                          for j, n in enumerate([11, 15, 11])), indexing='ij')
    probes = np.column_stack([g.ravel() for g in grids])
    p = probability_check(model.predict_proba(probes), (len(probes), 2))
    k = int(np.flatnonzero(model.classes_ == 2)[0])
    im = ax.scatter(*probes.T, c=p[:, k], cmap='viridis', vmin=0, vmax=1, s=9, alpha=.35)
    for cls, marker in [(1, 'o'), (2, '^')]:
        ax.scatter(*X[y == cls].T, facecolors='none', edgecolors=COLORS[cls], marker=marker,
                   s=36, linewidths=.9, label=NAMES[cls])
    ax.figure.colorbar(im, ax=ax, shrink=.65, pad=.12, ticks=[0, .5, 1], label='P(virginica)')
    finish3d(ax, X)
    ax.legend(fontsize=8)
    ax.set_title('1,815 synthetic probes; outlined measured flowers')


def plot_slices(axes, model, X):
    """Task 4: remove 3D occlusion by fixing sepal width at three quantiles."""
    binary_parameters(model)
    xx, yy = np.meshgrid(np.linspace(X[:, 1].min(), X[:, 1].max(), 160),
                         np.linspace(X[:, 2].min(), X[:, 2].max(), 120))
    values = np.quantile(X[:, 0], [.1, .5, .9])
    for ax, width in zip(axes, values):
        probes = np.column_stack([np.full(xx.size, width), xx.ravel(), yy.ravel()])
        k = int(np.flatnonzero(model.classes_ == 2)[0])
        q = model.predict_proba(probes)[:, k].reshape(xx.shape)
        im = ax.contourf(xx, yy, q, levels=np.linspace(0, 1, 21), cmap='viridis', vmin=0, vmax=1)
        if q.min() < .5 < q.max():
            ax.contour(xx, yy, q, levels=[.5], colors='white', linewidths=1.5)
        ax.set(title=f'Sepal width = {width:.2f} cm', xlabel=LABELS[1], ylabel=LABELS[2])
        ax.figure.colorbar(im, ax=ax, ticks=[0, .5, 1], label='P(virginica)')
