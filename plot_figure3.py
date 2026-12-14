"""Rebuild both panels of Figure 3 as SVG and PNG from the saved runs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from matplotlib.transforms import offset_copy

from check_results import autocorrelation, hex_budget

ROOT = Path(__file__).resolve().parent
HEX_LEDGER = 'study/expG_hexrange/results/val_budget.jsonl'
ACI_LEDGER = 'study/expA_aci/results/budget_curve.jsonl'
# Okabe-Ito colors and marker/line pairs from the plots by dimension. Dash lengths
# are relative to the line width, so they scale with the printed panel.
STYLES = {
    'improve': ('ImprovEvolve', '#0072B2', 'o', '-', 4.7),
    'mixed': ('UnifiedEvolve', '#D55E00', '^', (0, (1, 1)), 4.9),
    'basic': ('DirectEvolve', '#CC79A7', 's', (0, (4, 1.5)), 5.5),
}

# Dimensions in PDF points at 49% of the two-column text width.
WIDTH, HEIGHT = 247, 168
INK, GREY, GRID = '#262626', '#404040', '#DEDEDE'
plt.rcParams.update({
    'svg.hashsalt': 'improvevolve',
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
    'font.size': 9.75, 'text.color': INK, 'axes.labelcolor': INK,
    'axes.spines.left': False, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': GREY, 'axes.linewidth': 0.65, 'axes.axisbelow': True,
    'xtick.major.size': 2.6, 'xtick.major.width': 0.6, 'ytick.major.size': 0,
    'xtick.color': GREY, 'ytick.color': GREY, 'xtick.major.pad': 4, 'ytick.major.pad': 4,
    'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': GRID, 'grid.linewidth': 0.55,
    'grid.linestyle': '--',
})


def records(ledger):
    return [json.loads(line) for line in (ROOT / ledger).read_bytes().splitlines() if line.strip()]


def rule(fig, y, color):
    fig.add_artist(Line2D([3 / WIDTH, 1 - 4 / WIDTH], [y / HEIGHT] * 2,
                          transform=fig.transSubfigure, color=color, linewidth=0.6))


def panel(fig, title, metric, left, bottom, right):
    fig.text(3 / WIDTH, 1 - 8 / HEIGHT, title, va='center', weight='bold', size=11.75)
    fig.text(1 - 4 / WIDTH, 1 - 8 / HEIGHT, metric, ha='right', va='center',
             color=GREY, size=10)
    rule(fig, HEIGHT - 17, '#A6A6A6')
    ax = fig.add_axes([left / WIDTH, bottom / HEIGHT, (right - left) / WIDTH,
                       (HEIGHT - 24 - bottom) / HEIGHT])
    return ax


def plot_series(ax, x, y, arm):
    _, color, marker, style, size = STYLES[arm]
    ax.plot(x, y, color=color, linestyle=style, linewidth=1.25)
    # Draw markers above all lines and keep the smaller symbols on top at ties.
    ax.plot(x, y, linestyle='none', marker=marker, markersize=size,
            markeredgewidth=0.6, markeredgecolor='white', markerfacecolor=color,
            zorder={'basic': 3, 'mixed': 4, 'improve': 5}[arm])


def outcomes(ax, seconds, row, arm, group):
    """Align the three program outcomes with the corresponding time tick."""
    _, color, marker, _, _ = STYLES[arm]
    base = offset_copy(ax.get_xaxis_transform(), fig=ax.figure, y=row, units='points')
    # The grader only starts solve() above its minimum launch time.
    if all(r['proposals'] == 0 for r in group):
        if any(r['n_valid'] for r in group):
            raise ValueError(f'Valid results without a call: {arm} at {group[0]["budget_s"]} s')
        ax.plot(seconds, 0, 'x', color=color, markersize=5.5, markeredgewidth=1,
                transform=base, clip_on=False)
        return
    for dx, result in zip((-5.1, 0, 5.1), group):
        ax.plot(seconds, 0, marker=marker, markersize=3.4, markeredgewidth=0.78,
                markerfacecolor=color if result['n_valid'] == 5 else 'white',
                markeredgecolor=color, linestyle='none', clip_on=False,
                transform=offset_copy(base, fig=ax.figure, x=dx, units='points'))


def plot_hex(fig, rows):
    series = hex_budget(rows)
    budgets = list(series['improve'])
    bottom = 54
    ax = panel(fig, 'Hexagon packing', r'Mean $L/\sqrt{n}$ $(\downarrow)$', 68, bottom, 236)
    ax.set_xscale('log')
    ax.set(xlim=(budgets[0] / 1.12, budgets[-1] * 1.12), ylim=(1.1429, 1.1546),
           yticks=[1.144, 1.146, 1.148, 1.150, 1.152, 1.154])
    ax.set_xticks(budgets, labels=budgets)
    ax.xaxis.set_minor_locator(NullLocator())
    fig.text(3 / WIDTH, 43 / HEIGHT, 'Time limit (s)', size=9.4, color=GREY, va='center')
    rule(fig, 34, GRID)
    for arm, row in [('improve', 23), ('basic', 10)]:
        name = STYLES[arm][0]
        fig.text(3 / WIDTH, row / HEIGHT, name, size=10, style='italic', va='center')
        lengths = []
        for seconds in budgets:
            group = [r for r in rows if r['arm'] == arm and r['budget_s'] == seconds]
            group.sort(key=lambda r: r['run'])
            outcomes(ax, seconds, row - bottom, arm, group)
            value = series[arm][seconds]['mean_normalized_length']
            lengths.append(value if value is not None else float('nan'))
        plot_series(ax, budgets, lengths, arm)


def plot_aci(fig, rows):
    _, curves = autocorrelation(rows)
    ax = panel(fig, 'Autocorrelation', r'Mean best $C(f)$ $(\uparrow)$', 32, 32, 173)
    ax.set(xticks=range(1, 9), xlim=(0.76, 8.24), ylim=(0.873, 0.913),
           yticks=[0.88, 0.89, 0.90, 0.91])
    ax.set_xlabel(r'Number of runs, $K$', size=10, labelpad=3.5)
    for arm, (name, color, *_) in STYLES.items():
        values = curves[arm]
        plot_series(ax, range(1, 9), values, arm)
        dy = {'improve': 1.5, 'mixed': -1.9, 'basic': 0}[arm]
        ax.annotate(name, xy=(8, values[-1]), xytext=(14, dy), textcoords='offset points',
                    va='center', color=INK, style='italic', size=10,
                    arrowprops=dict(arrowstyle='-', color=color, lw=0.65, shrinkA=0,
                                    shrinkB=4, relpos=(0, 0.5)))


def plot():
    gap = 12
    fig = plt.figure(figsize=((2 * WIDTH + gap) / 72, HEIGHT / 72))
    left, right = fig.subfigures(1, 2, wspace=gap / (WIDTH + gap / 2))
    plot_hex(left, records(HEX_LEDGER))
    plot_aci(right, records(ACI_LEDGER))
    target = ROOT / 'figure3'
    target.mkdir(exist_ok=True)
    fig.savefig(target / 'budget_curves.svg', metadata={'Date': None})
    fig.savefig(target / 'budget_curves.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    plot()
