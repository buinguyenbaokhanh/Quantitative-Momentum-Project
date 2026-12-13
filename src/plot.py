"""Static companion to the interactive report, also rendered in the README."""

import matplotlib.dates as mdates
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import pandas as pd

from .backtest import drawdown

INK, MUTED, GRID = "#12313b", "#506873", "#dce5e3"
TEAL, GOLD, BLUE = "#00766a", "#b47920", "#4962b0"


def plot_performance(study, label, path):
    d = study.daily
    fig = Figure(figsize=(11.2, 6.0), dpi=140, facecolor="#fbfcfa")
    fig.text(.085, .92, "Long–short momentum", size=22, color=INK, fontfamily="DejaVu Serif")
    fig.text(.085, .866, f"{label}   /   {len(study.scores.columns)} stocks   /   "
             f"{d.index[0]:%d %b %Y} to {d.index[-1]:%d %b %Y}", size=10, color=MUTED)
    ax = fig.add_axes([.085, .408, .875, .353])
    dd = fig.add_axes([.085, .105, .875, .192], sharex=ax)
    for panel in [ax, dd]:
        panel.set_facecolor("none")
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, pad=8, labelsize=9, colors=MUTED)
        panel.grid(axis="y", color=GRID, lw=.7)
        panel.set_axisbelow(True)
        panel.axvline(pd.Timestamp(study.config.split), ls=(0, (3, 3)), color="#839899", lw=1)
    ax.set_xlim(d.index[0], d.index[-1])
    ax.set_title("Growth of $1", loc="left", fontsize=11, color=INK, weight="bold", pad=10)
    ax.yaxis.set_major_formatter(StrMethodFormatter("${x:.2f}"))
    ax.tick_params(labelbottom=False)
    for col, name, color, ls in [
        ("benchmark", "SPY", BLUE, "-"),
        ("frictionless", "No costs", GOLD, "--"),
        ("net_return", "Momentum, net", TEAL, "-"),
    ]:
        wealth = (1 + d[col]).cumprod()
        ax.plot(wealth.index, wealth, c=color, label=f"{name}   ${wealth.iloc[-1]:.2f}", lw=1.25, ls=ls)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.015), ncol=3, fontsize=9,
              frameon=False, labelcolor=INK, borderaxespad=0)
    decline = drawdown(d.net_return)
    dd.set_title("Net drawdown", loc="left", fontsize=11, color=INK, weight="bold", pad=10)
    dd.fill_between(d.index, decline, 0, color=TEAL, alpha=.13)
    dd.plot(d.index, decline, color=TEAL, lw=1)
    dd.set_ylim(min(-.02, decline.min() * 1.12), 0)
    dd.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    locator = mdates.AutoDateLocator(minticks=4, maxticks=12, interval_multiples=True)
    dd.xaxis.set_major_locator(locator)
    dd.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    dd.text(1, 1.09, f"Max drawdown   {decline.min():.2%}     /     Split   {study.config.split}",
            transform=dd.transAxes, ha="right", fontsize=9, color=MUTED)
    fig.savefig(path)
