"""Static companion to the interactive report, also rendered in the README."""

import matplotlib.dates as mdates
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter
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


def plot_cover(study, label, path):
    """Create a 1280 × 640 cover comparing the two simulated wealth paths."""
    d, cfg = study.daily, study.config
    wealth = (1 + d[["net_return", "frictionless"]]).cumprod()
    net, free = wealth.iloc[-1] - 1
    bg, rule, muted = "#09232e", "#2a4752", "#b5ced3"
    white, mint, gold = "#f6faf7", "#64ebc6", "#ffcd82"
    fig = Figure(figsize=(12.8, 6.4), dpi=100, facecolor=bg)

    def caption(x, y, value, size=12, color=white, **kwargs):
        fig.text(x / 1280, 1 - y / 640, value, size=size, color=color, va="center", **kwargs)

    def line(x1, y1, x2, y2, color=rule, width=1):
        fig.add_artist(Line2D([x1 / 1280, x2 / 1280], [1 - y1 / 640, 1 - y2 / 640],
                                color=color, linewidth=width, transform=fig.transFigure))

    line(59, 54, 101, 54, mint, 3)
    caption(116, 54, "EQUITY RESEARCH    /    BACKTEST", 12, mint, weight="bold")
    caption(1220, 54, f"{d.index[0]:%d %b %Y} – {d.index[-1]:%d %b %Y}", 12, muted, ha="right")
    caption(55, 121, "Long–short momentum", 42, fontfamily="DejaVu Serif")
    caption(59, 179, f"12–1 signal    /    {len(study.scores.columns)} stocks    /    "
            f"{cfg.side} long and {cfg.side} short    /    Monthly rebalancing", 14, muted)
    line(59, 213, 1220, 213)
    caption(59, 253, "Growth of $1", 15, white, weight="bold")
    for x, name, color in [(489, "After costs", mint), (676, "No costs", gold)]:
        line(x, 253, x + 30, 253, color, 2.5)
        caption(x + 42, 253, name, 12, color)

    ax = fig.add_axes([.097, .197, .565, .355], facecolor="none")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=11, labelsize=11, colors=muted)
    ax.grid(axis="y", color=rule, lw=.85)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(StrMethodFormatter("${x:.2f}"))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10], min_n_ticks=3))
    ax.axhline(1, color="#658490", linewidth=1, ls=(0, (4, 4)))
    for col, color in (("frictionless", gold), ("net_return", mint)):
        ax.plot(d.index, wealth[col], color=color, lw=1.45)
        ax.scatter(d.index[-1], wealth[col].iloc[-1], color=color, s=46,
                   edgecolors=bg, linewidths=1, zorder=4, clip_on=False)
    ax.set_xlim(d.index[0], d.index[-1])
    if 4 <= d.index[-1].year - d.index[0].year <= 9:
        ticks = [d.index[0]] + [pd.Timestamp(year, 1, 1) for year in
                               range(d.index[0].year + 2, d.index[-1].year + 1, 2)]
        ax.set_xticks(ticks, [str(t.year) for t in ticks])
    else:
        loc = mdates.AutoDateLocator(minticks=3, maxticks=6)
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    line(896, 243, 896, 536)
    caption(942, 252, "CUMULATIVE RETURN", 12, muted, weight="bold")
    for y, result, name, color in [(326, net, "After costs", mint), (452, free, "No costs", gold)]:
        caption(940, y, f"{result:+.2%}".replace("-", "−"), 30, color, weight="bold")
        caption(943, y + 45, name, 13, white)
    line(59, 564, 1220, 564)
    caption(59, 602, label, 11, muted)
    caption(1220, 602, f"Trading cost {cfg.cost_bps:g} bps per dollar traded    /    "
            f"Annual borrow fee {cfg.borrow_bps:g} bps", 11, muted, ha="right")
    fig.savefig(path)
