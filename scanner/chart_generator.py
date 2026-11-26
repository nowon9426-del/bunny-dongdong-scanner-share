"""Interactive screening charts and local PNG/HTML files."""

from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .calendar import completed_weekly
from .indicators import wilder_atr


def make_chart(row, bars, config, period="daily"):
    factor = row.get("price_factor") or 1.0
    frame = completed_weekly(bars, row["country"]) if period == "weekly" else bars
    display = frame.iloc[-70:] if period == "weekly" else frame.iloc[-180:]
    columns = ("open", "high", "low", "close")
    prices = display[list(columns)] * factor
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.035,
        row_heights=[0.70, 0.20, 0.10],
    )
    fig.add_trace(go.Candlestick(
        x=display.index, **{col: prices[col] for col in columns}, name="OHLC",
        increasing_line_color="#51c9a4", decreasing_line_color="#ec7b86",
    ), row=1, col=1)
    for window, color in ((50, "#85baf5"), (150, "#bca3f6"), (200, "#f3de90")):
        sma = bars["close"].rolling(window).mean().reindex(display.index) * factor
        fig.add_trace(go.Scatter(x=display.index, y=sma, name=f"SMA{window}",
                                 line={"width": 1.25, "color": color}), row=1, col=1)
    peak = bars["high"].rolling(config["trend"]["year_sessions"]).max().reindex(display.index) * factor
    fig.add_trace(go.Scatter(x=display.index, y=peak, name="52주 최고가",
                             line={"dash": "dot", "width": 1, "color": "#8e9cad"}), row=1, col=1)
    for index, contraction in enumerate(row.get("segments", ()), start=1):
        dates = [contraction["high_date"], contraction["low_date"]]
        levels = [contraction["high"], contraction["low"]]
        name = f"T{index} {contraction['depth']:.1%} · {contraction['duration']}일"
        fig.add_trace(go.Scatter(
            x=dates, y=levels, name=name, mode="lines+markers+text",
            text=["", name], textposition="bottom center",
            line={"dash": "dot", "width": 2, "color": "#b7c2d4"},
        ), row=1, col=1)
    pivot, ceiling, stop = (row.get(key) for key in ("pivot", "buy_ceiling", "stop"))
    if pivot is not None:
        fig.add_hline(y=pivot, row=1, col=1, line_color="#ffad63", line_dash="dot",
                      annotation_text=f"Pivot {pivot:,.2f}", annotation_position="top left")
    if pivot is not None and ceiling is not None and ceiling > pivot:
        fig.add_hrect(y0=pivot, y1=ceiling, row=1, col=1, fillcolor="#4dd6a2",
                      opacity=0.15, line_width=0, layer="below")
    if stop is not None:
        fig.add_hline(y=stop, row=1, col=1, line_color="#f07178", line_dash="dash",
                      annotation_text=f"손절 {stop:,.2f}", annotation_position="bottom left")
    volume_color = ["#51c9a4" if up else "#ec7b86" for up in prices["close"] >= prices["open"]]
    fig.add_trace(go.Bar(x=display.index, y=display["volume"], marker_color=volume_color, name="거래량"),
                  row=2, col=1)
    volume_sma = frame["volume"].rolling(50).mean().reindex(display.index)
    fig.add_trace(go.Scatter(x=display.index, y=volume_sma,
                             name="50주 평균 거래량" if period == "weekly" else "50일 평균 거래량",
                             line={"color": "#c2cbd7", "width": 1}), row=2, col=1)
    atr = wilder_atr(bars, config["risk"]["atr_period"]).reindex(display.index) * factor
    fig.add_trace(go.Scatter(x=display.index, y=atr, name=f"ATR({config['risk']['atr_period']})",
                             line={"color": "#85baf5", "width": 1.5}), row=3, col=1)
    dryup = row.get("dryup_ratio")
    breakout = row.get("breakout_ratio")
    details = []
    if dryup is not None:
        details.append(f"Dry-up {dryup:.2f}×")
    if breakout is not None:
        label = "돌파 거래량" if row.get("status") in {"TRIGGERED", "CONFIRMED"} else "직전 평균 대비 거래량"
        details.append(f"{label} {breakout:.2f}×")
    title = f"{row['ticker']} · {'완료 주봉' if period == 'weekly' else '일봉'}"
    if details:
        title += " · " + " · ".join(details)
    fig.update_layout(
        template="plotly_dark", title=title, height=710, hovermode="x unified",
        paper_bgcolor="#10141c", plot_bgcolor="#10141c",
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom"},
        margin={"l": 55, "r": 55, "t": 110, "b": 40},
    )
    fig.update_xaxes(rangeslider_visible=False, showspikes=True, spikemode="across")
    fig.update_yaxes(fixedrange=False, side="right", gridcolor="#252d3b")
    fig.update_yaxes(title="가격", row=1, col=1)
    fig.update_yaxes(title="거래량", row=2, col=1)
    fig.update_yaxes(title="ATR", row=3, col=1)
    return fig


def write_chart(fig, path, png=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(Path(f"{path}.html"), include_plotlyjs=True)
    if png:
        fig.write_image(Path(f"{path}.png"), width=1500, height=850, scale=1.25)
