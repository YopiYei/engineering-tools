"""Dibujo acotado de la sección de una viga simplemente reforzada."""

import plotly.graph_objects as go

DIM = "#8a8a8a"
INPUT = "#1565c0"


def _dimension(fig, x0, y0, x1, y1, text, xshift=0, yshift=0, angle=0):
    """Línea de cota con topes y rótulo."""
    fig.add_shape(type="line", x0=x0, y0=y0, x1=x1, y1=y1, line=dict(color=DIM, width=1))
    for x, y in ((x0, y0), (x1, y1)):
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", hoverinfo="skip",
                                 marker=dict(symbol="line-ns-open" if y0 == y1 else "line-ew-open", size=10, color=DIM)))
    fig.add_annotation(x=(x0 + x1) / 2, y=(y0 + y1) / 2, text=text, showarrow=False,
                       xshift=xshift, yshift=yshift, textangle=angle, font=dict(color=INPUT, size=13))


def section_figure(b, h, d, cover, stirrup, db, unit, n_bars=None, a=None, c=None):
    """Sección a escala. Todas las longitudes en la misma unidad; y es la profundidad desde la cara comprimida."""
    fig = go.Figure()
    fig.add_shape(type="rect", x0=0, x1=b, y0=0, y1=h, line=dict(color=DIM, width=2), fillcolor="rgba(150,150,150,0.15)")
    if a is not None:
        fig.add_shape(type="rect", x0=0, x1=b, y0=0, y1=a, fillcolor="rgba(46,125,50,0.45)", line_width=0)
        fig.add_annotation(x=b / 2, y=a / 2, text=f"compresión, a = {a:.2f}", showarrow=False, font=dict(size=12))
    if c is not None:
        fig.add_shape(type="line", x0=0, x1=b, y0=c, y1=c, line=dict(color=DIM, dash="dot"))
        fig.add_annotation(x=b / 2, y=c, text=f"eje neutro, c = {c:.2f}", showarrow=False, yshift=-10, font=dict(size=12))

    edge = cover + stirrup / 2.0
    if stirrup > 0 and b > 2 * edge and h > 2 * edge:
        fig.add_shape(type="rect", x0=edge, x1=b - edge, y0=edge, y1=h - edge, line=dict(color="#c97b16", width=2))

    if n_bars and db > 0:
        first = cover + stirrup + db / 2.0
        last = b - first
        xs = [b / 2] if n_bars == 1 else [first + i * (last - first) / (n_bars - 1) for i in range(n_bars)]
        for x in xs:
            fig.add_shape(type="circle", x0=x - db / 2, x1=x + db / 2, y0=d - db / 2, y1=d + db / 2,
                          fillcolor=INPUT, line_width=0)
        fig.add_trace(go.Scatter(x=xs, y=[d] * len(xs), mode="markers", marker=dict(opacity=0),
                                 hovertemplate=f"barra ø {db:.2f} {unit}<extra></extra>"))

    gap = 0.12 * max(b, h)
    _dimension(fig, 0, -gap / 2, b, -gap / 2, f"b = {b:.2f} {unit}", yshift=12)
    _dimension(fig, -gap / 2, 0, -gap / 2, h, f"h = {h:.2f}", xshift=-12, angle=-90)
    _dimension(fig, b + gap / 2, 0, b + gap / 2, d, f"d = {d:.2f}", xshift=12, angle=-90)
    _dimension(fig, b + gap / 2, d, b + gap / 2, h, f"{h - d:.2f}", xshift=24)
    fig.add_annotation(x=b / 2, y=h, text=f"recubrimiento {cover:.2f} · estribo ø {stirrup:.2f}", showarrow=False,
                       yshift=-14, font=dict(size=11, color=INPUT))

    fig.update_xaxes(visible=False, range=[-1.3 * gap, b + 1.5 * gap])
    fig.update_yaxes(visible=False, range=[h + gap, -1.2 * gap], scaleanchor="x", scaleratio=1)
    fig.update_layout(template="plotly_white", height=470, showlegend=False, margin=dict(l=5, r=5, t=5, b=5))
    return fig
