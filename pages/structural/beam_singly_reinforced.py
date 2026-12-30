import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from calculations.structural.beam_flexure import (
    EPS_CU,
    ES_DEFAULT,
    KGF_CM2,
    PHI_FLEXURE,
    PSI,
    RHO_MIN_COEF,
    analyze,
    design_area,
    design_depth,
    fy_for_compression_failure,
    lever_arm_iterations,
    limits,
)
from styles.main import apply_global_styles
from visualization.beam_plots import section_figure


apply_global_styles()

# Factores de cada unidad a N, mm, MPa. `raw` es el momento en esfuerzo x longitud³.
UNITS = {
    "Métrico: kgf/cm², cm, tonf·m": dict(
        key="mks", stress=("kgf/cm²", KGF_CM2), length=("cm", 10.0), area=("cm²", 100.0), moment=("tonf·m", 9.80665e6), raw="kgf·cm"),
    "SI: MPa, mm, kN·m": dict(
        key="si", stress=("MPa", 1.0), length=("mm", 1.0), area=("mm²", 1.0), moment=("kN·m", 1.0e6), raw="N·mm"),
    "Inglés: lb/plg², plg, kip·ft": dict(
        key="us", stress=("lb/plg²", PSI), length=("plg", 25.4), area=("plg²", 645.16), moment=("kip·ft", 1.35581795e6), raw="lb·plg"),
    "Inglés (libro): lb/plg², plg, ×10⁶ lb·plg": dict(
        key="book", stress=("lb/plg²", PSI), length=("plg", 25.4), area=("plg²", 645.16), moment=("×10⁶ lb·plg", 112.984829e6), raw="lb·plg"),
}

TONF_M = 9.80665e6
LB_IN = 112.984829

# Los datos se guardan siempre en N, mm, MPa; así cambiar de unidades convierte y no reinicia.
DEFAULTS = dict(
    fc=210 * KGF_CM2, fy=4200 * KGF_CM2, es=ES_DEFAULT, b=300.0, h=600.0, d=540.0, cover=40.0, stirrup=9.525, db=19.05,
    mu=20 * TONF_M, md=8 * TONF_M, ml=5 * TONF_M, as_=1500.0,
)
EXAMPLE_4_2 = dict(
    fc=3000 * PSI, fy=60000 * PSI, es=ES_DEFAULT, b=12 * 25.4, h=30 * 25.4, d=27.4 * 25.4, cover=2 * 25.4, stirrup=0.0,
    db=25.4, mu=2.87e6 * LB_IN, md=0.75e6 * LB_IN, ml=1.07e6 * LB_IN, as_=2.08 * 645.16,
)

values = st.session_state.setdefault("beam_values", dict(DEFAULTS))


def _store(name, key, factor):
    st.session_state["beam_values"][name] = st.session_state[key] * factor


def _load(data):
    st.session_state["beam_values"] = dict(data)
    for key in [k for k in st.session_state if str(k).startswith("beam_w_")]:
        del st.session_state[key]


def number(container, label, name, unit, min_value=0.0):
    """Campo numérico en la unidad elegida, respaldado por el valor interno en N, mm, MPa."""
    symbol, factor = unit
    key = f"beam_w_{name}_{u['key']}"
    if key not in st.session_state:
        st.session_state[key] = max(float(f"{values[name] / factor:.7g}"), min_value)
    container.number_input(f"{label} ({symbol})", min_value=min_value, key=key, on_change=_store, args=(name, key, factor))
    return values[name]


# ---------------------------------------------------------
# Introducción y ajustes
# ---------------------------------------------------------

st.title("Diseño de Vigas — Simplemente Reforzadas")

with st.container(border=True):
    st.markdown(
        r"""
**Qué hace.** Diseña o revisa a flexión una sección **rectangular con acero solo en tensión**, según Park y Paulay
(§4.1.1–4.1.2, pp. 65–80). El objetivo es una falla dúctil: el acero fluye antes de que el concreto se aplaste,
o sea $\rho_{min} \le \rho \le 0.75\,\rho_b$.

| Puedes | Ingresas | Obtienes |
|---|---|---|
| Hallar As | sección, materiales y momento | acero requerido |
| Hallar peralte y As | ancho, materiales, momento y cuantía | peralte efectivo y acero |
| Revisar un As dado | sección, materiales y acero | resistencia y tipo de falla |

**Alcance.** Contempla: flexión simple, resistencia última, falla a tensión, balanceada y a compresión, acero mínimo y máximo.
**No contempla:** cortante, torsión, deflexiones, fisuración, anclaje, acero a compresión, vigas T ni separación de barras.
El libro sigue el ACI 318-71: verifica los límites con la norma vigente (E.060, ACI 318-19).
        """
    )

s1, s2 = st.columns(2)
system = s1.selectbox("Unidades", list(UNITS), help="Al cambiarlas, tus datos se convierten.")
detail = s2.radio(
    "Nivel de detalle",
    ["Resumen", "Explicado", "Paso a paso"],
    index=1,
    horizontal=True,
    help="Resumen: solo resultados. Explicado: interpretación y gráficos. Paso a paso: además, las ecuaciones con tus números.",
)
explain, steps = detail != "Resumen", detail == "Paso a paso"

u = UNITS[system]
su, sf = u["stress"]
lu, lf = u["length"]
au, af = u["area"]
mu_u, mf = u["moment"]

with st.expander("Variables", expanded=False):
    st.markdown(
        f"""
| Símbolo | Significado | Unidad | Tipo |
|---|---|---|---|
| f'c | Resistencia del concreto a compresión | {su} | Dato |
| fy | Fluencia del acero | {su} | Dato |
| Es | Módulo de elasticidad del acero | {su} | Dato |
| b, h | Ancho y peralte total | {lu} | Dato |
| d | Peralte efectivo (cara comprimida al centro del acero) | {lu} | Dato o resultado |
| Mu | Momento último (factorizado) | {mu_u} | Dato |
| As | Área de acero a tensión | {au} | Dato o resultado |
| a, c | Peralte del bloque de compresión y del eje neutro | {lu} | Resultado |
| β1 | a / c | — | Resultado |
| ρ, ρb | Cuantía As/(b·d) y cuantía balanceada | — | Resultado |
| ω | Índice de refuerzo ρ·fy/f'c | — | Resultado |
| εs, εy | Deformación del acero en la falla y de fluencia | — | Resultado |
| Mn, φMn | Momento ideal y de diseño | {mu_u} | Resultado |
| φ | Factor de reducción de capacidad (0.9 en flexión) | — | Dato |
        """
    )

# ---------------------------------------------------------
# 1. Datos y dibujo
# ---------------------------------------------------------

with st.container(border=True):
    st.subheader("1. Datos")
    mode = st.radio(
        "Qué quieres hacer",
        ["Hallar As (sección conocida)", "Hallar peralte y As", "Revisar un As dado"],
        horizontal=True,
    )
    st.button("Cargar el Ejemplo 4.2 del libro", on_click=_load, args=(EXAMPLE_4_2,))

    inputs, drawing = st.columns([1.1, 1])
    with inputs:
        st.markdown("**Materiales**")
        m1, m2 = st.columns(2)
        fc = number(m1, "f'c", "fc", u["stress"], 0.001)
        fy = number(m2, "fy", "fy", u["stress"], 0.001)
        es = number(m1, "Es", "es", u["stress"], 0.001)
        phi = m2.number_input("φ (flexión)", min_value=0.5, max_value=1.0, value=PHI_FLEXURE, step=0.05)

        st.markdown("**Sección** (el dibujo se actualiza con cada cambio)")
        d_from_h = False
        if mode != "Hallar peralte y As":
            d_from_h = st.radio("Peralte", ["Desde h", "Ingresar d"], horizontal=True) == "Desde h"
        g1, g2 = st.columns(2)
        b = number(g1, "Ancho, b", "b", u["length"], 0.001)
        if mode != "Hallar peralte y As":
            if d_from_h:
                h = number(g2, "Peralte total, h", "h", u["length"], 0.001)
            else:
                d = number(g2, "Peralte efectivo, d", "d", u["length"], 0.001)
        cover = number(g1, "Recubrimiento libre", "cover", u["length"])
        stirrup = number(g2, "ø estribo", "stirrup", u["length"])
        db = number(g1, "ø barra (una capa)", "db", u["length"], 0.001)
        layer = cover + stirrup + db / 2.0
        if mode != "Hallar peralte y As" and d_from_h:
            d = h - layer

        mu = None
        if mode != "Revisar un As dado":
            st.markdown("**Momento**")
            source = st.radio("Momento último", ["Mu directo", "A partir de cargas de servicio"], horizontal=True)
            if source == "Mu directo":
                mu = number(st, "Mu", "mu", u["moment"], 0.000001)
            else:
                l1, l2 = st.columns(2)
                md = number(l1, "M carga muerta", "md", u["moment"])
                ml = number(l2, "M carga viva", "ml", u["moment"])
                fd = l1.number_input("Factor de D", min_value=1.0, value=1.4, step=0.1)
                fl = l2.number_input("Factor de L", min_value=1.0, value=1.7, step=0.1)
                mu = fd * md + fl * ml
                st.caption(f"Mu = {fd:g}·D + {fl:g}·L = {mu / mf:.3f} {mu_u}")
        else:
            st.markdown("**Acero colocado**")
            as_given = number(st, "As", "as_", u["area"], 0.000001)

    with drawing:
        picture = st.empty()
        picture_note = st.empty()


def draw(depth, section=None):
    """Dibuja la sección con los datos actuales; con resultados agrega barras, bloque y eje neutro."""
    total = h if d_from_h else depth + layer
    n_bars = a = c = None
    if section is not None:
        bar_area = math.pi * db**2 / 4.0
        n_bars = max(2, math.ceil(section["as"] / bar_area - 1e-9))
        a, c = section["a"] / lf, section["c"] / lf
    picture.plotly_chart(
        section_figure(b / lf, total / lf, depth / lf, cover / lf, stirrup / lf, db / lf, lu, n_bars, a, c),
        use_container_width=True,
    )
    if n_bars:
        clear = (b - 2 * (cover + stirrup) - n_bars * db) / (n_bars - 1)
        text = f"Referencial: {n_bars} barras ø {db / lf:.2f} {lu} = {n_bars * bar_area / af:.2f} {au}."
        if clear < 0:
            picture_note.warning(text + " No caben en una sola capa.")
        else:
            picture_note.caption(text + f" Separación libre {clear / lf:.2f} {lu} (verificar el mínimo de norma).")


# ---------------------------------------------------------
# 2. Resultado
# ---------------------------------------------------------

try:
    if mode != "Hallar peralte y As" and d <= 0:
        raise ValueError("El peralte efectivo resulta nulo o negativo: revisa h, recubrimiento y diámetros.")
    lim = limits(fc, fy, es)

    if mode == "Hallar As (sección conocida)":
        design = design_area(mu, b, d, fc, fy, es, phi)
        if not design["fits"]:
            draw(d)
            d_min = design_depth(mu, b, lim["rho_max"], fc, fy, es, phi)["d"]
            st.error(
                f"La sección no alcanza como simplemente reforzada: con ρmax resiste φMn = "
                f"{design['mu_max'] / mf:.3f} {mu_u} < Mu = {mu / mf:.3f} {mu_u}. "
                f"Aumenta d a por lo menos {d_min / lf:.2f} {lu}, ensancha la viga o usa acero a compresión."
            )
            st.stop()
        section = design["section"]
    elif mode == "Hallar peralte y As":
        rho_fraction = st.slider(
            "Cuantía de diseño como fracción de ρmax (1.0 = peralte mínimo)",
            min_value=float(np.ceil(lim["rho_min"] / lim["rho_max"] * 100) / 100),
            max_value=1.0,
            value=1.0,
            step=0.01,
        )
        design = design_depth(mu, b, rho_fraction * lim["rho_max"], fc, fy, es, phi)
        section, d = design["section"], design["d"]
    else:
        section = analyze(b, d, as_given, fc, fy, es, phi)
except ValueError as error:
    st.error(str(error))
    st.stop()

draw(d, section)

with st.container(border=True):
    st.subheader("2. Resultado")

    r1, r2, r3, r4 = st.columns(4)
    r1.metric(f"As ({au})", f"{section['as'] / af:.2f}")
    r2.metric(f"d ({lu})", f"{d / lf:.2f}")
    r3.metric(f"φMn ({mu_u})", f"{section['phi_mn'] / mf:.3f}")
    r4.metric("ρ / ρmax", f"{section['rho'] / section['rho_max']:.2f}")

    if not section["ok_max"]:
        st.error(f"ρ supera 0.75 ρb (falla: {section['failure']}), sin la ductilidad exigida. No cumple.")
    elif not section["ok_min"]:
        st.error("ρ es menor que ρmin: la falla sería repentina al agrietarse la sección. No cumple.")
    else:
        st.success("Cumple ρmin ≤ ρ ≤ ρmax: falla a tensión (dúctil).")

    if mode == "Hallar As (sección conocida)" and design["min_governs"]:
        st.info("Gobierna el acero mínimo: el momento pide menos que ρmin.")
    if mode == "Hallar peralte y As":
        st.caption(f"Peralte total correspondiente: h = d + {layer / lf:.2f} = {(d + layer) / lf:.2f} {lu}.")
        if rho_fraction > 0.99:
            st.info("El peralte mínimo exige mucho acero y puede dar deflexiones excesivas; no suele ser económico (p. 79).")

    if explain:
        ratio = section["eps_s"] / section["eps_y"]
        yields = "fluye antes de que el concreto se aplaste" if ratio > 1 else "no llega a fluir cuando el concreto se aplasta"
        st.markdown(
            f"**En palabras simples:** el acero {yields} (se deforma {ratio:.1f} veces su fluencia). "
            f"La viga usa el {100 * section['rho'] / section['rho_b']:.0f} % del acero balanceado; el máximo permitido es 75 %."
        )
        if section["failure"] == "tensión":
            fy_limit = fy_for_compression_failure(section["rho"], fc, es)
            st.caption(
                f"Si la fluencia real del acero superara {fy_limit / sf:,.0f} {su} "
                f"({fy_limit / fy:.2f} fy), esta sección fallaría a compresión (p. 79)."
            )

# ---------------------------------------------------------
# Paso a paso, con los números del usuario
# ---------------------------------------------------------

if steps:
    with st.container(border=True):
        st.subheader("Paso a paso")

        fc_, fy_, es_ = fc / sf, fy / sf, es / sf
        b_, d_ = b / lf, d / lf
        k_ = EPS_CU * es_
        raw = u["raw"]
        per_moment = mf / (sf * lf**3)  # unidades de `raw` en una unidad de momento
        a_, c_, as_, fs_ = section["a"] / lf, section["c"] / lf, section["as"] / af, section["fs"] / sf
        rho = section["rho"]

        st.markdown(f"**Límites del material** — β1 = {lim['beta1']:.3f}")
        st.latex(
            rf"\rho_b=\frac{{0.85 f'_c\beta_1}}{{f_y}}\,\frac{{0.003E_s}}{{0.003E_s+f_y}}"
            rf"=\frac{{0.85({fc_:.4g})({lim['beta1']:.3f})}}{{{fy_:.5g}}}\,\frac{{{k_:.0f}}}{{{k_:.0f}+{fy_:.5g}}}={lim['rho_b']:.5f}"
        )
        st.latex(
            rf"\rho_{{max}}=0.75\rho_b={lim['rho_max']:.5f}\qquad "
            rf"\rho_{{min}}=\frac{{{RHO_MIN_COEF / sf:.4g}}}{{f_y}}={lim['rho_min']:.5f}"
        )

        if mode == "Hallar As (sección conocida)":
            mu_raw = mu / mf * per_moment
            rn = mu_raw / (phi * b_ * d_**2)
            st.markdown("**Cuantía requerida** (raíz menor de la Ec. 4.22)")
            st.latex(rf"R_n=\frac{{M_u}}{{\varphi b d^2}}=\frac{{{mu_raw:,.0f}}}{{{phi:g}({b_:.4g})({d_:.4g})^2}}={rn:.4g}\ \text{{{su}}}")
            st.latex(
                rf"\rho=\frac{{0.85f'_c}}{{f_y}}\left(1-\sqrt{{1-\frac{{2R_n}}{{0.85f'_c}}}}\right)={design['rho_req']:.5f}"
            )
            st.latex(rf"A_s=\max(\rho,\rho_{{min}})\,bd={rho:.5f}({b_:.4g})({d_:.4g})={as_:.3f}\ \text{{{au}}}")
        elif mode == "Hallar peralte y As":
            mu_raw = mu / mf * per_moment
            rn = rho * fy_ * (1 - rho * fy_ / (1.7 * fc_))
            st.markdown("**Peralte para la cuantía elegida**")
            st.latex(rf"R_n=\rho f_y\left(1-\frac{{\rho f_y}}{{1.7f'_c}}\right)={rn:.4g}\ \text{{{su}}}")
            st.latex(rf"d=\sqrt{{\frac{{M_u}}{{\varphi b R_n}}}}=\sqrt{{\frac{{{mu_raw:,.0f}}}{{{phi:g}({b_:.4g})({rn:.4g})}}}}={d_:.3f}\ \text{{{lu}}}")
            st.latex(rf"A_s=\rho bd={rho:.5f}({b_:.4g})({d_:.4g})={as_:.3f}\ \text{{{au}}}")

        st.markdown("**Equilibrio y resistencia**")
        if rho <= lim["rho_b"]:
            st.latex(rf"a=\frac{{A_s f_y}}{{0.85 f'_c b}}=\frac{{({as_:.4g})({fy_:.5g})}}{{0.85({fc_:.4g})({b_:.4g})}}={a_:.3f}\ \text{{{lu}}}")
        else:
            st.latex(
                rf"\left(\frac{{0.85f'_c}}{{0.003E_s\rho}}\right)a^2+ad-\beta_1d^2=0\ \Rightarrow\ a={a_:.3f}\ \text{{{lu}}}\quad(4.9)"
            )
            st.latex(rf"f_s=0.003E_s\frac{{\beta_1 d-a}}{{a}}={fs_:.5g}\ \text{{{su}}}<f_y")
        st.latex(rf"c=a/\beta_1={c_:.3f}\ \text{{{lu}}}\qquad \varepsilon_s=0.003\frac{{d-c}}{{c}}={section['eps_s']:.5f}")
        mn_raw = section["mn"] / mf * per_moment
        st.latex(
            rf"M_n=A_s f_s\left(d-\frac{{a}}{{2}}\right)=({as_:.4g})({fs_:.5g})\left({d_:.4g}-\frac{{{a_:.4g}}}{{2}}\right)"
            rf"={mn_raw:,.0f}\ \text{{{raw}}}"
        )
        st.latex(rf"\varphi M_n={phi:g}\,M_n={section['phi_mn'] / mf:.3f}\ \text{{{mu_u}}}")
        st.caption("El libro redondea a/(2d) como 0.59 ρfy/f'c; aquí se usa el valor exacto (1/1.7).")

# ---------------------------------------------------------
# 3 y 4. Diagramas
# ---------------------------------------------------------

if explain:
    with st.container(border=True):
        st.subheader("3. Deformaciones y fuerzas en la falla")

        depth, a, c = d / lf, section["a"] / lf, section["c"] / lf
        block = 0.85 * fc / sf
        fig = make_subplots(rows=1, cols=2, shared_yaxes=True, subplot_titles=("Deformaciones", "Bloque equivalente y fuerzas"))
        fig.add_trace(go.Scatter(x=[0, -EPS_CU, section["eps_s"], 0], y=[0, 0, depth, depth], mode="lines",
                                 line=dict(color="#8a8a8a"), name="ε"), row=1, col=1)
        fig.add_vline(x=0, line=dict(color="gray", width=1), row=1, col=1)
        fig.add_annotation(x=section["eps_s"], y=depth, text=f"εs = {section['eps_s']:.4f}", showarrow=False, yshift=-14, row=1, col=1)
        fig.add_annotation(x=-EPS_CU, y=0, text="εc = 0.003", showarrow=False, yshift=12, row=1, col=1)
        fig.add_shape(type="rect", x0=0, x1=block, y0=0, y1=a, fillcolor="rgba(46,125,50,0.3)",
                      line=dict(color="#2e7d32"), row=1, col=2)
        for y, text, color, sign in ((a / 2, "C", "#2e7d32", -1), (depth, "T", "#c62828", 1)):
            fig.add_trace(go.Scatter(x=[0, block], y=[y, y], mode="lines+markers+text",
                                     line=dict(color=color, width=3),
                                     marker=dict(symbol="arrow", size=[14, 0] if sign < 0 else [0, 14], angle=270 if sign < 0 else 90),
                                     text=["", f"  {text}"], textposition="top center", name=text), row=1, col=2)
        for col in (1, 2):
            fig.add_hline(y=c, line=dict(color="gray", dash="dot", width=1), row=1, col=col)
            fig.update_yaxes(range=[depth * 1.2, -depth * 0.1], row=1, col=col)
        fig.update_yaxes(title_text=f"Profundidad ({lu})", row=1, col=1)
        fig.update_xaxes(title_text="ε", row=1, col=1)
        fig.update_xaxes(title_text=su, row=1, col=2)
        fig.update_layout(template="plotly_white", height=420, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Compresión en verde. a = {a:.2f} {lu}; c = {c:.2f} {lu}; brazo jd = {section['j'] * depth:.2f} {lu}.")

    with st.container(border=True):
        st.subheader("4. Resistencia vs. área de acero")

        rho_end = max(1.6 * section["rho_b"], 1.1 * section["rho"])
        curve = [analyze(b, d, r * b * d, fc, fy, es, phi) for r in np.linspace(rho_end / 200, rho_end, 200)]
        areas = [p["as"] / af for p in curve]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=areas, y=[p["mn"] / mf for p in curve], name="Mn (ideal)", line=dict(color="#666666", dash="dash")))
        fig.add_trace(go.Scatter(x=areas, y=[p["phi_mn"] / mf for p in curve], name="φMn (diseño)", line=dict(color="#1565c0", width=3)))
        fig.add_trace(go.Scatter(x=[section["as"] / af], y=[section["phi_mn"] / mf], mode="markers", name="Sección",
                                 marker=dict(size=12, color="#c62828")))
        if mu is not None:
            fig.add_hline(y=mu / mf, line=dict(color="#c62828", width=1), annotation_text="Mu")
        for ratio, label in ((section["rho_min"], "ρmin"), (section["rho_max"], "ρmax"), (section["rho_b"], "ρb")):
            fig.add_vline(x=ratio * b * d / af, line=dict(color="gray", dash="dot", width=1), annotation_text=label)
        fig.update_layout(xaxis_title=f"As ({au})", yaxis_title=f"Momento ({mu_u})", template="plotly_white", height=450, hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Pasado ρb (falla a compresión), agregar acero casi no aumenta la resistencia (p. 73).")

    with st.expander("Valores intermedios", expanded=False):
        rows = [
            ("β1", section["beta1"], "—"), ("ρ", section["rho"], "—"), ("ρmin", section["rho_min"], "—"),
            ("ρmax = 0.75 ρb", section["rho_max"], "—"), ("ρb", section["rho_b"], "—"), ("ω", section["omega"], "—"),
            ("ω máx", section["omega_max"], "—"), ("a", section["a"] / lf, lu), ("c", section["c"] / lf, lu),
            ("j", section["j"], "—"), ("εs", section["eps_s"], "—"), ("εs / εy", section["eps_s"] / section["eps_y"], "—"),
            ("fs", section["fs"] / sf, su), ("Mn", section["mn"] / mf, mu_u),
        ]
        st.dataframe(
            pd.DataFrame([{"Variable": n, "Valor": f"{v:,.4g}", "Unidad": unit} for n, v, unit in rows]),
            hide_index=True,
            use_container_width=True,
        )

    if mode == "Hallar As (sección conocida)":
        with st.expander("Método de prueba y error con el brazo jd (p. 79)", expanded=False):
            j0 = st.number_input("j supuesto inicial", min_value=0.5, max_value=0.99, value=0.87, step=0.01)
            try:
                trial = lever_arm_iterations(mu, b, d, fc, fy, j0=j0, phi=phi)
            except ValueError as error:
                st.error(str(error))
            else:
                st.dataframe(
                    pd.DataFrame([
                        {"Iteración": t["iter"], "j supuesto": round(t["j_supuesto"], 4), f"As ({au})": round(t["as"] / af, 3),
                         f"a ({lu})": round(t["a"] / lf, 3), "j calculado": round(t["j_calculado"], 4)}
                        for t in trial
                    ]),
                    hide_index=True,
                    use_container_width=True,
                )
                st.caption("Este método no aplica ρmin; la tabla converge al As que pide el momento.")

    with st.expander("Tabla 4.1 — límites para materiales usuales", expanded=False):
        table = []
        for f_c in (3000, 4000, 5000):
            for f_y in (40000, 60000):
                t = limits(f_c * PSI, f_y * PSI)
                table.append({f"f'c ({su})": round(f_c * PSI / sf, 1), f"fy ({su})": round(f_y * PSI / sf, 1),
                              "ρmax": round(t["rho_max"], 4), "ω máx": round(t["omega_max"], 3),
                              "a máx / d": round(t["a_max_d"], 3)})
        st.dataframe(pd.DataFrame(table), hide_index=True, use_container_width=True)
