"""Flexión de vigas rectangulares simplemente reforzadas (solo acero a tensión).

Referencia: R. Park y T. Paulay, *Estructuras de Concreto Reforzado*, Limusa, cap. 4, §4.1.1 y §4.1.2
(pp. 65-80). Los números de ecuación de los comentarios son los del libro.

Unidades internas: N, mm, MPa; momentos en N·mm. La cuantía es adimensional.
"""

import math

PSI = 0.006894757  # MPa
KGF_CM2 = 0.0980665  # MPa
EPS_CU = 0.003
ES_DEFAULT = 29e6 * PSI  # MPa (29 x 10^6 lb/plg², valor del libro)
PHI_FLEXURE = 0.9
MAX_FRACTION = 0.75  # rho_max = 0.75 rho_b
RHO_MIN_COEF = 200.0 * PSI  # MPa; rho_min = 200/fy con fy en lb/plg² (1.38/fy en N/mm²)


def beta1(fc):
    """Factor del bloque rectangular: 0.85 hasta 4000 lb/plg², -0.05 por cada 1000 más, mínimo 0.65."""
    return min(0.85, max(0.65, 0.85 - 0.05 * (fc / PSI - 4000.0) / 1000.0))


def _check_positive(**values):
    for name, value in values.items():
        if not value > 0:
            raise ValueError(f"{name} debe ser mayor que cero.")


def limits(fc, fy, es=ES_DEFAULT):
    """Cuantías límite de la sección (independientes de b y d)."""
    _check_positive(fc=fc, fy=fy, es=es)
    b1 = beta1(fc)
    cb_d = EPS_CU * es / (EPS_CU * es + fy)  # Ec. 4.11
    ab_d = b1 * cb_d  # Ec. 4.12
    rho_b = 0.85 * fc * ab_d / fy  # Ec. 4.13 / 4.14
    rho_max = MAX_FRACTION * rho_b  # Ec. 4.18
    return {
        "beta1": b1,
        "cb_d": cb_d,
        "ab_d": ab_d,
        "rho_b": rho_b,
        "rho_max": rho_max,
        "omega_max": rho_max * fy / fc,  # Ec. 4.20
        "a_max_d": MAX_FRACTION * ab_d,  # Ec. 4.21
        "rho_min": RHO_MIN_COEF / fy,
    }


def fy_for_compression_failure(rho, fc, es=ES_DEFAULT):
    """Fluencia real del acero a partir de la cual una sección con cuantía `rho` falla a compresión (p. 79).

    Es el fy que hace rho_b = rho en la Ec. 4.14.
    """
    _check_positive(rho=rho, fc=fc, es=es)
    k = 0.85 * fc * beta1(fc) * EPS_CU * es
    q = EPS_CU * es
    return (-rho * q + math.sqrt((rho * q) ** 2 + 4.0 * rho * k)) / (2.0 * rho)


def analyze(b, d, as_, fc, fy, es=ES_DEFAULT, phi=PHI_FLEXURE):
    """Resistencia a flexión de una sección con área de acero conocida."""
    _check_positive(b=b, d=d, as_=as_, phi=phi)
    lim = limits(fc, fy, es)
    b1 = lim["beta1"]
    rho = as_ / (b * d)

    if rho <= lim["rho_b"]:  # falla a tensión (o balanceada): fs = fy
        a = as_ * fy / (0.85 * fc * b)  # Ec. 4.5
        fs = fy
    else:  # falla a compresión: fs < fy, Ec. 4.9: k a² + d a - b1 d² = 0
        k = 0.85 * fc / (EPS_CU * es * rho)
        a = (-d + math.sqrt(d * d + 4.0 * k * b1 * d * d)) / (2.0 * k)
        fs = EPS_CU * es * (b1 * d - a) / a  # Ec. 4.8b

    c = a / b1
    mn = as_ * fs * (d - 0.5 * a)  # Ec. 4.6a / 4.10

    if math.isclose(rho, lim["rho_b"], rel_tol=1e-3):
        failure = "balanceada"
    elif rho < lim["rho_b"]:
        failure = "tensión"
    else:
        failure = "compresión"

    return {
        **lim,
        "as": as_,
        "rho": rho,
        "omega": rho * fy / fc,
        "a": a,
        "c": c,
        "j": 1.0 - 0.5 * a / d,
        "fs": fs,
        "eps_s": EPS_CU * (d - c) / c,
        "eps_y": fy / es,
        "mn": mn,
        "phi_mn": phi * mn,
        "failure": failure,
        "ok_max": rho <= lim["rho_max"] * (1.0 + 1e-9),
        "ok_min": rho >= lim["rho_min"] * (1.0 - 1e-9),
    }


def design_area(mu, b, d, fc, fy, es=ES_DEFAULT, phi=PHI_FLEXURE):
    """Área de acero para resistir `mu` con la sección b x d conocida (Ec. 4.22).

    Se toma la raíz menor de la ecuación cuadrática (Fig. 4.7). Si la sección no alcanza con rho_max,
    `fits` es False y no se entrega área.
    """
    _check_positive(mu=mu, b=b, d=d, phi=phi)
    lim = limits(fc, fy, es)
    rn = mu / (phi * b * d * d)  # = rho fy (1 - rho fy / (1.7 fc))
    mu_max = analyze(b, d, lim["rho_max"] * b * d, fc, fy, es, phi)["phi_mn"]
    result = {**lim, "mu_max": mu_max, "fits": mu <= mu_max * (1.0 + 1e-9)}
    if not result["fits"]:
        return result

    m = fy / (0.85 * fc)
    rho_req = (1.0 - math.sqrt(1.0 - 2.0 * m * rn / fy)) / m
    rho = max(rho_req, lim["rho_min"])
    result.update(rho_req=rho_req, min_governs=rho_req < lim["rho_min"], section=analyze(b, d, rho * b * d, fc, fy, es, phi))
    return result


def design_depth(mu, b, rho, fc, fy, es=ES_DEFAULT, phi=PHI_FLEXURE):
    """Peralte efectivo necesario para resistir `mu` con la cuantía `rho` (rho_max da el peralte mínimo)."""
    _check_positive(mu=mu, b=b, rho=rho, phi=phi)
    lim = limits(fc, fy, es)
    if rho > lim["rho_max"] * (1.0 + 1e-9):
        raise ValueError(f"ρ = {rho:.5f} supera ρmax = {lim['rho_max']:.5f}.")
    rn = rho * fy * (1.0 - rho * fy / (1.7 * fc))
    d = math.sqrt(mu / (phi * b * rn))
    return {**lim, "d": d, "section": analyze(b, d, rho * b * d, fc, fy, es, phi)}


def lever_arm_iterations(mu, b, d, fc, fy, j0=0.87, phi=PHI_FLEXURE, tol=1e-4, max_iter=30):
    """Método de prueba y error de la p. 79: suponer jd, hallar As, hallar a y corregir jd."""
    _check_positive(mu=mu, b=b, d=d, fc=fc, fy=fy, j0=j0, phi=phi)
    rows, j = [], j0
    for i in range(1, max_iter + 1):
        as_ = mu / (phi * fy * j * d)
        a = as_ * fy / (0.85 * fc * b)
        j_new = 1.0 - 0.5 * a / d
        if j_new <= 0:
            raise ValueError("La sección es demasiado pequeña para el momento pedido.")
        rows.append({"iter": i, "j_supuesto": j, "as": as_, "a": a, "j_calculado": j_new})
        if abs(j_new - j) < tol:
            break
        j = j_new
    return rows
