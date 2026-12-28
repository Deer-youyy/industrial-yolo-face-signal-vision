"""
Native Microsoft Word Office Math Markup Language (OMML / <m:oMath>) Builder.
Generates authentic, editable Microsoft Word Equation Editor formulas (stacked fractions,
under-over big summations, scaling norms/delimiters, italic math variables, upright operators,
Cambria Math) for all 9 thesis equations (3-1) through (5-1).
"""

from __future__ import annotations

from docx.oxml import parse_xml

M_NS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def _r(text: str, upright: bool = False, sz_half_pt: int = 21) -> str:
    """Single OMML math run (<m:r>) in Cambria Math."""
    esc = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if upright else ""
    return (
        f"<m:r>{sty}"
        f'<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math" w:cs="Cambria Math"/>'
        f'<w:sz w:val="{sz_half_pt}"/><w:szCs w:val="{sz_half_pt}"/></w:rPr>'
        f'<m:t xml:space="preserve">{esc}</m:t></m:r>'
    )


def _sub(base_xml: str, sub_xml: str) -> str:
    return f"<m:sSub><m:e>{base_xml}</m:e><m:sub>{sub_xml}</m:sub></m:sSub>"


def _sup(base_xml: str, sup_xml: str) -> str:
    return f"<m:sSup><m:e>{base_xml}</m:e><m:sup>{sup_xml}</m:sup></m:sSup>"


def _subsup(base_xml: str, sub_xml: str, sup_xml: str) -> str:
    return f"<m:sSubSup><m:e>{base_xml}</m:e><m:sub>{sub_xml}</m:sub><m:sup>{sup_xml}</m:sup></m:sSubSup>"


def _frac(num_xml: str, den_xml: str) -> str:
    return f"<m:f><m:num>{num_xml}</m:num><m:den>{den_xml}</m:den></m:f>"


def _delim(inner_xml: str, beg: str = "(", end: str = ")") -> str:
    return (
        f'<m:d><m:dPr><m:begChr m:val="{beg}"/><m:endChr m:val="{end}"/></m:dPr>'
        f"<m:e>{inner_xml}</m:e></m:d>"
    )


def _sum(sub_xml: str, sup_xml: str, expr_xml: str) -> str:
    return (
        '<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/></m:naryPr>'
        f"<m:sub>{sub_xml}</m:sub><m:sup>{sup_xml}</m:sup><m:e>{expr_xml}</m:e></m:nary>"
    )


def _lim_low(base_xml: str, lim_xml: str) -> str:
    return f"<m:limLow><m:e>{base_xml}</m:e><m:lim>{lim_xml}</m:lim></m:limLow>"


def _wrap_omath(inner_xml: str):
    xml = f"<m:oMath {M_NS}>{inner_xml}</m:oMath>"
    return parse_xml(xml)


def build_omml_equation(eq_id: str):
    """Return an lxml <m:oMath> element for the given equation key."""
    if eq_id == "3-1":
        # min_{s, R, t} (1/5) sum_{i=1}^5 || (s R p_i + t) - q_i ||_2^2, s.t. R^T R = I, det(R) = 1
        norm_inner = _delim(_r("s") + _r("R") + _sub(_r("p"), _r("i")) + _r("+") + _r("t")) + _r("−") + _sub(_r("q"), _r("i"))
        norm_sq = _subsup(_delim(norm_inner, "‖", "‖"), _r("2", True), _r("2", True))
        lhs = (
            _lim_low(_r("min", True), _r("s,R,t"))
            + _frac(_r("1", True), _r("5", True))
            + _sum(_r("i") + _r("=", True) + _r("1", True), _r("5", True), norm_sq)
            + _r(",  ", True)
            + _r("s.t. ", True)
            + _sup(_r("R"), _r("T", True)) + _r("R") + _r("=", True) + _r("I")
            + _r(", ", True)
            + _r("det", True) + _delim(_r("R")) + _r("=", True) + _r("1", True)
        )
        return _wrap_omath(lhs)

    if eq_id == "3-2":
        # q = 0.45 min(1, V_blur / 250) + 0.35 min(r_yaw, 1 / r_yaw) + 0.20 (1 - |L_mean - 135| / 135)
        v_blur = _sub(_r("V"), _r("blur", True))
        r_yaw = _sub(_r("r"), _r("yaw", True))
        l_mean = _sub(_r("L"), _r("mean", True))
        t1 = _r("0.45", True) + _r("⋅", True) + _r("min", True) + _delim(_r("1,", True) + _frac(v_blur, _r("250", True)))
        t2 = _r("0.35", True) + _r("⋅", True) + _r("min", True) + _delim(r_yaw + _r(",", True) + _frac(_r("1", True), r_yaw))
        t3 = _r("0.20", True) + _r("⋅", True) + _delim(_r("1", True) + _r("−", True) + _frac(_delim(l_mean + _r("−", True) + _r("135", True), "|", "|"), _r("135", True)))
        return _wrap_omath(_r("q") + _r("=", True) + t1 + _r("+", True) + t2 + _r("+", True) + t3)

    if eq_id == "3-3":
        # L_ArcFace = - (1/N) sum_{i=1}^N log( exp(s cos(theta_{y_i} + m)) / (exp(s cos(theta_{y_i} + m)) + sum_{j!=y_i} exp(s cos(theta_j))) )
        theta_yi = _sub(_r("θ"), _sub(_r("y"), _r("i")))
        theta_j = _sub(_r("θ"), _r("j"))
        num = _r("exp", True) + _delim(_r("s") + _r("⋅", True) + _r("cos", True) + _delim(theta_yi + _r("+", True) + _r("m")))
        den_sum = _sum(_r("j") + _r("≠", True) + _sub(_r("y"), _r("i")), _r(""), _r("exp", True) + _delim(_r("s") + _r("⋅", True) + _r("cos", True) + _delim(theta_j)))
        frac = _frac(num, num + _r("+", True) + den_sum)
        expr = (
            _sub(_r("L"), _r("ArcFace", True))
            + _r("= −", True)
            + _frac(_r("1", True), _r("N"))
            + _sum(_r("i") + _r("=", True) + _r("1", True), _r("N"), _r("log", True) + _delim(frac, "[", "]"))
        )
        return _wrap_omath(expr)

    if eq_id == "3-4":
        # e_bar = (sum_{k=1}^K q_k e_k) / || sum_{k=1}^K q_k e_k ||_2 ;  KNOWN <=> (s_1 >= tau_high) and (s_1 - s_2 >= delta_margin)
        qe_sum = _sum(_r("k") + _r("=", True) + _r("1", True), _r("K"), _sub(_r("q"), _r("k")) + _sub(_r("e"), _r("k")))
        part1 = _r("ē") + _r("=", True) + _frac(qe_sum, _sub(_delim(qe_sum, "‖", "‖"), _r("2", True)))
        cond1 = _delim(_sub(_r("s"), _r("1", True)) + _r("≥", True) + _sub(_r("τ"), _r("high", True)))
        cond2 = _delim(_sub(_r("s"), _r("1", True)) + _r("−", True) + _sub(_r("s"), _r("2", True)) + _r("≥", True) + _sub(_r("δ"), _r("margin", True)))
        part2 = _r("KNOWN", True) + _r(" ⇔ ", True) + cond1 + _r(" ∧ ", True) + cond2
        return _wrap_omath(part1 + _r(",   ", True) + part2)

    if eq_id == "3-5":
        # S_c = 0.50 rho_full(c) + 0.50 rho_zone(c, Z_c) + 0.20 I(rho_zone > 0.03) rho_white(Z_c)
        z_c = _sub(_r("Z"), _r("c"))
        expr = (
            _sub(_r("S"), _r("c"))
            + _r("=", True)
            + _r("0.50", True) + _sub(_r("ρ"), _r("full", True)) + _delim(_r("c"))
            + _r("+", True)
            + _r("0.50", True) + _sub(_r("ρ"), _r("zone", True)) + _delim(_r("c,") + z_c)
            + _r("+", True)
            + _r("0.20", True) + _r("𝕀", True) + _delim(_sub(_r("ρ"), _r("zone", True)) + _r(">", True) + _r("0.03", True))
            + _sub(_r("ρ"), _r("white", True)) + _delim(z_c)
        )
        return _wrap_omath(expr)

    if eq_id == "3-6":
        # L_ML = -(1/3) sum_{c=1}^3 [ y_c log sigma(z_c) + (1 - y_c) log(1 - sigma(z_c)) ],  sigma(z_c) = 1 / (1 + e^{-z_c})
        y_c = _sub(_r("y"), _r("c"))
        z_c = _sub(_r("z"), _r("c"))
        sig_z = _r("σ") + _delim(z_c)
        inner = y_c + _r("log", True) + sig_z + _r("+", True) + _delim(_r("1", True) + _r("−", True) + y_c) + _r("log", True) + _delim(_r("1", True) + _r("−", True) + sig_z)
        part1 = _sub(_r("L"), _r("ML", True)) + _r("= −", True) + _frac(_r("1", True), _r("3", True)) + _sum(_r("c") + _r("=", True) + _r("1", True), _r("3", True), _delim(inner, "[", "]"))
        part2 = sig_z + _r("=", True) + _frac(_r("1", True), _r("1", True) + _r("+", True) + _sup(_r("e"), _r("−", True) + z_c))
        return _wrap_omath(part1 + _r(",   ", True) + part2)

    if eq_id == "3-7":
        # p_fused(c) = max(0.75 p_nn(c) + 0.25 p_opt(c), I(p_opt(c) >= 0.85) p_opt(c))
        p_nn = _sub(_r("p"), _r("nn", True)) + _delim(_r("c"))
        p_opt = _sub(_r("p"), _r("opt", True)) + _delim(_r("c"))
        expr = (
            _sub(_r("p"), _r("fused", True)) + _delim(_r("c"))
            + _r("=", True)
            + _r("max", True)
            + _delim(
                _r("0.75", True) + p_nn + _r("+", True) + _r("0.25", True) + p_opt
                + _r(", ", True)
                + _r("𝕀", True) + _delim(p_opt + _r("≥", True) + _r("0.85", True)) + p_opt
            )
        )
        return _wrap_omath(expr)

    if eq_id == "3-8":
        # D = (sum_{s_k=1} Delta t_k) / T_valid,  f_blink = (M - 1) / (t_M^up - t_1^up)  (M >= 2)
        d_part = _r("D") + _r("=", True) + _frac(_sum(_sub(_r("s"), _r("k")) + _r("=", True) + _r("1", True), _r(""), _r("Δ", True) + _sub(_r("t"), _r("k"))), _sub(_r("T"), _r("valid", True)))
        f_part = _sub(_r("f"), _r("blink", True)) + _r("=", True) + _frac(_r("M") + _r("−", True) + _r("1", True), _subsup(_r("t"), _r("M"), _r("↑", True)) + _r("−", True) + _subsup(_r("t"), _r("1", True), _r("↑", True))) + _r("  ", True) + _delim(_r("M") + _r("≥", True) + _r("2", True))
        return _wrap_omath(d_part + _r(",   ", True) + f_part)

    if eq_id == "5-1":
        # FAR(tau) = N_FA(tau) / N_imp,  TAR(tau) = N_TA(tau) / N_gen,  EER = FAR(tau*) = 1 - TAR(tau*)
        p1 = _r("FAR", True) + _delim(_r("τ")) + _r("=", True) + _frac(_sub(_r("N"), _r("FA", True)) + _delim(_r("τ")), _sub(_r("N"), _r("imp", True)))
        p2 = _r("TAR", True) + _delim(_r("τ")) + _r("=", True) + _frac(_sub(_r("N"), _r("TA", True)) + _delim(_r("τ")), _sub(_r("N"), _r("gen", True)))
        tau_s = _sup(_r("τ"), _r("*", True))
        p3 = _r("EER", True) + _r("=", True) + _r("FAR", True) + _delim(tau_s) + _r("=", True) + _r("1", True) + _r("−", True) + _r("TAR", True) + _delim(tau_s)
        return _wrap_omath(p1 + _r(",   ", True) + p2 + _r(",   ", True) + p3)

    raise ValueError(f"Unknown equation id: {eq_id}")
