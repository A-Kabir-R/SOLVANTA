"""Illustrations as inline SVG. Colours come from assets/styles/main.css (classes) so that one file controls the look."""
import streamlit as st


def draw(html):
    """st.html removes SVG elements, st.markdown keeps them."""
    st.markdown(f"<div class='art'>{html}</div>", unsafe_allow_html=True)


MARK = ('<svg class="mark" viewBox="0 0 40 40" aria-hidden="true"><path class="m1" d="M20 4 37 12 20 20 3 12Z"/><path class="m2" d="M3 19 20 27 37 19"/>'
        '<path class="m3" d="M3 26 20 34 37 26"/></svg>')


def _slab(cx, y, w, d, h, name):
    """One layer as a block seen from above: top face and two side faces."""
    return (f'<g class="slab {name}"><path class="left" d="M{cx - w} {y}L{cx} {y + d}V{y + d + h}L{cx - w} {y + h}Z"/>'
            f'<path class="right" d="M{cx + w} {y}L{cx} {y + d}V{y + d + h}L{cx + w} {y + h}Z"/>'
            f'<path class="top" d="M{cx} {y - d}L{cx + w} {y}L{cx} {y + d}L{cx - w} {y}Z"/></g>')


def solar_cell():
    cx, w, d = 208, 186, 78
    layers = [("fto", 170, 32, "FTO", "500 nm, front contact"), ("zno", 218, 10, "ZnO", "50 nm, collects electrons"),
              ("cst", 244, 118, "CdSeTe", "absorber, 0.18 to 3.3 µm"), ("back", 378, 24, "Back contact", "collects holes")]
    slabs = "".join(_slab(cx, y, w, d, h, n) for n, y, h, *_ in reversed(layers))
    labels = "".join(f'<path class="lead" d="M{cx + w + 4} {y + h / 2}H{cx + w + 30}"/><text class="name" x="{cx + w + 38}" y="{y + h / 2 + 1}">{t}</text>'
                     f'<text class="detail" x="{cx + w + 38}" y="{y + h / 2 + 20}">{u}</text>' for _, y, h, t, u in
                     [(n, y + {"fto": -20, "zno": 2}.get(n, 0), h, t, u) for n, y, h, t, u in layers])
    grains = ('<path class="grain" d="M60 268l14 40-10 34 12 34M112 290l-12 38 16 34-8 40M160 310l10 42-14 30 8 36M256 310l-10 40 14 32-8 38M306 290l12 36-14 38 8 36M354 268l-12 42 12 30-8 34"/>')
    rays = "".join(f'<g class="ray r{i}"><path d="M{x} {y}l22 78"/><path class="tip" d="M{x + 13} {y + 71}l10.500 13 3.500-16.500Z"/></g>'
                   for i, (x, y) in enumerate([(96, 52), (150, 30), (206, 22), (262, 40)]))
    carriers = "".join(f'<g class="carrier {k} c{i}"><circle cx="{x}" cy="{y}" r="9"/><path d="M{x - 4.5} {y}h9{"" if k == "electron" else f"M{x} {y - 4.5}v9"}"/></g>'
                       for i, (k, x, y) in enumerate([("electron", 92, 320), ("hole", 136, 336), ("electron", 284, 344), ("hole", 328, 322)]))
    draw('<svg class="cell" viewBox="0 0 640 500" role="img" aria-label="Layers of the simulated solar cell. Light enters through the FTO front contact, '
            'passes the ZnO layer and is absorbed in the CdSeTe layer above the back contact.">'
            f'{slabs}{grains}{carriers}{rays}{labels}<text class="detail" x="{cx - 178}" y="492">Layers not to scale</text></svg>')


def absorber():
    """Crystal of the absorber: metal atoms (Cd) paired with tellurium or, for about one atom in five, selenium."""
    bonds, atoms, n = [], [], 0
    for row in range(5):
        for col in range(12):
            x, y = 14 + col * 46 + (23 if row % 2 else 0), 20 + row * 50
            n += 1
            kind = "se" if (n * 7) % 9 in (0, 4) else "te"
            bonds.append(f"M{x} {y}V{y + 24}" + (f"L{x + 23} {y + 50}M{x} {y + 24}L{x - 23} {y + 50}" if row < 4 else ""))
            atoms.append(f'<circle class="cd" cx="{x}" cy="{y}" r="8"/><circle class="{kind}" cx="{x}" cy="{y + 24}" r="{8 if kind == "te" else 6.5}"/>')
    draw('<figure class="lattice"><svg viewBox="0 0 558 256" role="img" aria-label="Crystal lattice of CdSeTe. Selenium replaces part of the tellurium.">'
            f'<path class="bond" d="{"".join(bonds)}"/>{"".join(atoms)}</svg>'
            '<figcaption><span><i class="cd"></i>Cadmium</span><span><i class="te"></i>Tellurium</span><span><i class="se"></i>Selenium</span></figcaption></figure>')


ICONS = {
    "ranges": '<path d="M4 8h20M4 20h20"/><circle cx="10" cy="8" r="3"/><circle cx="18" cy="20" r="3"/>',
    "units": '<path d="M3 10h22v8H3zM8 10v4M13 10v5M18 10v4"/>',
    "sample": '<circle cx="6" cy="7" r="1.800"/><circle cx="15" cy="5" r="1.800"/><circle cx="22" cy="12" r="1.800"/><circle cx="10" cy="15" r="1.800"/><circle cx="18" cy="20" r="1.800"/><circle cx="6" cy="22" r="1.800"/>',
    "model": '<path d="M3 21C8 21 9 7 14 7s6 9 11 9"/><path class="faint" d="M3 17C8 17 9 3 14 3s6 9 11 9M3 25c5 0 6-14 11-14s6 9 11 9"/>',
    "pareto": '<path d="M4 4v20h20"/><path d="M8 7c8 1 13 6 14 13"/><circle cx="10" cy="17" r="1.600"/><circle cx="15" cy="19" r="1.600"/>',
    "best": '<path d="M14 3 25 8.500 14 14 3 8.500ZM3 14l11 5.500L25 14M3 19.500 14 25l11-5.500"/>',
}
WORKFLOW = [("ranges", "Your ranges", "Minimum and maximum for 12 inputs"), ("units", "Your units", "Converted to the units of the model"),
            ("sample", "Sobol sampling", "1,000 to 100,000 candidates"), ("model", "Four predictions", "Voc, Jsc, FF and PCE of every candidate"),
            ("pareto", "Optimisation", "Individual maxima and Pareto set"), ("best", "Best configurations", "Compare them and download")]


def workflow():
    draw('<ol class="flow">' + "".join(f'<li><svg viewBox="0 0 28 28" aria-hidden="true">{ICONS[i]}</svg><b>{t}</b><span>{d}</span></li>' for i, t, d in WORKFLOW) + "</ol>")


def cell_to_scale(thickness_um, label):
    """Layer stack with heights in proportion to the real thicknesses."""
    layers = [("fto", 0.5, "FTO, 500 nm"), ("zno", 0.05, "ZnO, 50 nm"), ("cst", thickness_um, f"CdSeTe, {label}")]
    total, height, y, parts = sum(t for _, t, _ in layers), 210, 6, []
    for name, t, text in layers:
        h = t / total * height
        ty = min(max(y + h / 2, 14), 208) + (8 if name == "zno" else 0)
        parts.append(f'<rect class="{name}" x="4" y="{y:.1f}" width="96" height="{max(h, 1.5):.1f}"/><path class="lead" d="M102 {y + h / 2:.1f}L112 {ty:.1f}"/><text class="detail" x="116" y="{ty + 5:.1f}">{text}</text>')
        y += h
    parts.append(f'<rect class="back" x="4" y="{y:.1f}" width="96" height="9"/><path class="lead" d="M102 {y + 5:.1f}L112 {y + 9:.1f}"/><text class="detail" x="116" y="{y + 14:.1f}">Back contact</text>')
    draw(f'<svg class="stack" viewBox="0 0 270 236" role="img" aria-label="Layer thicknesses drawn to scale: {", ".join(t for *_, t in layers)}">{"".join(parts)}</svg>')
