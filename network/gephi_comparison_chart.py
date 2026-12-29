"""Static paired bars with bounded label columns and explicit section spacing.

Contract: compare captured A/B ratios on a shared 0–1 axis. Terminal PNG/SVG;
labels wrap without truncation, row heights grow, sections reserve their own
header space. Captured palette colors identify graph categories; filled versus
outlined bars distinguish universities even when they share a palette.
"""
from html import escape
from network.gephi_chart_style import wrap_label, color_hex


def render_comparison_svg(rows, reference_label, current_label, palettes=None):
    palettes = palettes or {}
    styles = [palettes.get("reference") or {}, palettes.get("current") or {}]
    defaults = ["#2F6B5F", "#D97706"]
    width, plot_x, plot_width = 1120, 440, 570
    parts = []
    def text(x, y, value, size=13, **attrs):
        extra = " ".join(f'{key.replace("_", "-")}="{escape(str(val))}"' for key, val in attrs.items())
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" {extra}>{escape(str(value))}</text>')
    def series_color(index, row=None):
        palette = styles[index]
        candidates = []
        if row:
            name = str(row.get("display") or row.get("metric") or "").split(": ")[0]
            candidates = [name, "science:" + name, "technology:" + name]
        colors = palette.get("node_colors") or {}
        return next((color_hex(colors[key]) for key in candidates if color_hex(colors.get(key))), None) or color_hex(palette.get("dominant")) or defaults[index]
    text(32, 38, "University Network Comparison", 24, font_weight=700)
    text(32, 65, "Captured network ratios · shared 0–1 scale · filled = reference; outlined = current", 14)
    legends = [wrap_label(label, 460, 14) for label in (reference_label, current_label)]
    for i, lines in enumerate(legends):
        x = 32 + i * 548
        color = series_color(i)
        parts.append(f'<rect x="{x}" y="84" width="16" height="14" fill="{color if i == 0 else "white"}" stroke="{color}" stroke-width="2"/>')
        for n, line in enumerate(lines):
            text(x + 28, 96 + n * 19, line, 14)
    y = 100 + max(map(len, legends)) * 19 + 28
    scope = None
    for row in (r for r in rows if r.get("bounded_ratio")):
        if row.get("scope") != scope:
            if scope is not None:
                y += 24
            scope = row.get("scope")
            text(32, y, str(scope or "metrics").replace("_", " ").title(), 15, font_weight=700)
            for fraction in (0, .5, 1):
                text(plot_x + fraction * plot_width, y, f"{fraction:g}", 12, text_anchor="middle")
            parts.append(f'<line x1="{plot_x}" y1="{y+9}" x2="{plot_x+plot_width}" y2="{y+9}" stroke="#CBD2D9"/>')
            y += 26
        label = str(row.get("display") or row.get("metric") or "")
        lines = wrap_label(label, plot_x - 64, 14)
        row_height = max(60, len(lines) * 20 + 16)
        for n, line in enumerate(lines):
            text(32, y + 17 + n * 20, line, 14)
        for i, key in enumerate(("reference_value", "current_value")):
            value = max(0., min(1., float(row[key])))
            color = series_color(i, row)
            bar_y = y + 3 + i * 23
            parts.append(f'<rect x="{plot_x}" y="{bar_y}" width="{plot_width}" height="15" fill="#EEF1F3"/>')
            if value:
                parts.append(f'<rect class="data-bar" data-series="{i}" x="{plot_x}" y="{bar_y}" width="{value*plot_width:.3f}" height="15" fill="{color if i == 0 else "white"}" stroke="{color}" stroke-width="1.5"/>')
            text(plot_x + plot_width + 14, bar_y + 13, f"{value:.3f}", 13, font_weight=600)
        y += row_height
    y += 20
    notes = ["Colors follow captured node colors where available; each series keeps a fixed filled or outlined style.",
             "Category rows use their node color. Other rows use the most frequent color in the compared scope.",
             "Values derive from captured graph or selection state; full labels and values are retained in the CSV."]
    for note in notes:
        for line in wrap_label(note, width - 64, 13):
            text(32, y, line, 13)
            y += 19
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{y+20}" viewBox="0 0 {width} {y+20}">'
            '<rect width="100%" height="100%" fill="white"/><g font-family="Arial, sans-serif" fill="#17202A">'
            + "\n".join(parts) + '</g></svg>')
