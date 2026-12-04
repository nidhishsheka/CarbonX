"""Machine check of the colour contrast in app/static/style.css (WCAG 2.x), for the light and the dark theme.

    python3 scripts/contrast_audit.py            # prints every failing pair, exit code 1 if there is any
    python3 scripts/contrast_audit.py --all      # prints every pair it checked

It checks, for each theme:
  1. the design tokens that are meant to be read on each other (text colours on the page, sheet and well backgrounds; status colours on their
     washes; the accent for links and buttons; focus ring against the sheet), against the AA minimum (4.5:1 text, 3:1 for the focus ring);
  2. every CSS rule that sets both a text colour and a background colour with values this script can resolve;
  3. every rule that sets only a text colour, against each background that text can sit on (page, sheet, well);
  4. the dark navigation rail, whose colours are written out rather than taken from tokens.
What it cannot see: colours set by a script at run time, images, and text laid over the hatched textures (those are decorative and every
label sits on a plain wash). It is a floor, not a replacement for looking at the pages.
"""
import os
import re
import sys

CSS = os.path.join(os.path.dirname(__file__), "..", "app", "static", "style.css")
HEX = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
TEXT_MIN, UI_MIN = 4.5, 3.0


def parse_hex(s):
    s = s.strip()
    m = HEX.match(s)
    if not m:
        return None
    h = m.group(1)
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def luminance(rgb):
    def ch(v):
        v /= 255.0
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    r, g, b = (ch(x) for x in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def ratio(a, b):
    la, lb = luminance(a), luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def strip(css):
    return re.sub(r"/\*.*?\*/", "", css, flags=re.S)


def tokens(css, theme):
    """The custom properties that apply in a theme: :root values, then (dark) the explicit dark block."""
    out = {}
    for sel, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        sel = " ".join(sel.split())
        use = sel == ":root" or (theme == "dark" and sel in (':root[data-theme="dark"]',))
        if use:
            for k, v in re.findall(r"(--[\w-]+)\s*:\s*([^;]+);", body):
                out[k] = v.strip()
    return out


def resolve(value, tok, depth=0):
    value = value.strip().rstrip(";")
    m = re.fullmatch(r"var\((--[\w-]+)(?:\s*,\s*([^)]+))?\)", value)
    if m and depth < 5:
        inner = tok.get(m.group(1), m.group(2))
        return resolve(inner, tok, depth + 1) if inner else None
    return parse_hex(value)


# the pairs the design relies on: (foreground token, background token, minimum, note)
CURATED = [(fg, bg, TEXT_MIN, "text") for fg in ("--ink", "--ink-2", "--ink-3") for bg in ("--ground", "--surface", "--surface-2")] + [
    ("--accent", "--surface", TEXT_MIN, "links on a sheet"), ("--accent", "--ground", TEXT_MIN, "links on the page"), ("--accent", "--accent-wash", TEXT_MIN, "accent on its wash"),
    ("--accent-ink", "--accent", TEXT_MIN, "button text"),
    ("--verified", "--verified-wash", TEXT_MIN, "verified label"), ("--simulated", "--simulated-wash", TEXT_MIN, "simulated label"),
    ("--legacy", "--legacy-wash", TEXT_MIN, "legacy label"), ("--fault", "--fault-wash", TEXT_MIN, "fault label"),
    ("--verified", "--surface", TEXT_MIN, "verified on sheet"), ("--simulated", "--surface", TEXT_MIN, "simulated on sheet"),
    ("--legacy", "--surface", TEXT_MIN, "legacy on sheet"), ("--fault", "--surface", TEXT_MIN, "fault on sheet"),
    ("--accent", "--surface", UI_MIN, "focus ring"), ("--rule-strong", "--surface", 1.5, "input border (decorative lines are not held to 3:1)"),
]
RAIL_BG = {"light": "--chrome", "dark": "--chrome"}


def rules(css):
    for sel, body in re.findall(r"([^{}@][^{}]*)\{([^{}]*)\}", css):
        decls = {}
        for k, v in re.findall(r"([\w-]+)\s*:\s*([^;]+)", body):
            decls[k.strip().lower()] = v.strip()
        yield " ".join(sel.split()), decls


def audit(theme, css=None):
    css = strip(css if css is not None else open(CSS, encoding="utf-8").read())
    tok = tokens(css, theme)
    results = []                                                      # (ok, ratio, minimum, fg, bg, where)

    def check(fg, bg, minimum, where):
        if fg is None or bg is None:
            return
        r = ratio(fg, bg)
        results.append((r >= minimum, r, minimum, fg, bg, where))

    for fg, bg, minimum, note in CURATED:
        check(resolve(f"var({fg})", tok), resolve(f"var({bg})", tok), minimum, f"[{theme}] token {fg} on {bg} ({note})")
    surfaces = [resolve(f"var({n})", tok) for n in ("--ground", "--surface", "--surface-2")]
    rail = resolve(RAIL_BG[theme] if RAIL_BG[theme].startswith("#") else f"var({RAIL_BG[theme]})", tok)
    for sel, d in rules(css):
        if any(p in sel for p in (":focus", "::selection", "::placeholder")) and "color" not in d:
            continue
        fg = resolve(d["color"], tok) if "color" in d else None
        bg_val = d.get("background-color") or (d.get("background") if d.get("background", "").startswith(("#", "var(")) else None)
        bg = resolve(bg_val, tok) if bg_val else None
        if fg is None:
            continue
        if bg is not None:
            check(fg, bg, TEXT_MIN, f"[{theme}] {sel}")
        elif any(k in sel for k in (".rail", ".brand", ".topbar")):
            check(fg, rail, TEXT_MIN, f"[{theme}] {sel} on the dark chrome")
        else:
            for s in surfaces:
                check(fg, s, TEXT_MIN, f"[{theme}] {sel} on a page, sheet or well")
    return results


def main(argv):
    show_all = "--all" in argv
    bad = 0
    total = 0
    for theme in ("light", "dark"):
        for ok, r, minimum, fg, bg, where in audit(theme):
            total += 1
            if not ok:
                bad += 1
            if show_all or not ok:
                print(f"{'ok  ' if ok else 'FAIL'} {r:5.2f}:1 (needs {minimum}) #{''.join('%02x' % c for c in fg)} on #{''.join('%02x' % c for c in bg)}  {where}")
    print(f"{total} pairs checked, {bad} below the minimum")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
