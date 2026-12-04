"""Colour contrast of the stylesheet, checked by machine (WCAG 2.x) in both themes."""
import importlib.util
import os

import pytest

spec = importlib.util.spec_from_file_location("contrast_audit", os.path.join(os.path.dirname(__file__), "..", "scripts", "contrast_audit.py"))
CA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CA)


def test_the_ratio_formula_matches_the_wcag_reference_values():
    assert CA.ratio((0, 0, 0), (255, 255, 255)) == pytest.approx(21.0)
    assert CA.ratio((255, 255, 255), (255, 255, 255)) == pytest.approx(1.0)
    assert CA.ratio((119, 119, 119), (255, 255, 255)) == pytest.approx(4.48, abs=0.01)          # #777 on white: the classic just-below-AA grey


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_every_checkable_pair_in_the_stylesheet_meets_its_minimum(theme):
    res = CA.audit(theme)
    assert len(res) > 150                                                                         # the audit really looked at the stylesheet
    bad = [f"{r:.2f}:1 {where}" for ok, r, _, _, _, where in res if not ok]
    assert bad == []


def test_the_audit_catches_a_low_contrast_rule_and_resolves_variables():
    css = ":root { --ink: #1a2142; --surface: #ffffff; --ground: #edf0f5; --surface-2: #f5f7fb; --faint: #cccccc; }\n.bad { color: var(--faint); background: var(--surface); }\n.ok { color: var(--ink); background: var(--surface); }"
    res = CA.audit("light", css)
    failing = [w for ok, _, _, _, _, w in res if not ok and w.endswith(".bad")]
    assert failing and not [w for ok, _, _, _, _, w in res if not ok and w.endswith(".ok")]


def test_a_text_only_rule_is_held_to_every_background_it_could_sit_on():
    css = ":root { --ink: #1a2142; --surface: #ffffff; --ground: #edf0f5; --surface-2: #f5f7fb; --faint: #8a8a8a; }\n.note { color: var(--faint); }"
    assert [w for ok, _, _, _, _, w in CA.audit("light", css) if not ok and ".note" in w]


def test_the_dark_theme_values_are_the_ones_audited():
    css = ":root { --ink: #000000; --surface: #ffffff; --ground: #ffffff; --surface-2: #ffffff; }\n:root[data-theme=\"dark\"] { --ink: #111111; --surface: #000000; --ground: #000000; --surface-2: #000000; }\n.t { color: var(--ink); background: var(--surface); }"
    light = [r for ok, r, _, _, _, w in CA.audit("light", css) if w.endswith(".t")]
    dark = [r for ok, r, _, _, _, w in CA.audit("dark", css) if w.endswith(".t")]
    assert light == [pytest.approx(21.0)] and dark and dark[0] < 1.2
