"""Design system and the credit pages: they render, they enforce who may do what, and the shell stays accessible."""
import re

import pytest

import seed
from app import dialect
from app.db import connect
from app.services import credits as C
from app.services import emission_calc as EC
from app.services.establishments import create_establishment
from tests.conftest import login


@pytest.fixture
def db_path(tmp_path):
    path = str(tmp_path / "ui.db")
    seed.build(path, demo=False, admin_user="admin", admin_password="admin-pass-123")
    return path


@pytest.fixture
def world(app, db_path, make_user):
    conn = connect(db_path)
    est = create_establishment(conn, "Issuer Steel", "Steel", "Udupi", 5_000_000, 2022)
    other = create_establishment(conn, "Other Cement", "Cement", "Udupi", 5_000_000, 2022)
    conn.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 3, 1000, '2026')", (est,))
    EC.sync(conn, est)
    for (cid,) in conn.execute("SELECT calc_id FROM Emission_Calc WHERE est_id = ?", (est,)).fetchall():
        EC.attach_evidence(conn, cid, "invoice", "ab" * 32, "clerk")
        EC.review(conn, cid, "vera", "verified")
    conn.commit()
    conn.close()
    make_user("coissuer", est_id=est)
    make_user("coother", est_id=other)
    from app.auth import create_user
    c = dialect.connect(db_path)
    create_user(c, "admin2", "password123", role="admin")
    c.commit()
    c.close()
    return {"est": est, "other": other, "path": db_path}


def client(app, user, pw="password123"):
    c = app.test_client()
    login(c, user, pw)
    return c


def text(r):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", r.get_data(as_text=True)))


# ------------------------------------------------------------------------------------------------ shell and design system
def test_design_page_is_public_and_shows_every_provenance_texture(app):
    r = app.test_client().get("/design")
    html = r.get_data(as_text=True)
    assert r.status_code == 200
    for cls in ("prov-verified", "prov-simulated", "prov-legacy", "prov-retired", "ribbon"):
        assert cls in html


def test_shell_has_skip_link_landmarks_and_marks_the_current_page(app, world):
    c = client(app, "coissuer")
    html = c.get("/credits").get_data(as_text=True)
    assert 'class="skip-link" href="#main"' in html and 'id="main"' in html and '<html lang="en">' in html
    assert re.search(r'<a href="/credits" aria-current="page">My credits</a>', html)
    assert html.count('aria-current="page"') == 1
    assert 'href="/accounting">Emission records<' in html and "Accounting<" not in html and "/admin/users" not in html            # a company sees its own records page, not admin links
    admin_html = client(app, "admin", "admin-pass-123").get("/credits").get_data(as_text=True)
    assert 'href="/accounting">Accounting<' in admin_html and 'href="/admin/users"' in admin_html


def test_every_page_has_a_title_and_loads_the_stylesheet_and_fonts(app, world):
    c = client(app, "coissuer")
    for path in ("/", "/credits", "/integrity", "/design", "/trade", "/emissions"):
        html = c.get(path).get_data(as_text=True)
        assert re.search(r"<title>[^<]+</title>", html), path
        assert "/static/style.css" in html and "/static/shell.js" in html, path


def test_static_assets_and_font_licences_are_served(app):
    c = app.test_client()
    for path in ("/static/style.css", "/static/shell.js", "/static/fonts/literata.woff2", "/static/fonts/hanken-grotesk.woff2",
                 "/static/fonts/Literata-OFL.txt", "/static/fonts/HankenGrotesk-OFL.txt"):
        assert c.get(path).status_code == 200, path


def test_stylesheet_has_both_themes_reduced_motion_print_and_visible_focus():
    css = open("app/static/style.css").read()
    assert 'data-theme="dark"' in css and "prefers-color-scheme: dark" in css and "prefers-reduced-motion" in css and "@media print" in css
    assert ":focus-visible" in css


def test_every_class_the_templates_use_is_styled_or_deliberately_unstyled():
    """A renamed or deleted CSS class silently un-styles a page: list the classes templates use that the stylesheet never mentions."""
    import glob
    css = open("app/static/style.css").read()
    used = set()
    for f in glob.glob("app/templates/*.html"):
        for m in re.finditer(r'class="([^"{}]*)"', open(f).read()):
            used |= set(m.group(1).split())
    deliberately_unstyled = {"menu-header", "market-section", "section-header", "wallet-section", "wallet-table", "market-trend-card", "form-card", "trend-change",
                             "trend-direction", "trade-card", "market-header", "stack-bar", "auth-links", "who", "count", "primary-button", "mode-drivers", "xai-below",
                             "xai-above", "xai-normal", "ai-card", "causal-forest", "market-card", "mode-activity", "mult", "xai-option", "up", "down", "top", "tab", "tabs", "xai-table", "analytics-card", "xai-list", "stage", "shell", "topbar",
                             "rail", "brand", "rail-foot", "container", "market-container", "menu-container", "forecast-message"}
    missing = sorted(c for c in used if not re.search(r"\.%s\b" % re.escape(c), css) and c not in deliberately_unstyled)
    assert missing == [], missing


# ------------------------------------------------------------------------------------------------ credits page
def test_credits_page_needs_login_and_shows_only_own_holdings(app, world):
    assert app.test_client().get("/credits").status_code == 302
    conn = connect(world["path"])
    C.issue_unverified(conn, world["est"], 12, 2026, "simulated", "t")
    C.issue_unverified(conn, world["other"], 7, 2026, "legacy_opening", "t")
    conn.close()
    t = text(client(app, "coissuer").get("/credits"))
    assert "12 credits held" in t and "Simulated" in t and "Issuer Steel" in t and "Other Cement" not in t and "Legacy opening" in t   # legend is always shown
    assert "7 credits held" not in t
    forged = client(app, "coissuer").get("/credits?est_id=%d" % world["other"])
    assert "12 credits held" in text(forged)                                      # a company cannot look at someone else's by passing est_id
    assert "7 credits held" in text(client(app, "admin", "admin-pass-123").get("/credits?est_id=%d" % world["other"]))


def test_a_company_without_an_establishment_gets_guidance_not_an_error(app, make_user):
    make_user("loner")
    r = client(app, "loner").get("/credits")
    assert r.status_code == 200 and "No establishment yet" in text(r)


def test_request_approve_and_retire_through_the_pages(app, world):
    co, a1, a2 = client(app, "coissuer"), client(app, "admin", "admin-pass-123"), client(app, "admin2")
    r = co.post("/credits/request", data={"vintage": 2026, "quantity": 5}, follow_redirects=True)
    assert "Request sent" in text(r) and "Pending" in text(r)
    conn = connect(world["path"])
    rid = conn.execute("SELECT request_id FROM Credit_Request").fetchone()[0]
    conn.close()
    assert co.post("/credits/decide", data={"request_id": rid, "decision": "approve"}).status_code == 403          # companies cannot approve
    own = a1.post("/credits/request", data={"vintage": 2026, "quantity": 1, "est_id": world["est"]}, follow_redirects=True)
    assert "Request sent" in text(own)
    conn = connect(world["path"])
    mine = conn.execute("SELECT request_id FROM Credit_Request WHERE requested_by = 'admin'").fetchone()[0]
    conn.close()
    four_eyes = a1.post("/credits/decide", data={"request_id": mine, "decision": "approve", "est_id": world["est"]}, follow_redirects=True)
    assert "Issued" not in text(four_eyes) and "different" in text(four_eyes).lower() or "approve" in text(four_eyes).lower()
    done = a2.post("/credits/decide", data={"request_id": rid, "decision": "approve", "est_id": world["est"]}, follow_redirects=True)
    assert "Issued: the credits now have serial numbers" in text(done)
    assert "5 credits held" in text(co.get("/credits")) and "CX-2026-" in co.get("/credits").get_data(as_text=True)
    bad = co.post("/credits/retire", data={"quantity": 99, "beneficiary": "Acme", "reason": "x"}, follow_redirects=True)
    assert "insufficient" in text(bad)
    good = co.post("/credits/retire", data={"quantity": 2, "beneficiary": "Acme Ltd", "reason": "FY26"}, follow_redirects=True)
    assert "Retired. Those serial numbers can never be traded again." in text(good) and "3 credits held, 2 retired" in text(good)
    conn = connect(world["path"])
    assert C.verify(conn)["ok"]
    conn.close()


def test_credit_page_posts_need_the_csrf_token_when_enabled(db_path, world):
    from app import create_app
    app = create_app({"DATABASE": db_path, "TESTING": True, "CSRF_ENABLED": True})
    c = app.test_client()
    page = c.get("/login").get_data(as_text=True)
    token = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)
    c.post("/login", data={"username": "coissuer", "password": "password123", "csrf_token": token})
    assert c.post("/credits/request", data={"vintage": 2026, "quantity": 1}).status_code == 400


def test_ineligible_establishment_sees_why_and_cannot_submit(app, world):
    t = text(client(app, "coother").get("/credits"))
    assert "Not eligible yet" in t and "no emission records for that vintage" in t
    html = client(app, "coother").get("/credits").get_data(as_text=True)
    assert re.search(r'<button type="submit"\s+disabled>Request credits', html)


# ------------------------------------------------------------------------------------------------ integrity page
def test_integrity_page_reports_health_and_only_admins_can_checkpoint(app, world):
    co, adm = client(app, "coissuer"), client(app, "admin", "admin-pass-123")
    t = text(co.get("/integrity"))
    assert "All checks pass" in t and "Save checkpoint" not in t and "No checkpoints yet" in t
    assert co.post("/integrity/checkpoint").status_code == 403
    r = adm.post("/integrity/checkpoint", follow_redirects=True)
    assert "Checkpoint saved" in text(r) and "Save checkpoint" in text(r)
    again = adm.post("/integrity/checkpoint", follow_redirects=True)
    assert "Nothing has changed" in text(again)
    conn = connect(world["path"])
    assert conn.execute("SELECT COUNT(*) FROM Integrity_Checkpoint").fetchone()[0] == 1
    conn.close()


def test_integrity_page_shows_a_broken_chain_in_plain_words(app, world):
    conn = connect(world["path"])
    C.issue_unverified(conn, world["est"], 3, 2026, "simulated", "t")
    conn.execute("UPDATE Credit_Wallet SET available_credit = available_credit + 9 WHERE est_id = ?", (world["est"],))
    conn.commit()
    conn.close()
    t = text(client(app, "coissuer").get("/integrity"))
    assert "Something does not add up" in t and "wallet shows" in t


# ------------------------------------------------------------------------------------------------ home
def test_home_says_where_credits_come_from_and_what_needs_attention(app, world):
    conn = connect(world["path"])
    C.issue_unverified(conn, world["est"], 8, 2026, "simulated", "t")
    C.issue_unverified(conn, world["other"], 4, 2026, "legacy_opening", "t")
    C.request_issuance(conn, world["est"], 2026, 1, "coissuer")
    conn.close()
    co = text(client(app, "coissuer").get("/"))
    assert "8 credits held by you" in co and "Simulated" in co and "1 issuance request awaiting approval" in co
    assert "4 credits" not in co                                                    # not the other company's
    adm = text(client(app, "admin", "admin-pass-123").get("/"))
    assert "12 credits on the platform" in adm and "1 issuance request waiting for a decision" in adm
    assert "emission figure" not in adm or "not verified yet" in adm


def test_trade_page_shows_whole_tonnes(app, world):
    conn = connect(world["path"])
    C.issue_unverified(conn, world["est"], 8, 2026, "simulated", "t")
    conn.close()
    assert "8.00" not in text(client(app, "coissuer").get("/trade")).split("Credit Wallet")[-1][:400]


# ------------------------------------------------------------------------------------------------ accessibility smoke test
from html.parser import HTMLParser

PAGES = ["/", "/emissions", "/add_activity", "/add_establishment", "/calculator", "/operations", "/insight", "/twin", "/causal", "/neural", "/trade", "/market",
         "/market-intel", "/agent", "/notifications", "/audit", "/keys", "/outlook", "/ledger", "/anchors", "/accounting", "/account", "/risk", "/transactions", "/admin/users",
         "/credits", "/integrity", "/design", "/report"]


class _Scan(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fields, self.labels, self.in_label, self.imgs, self.heads, self.empty_buttons, self._btn = [], set(), 0, [], [], 0, None
        self.ids = []

    def handle_starttag(self, tag, a):
        a = dict(a)
        if a.get("id"):
            self.ids.append(a["id"])
        if tag == "label":
            self.in_label += 1
            if a.get("for"):
                self.labels.add(a["for"])
        if tag in ("input", "select", "textarea") and a.get("type") not in ("hidden", "submit", "button", "checkbox", "radio"):
            self.fields.append((a.get("id"), a.get("name"), bool(a.get("aria-label") or a.get("aria-labelledby") or a.get("title")), self.in_label > 0))
        if tag == "img" and "alt" not in a:
            self.imgs.append(a.get("src"))
        if re.fullmatch(r"h[1-6]", tag):
            self.heads.append(int(tag[1]))
        if tag == "button":
            self._btn = [a.get("aria-label"), ""]

    def handle_endtag(self, tag):
        if tag == "label":
            self.in_label -= 1
        if tag == "button" and self._btn is not None:
            self.empty_buttons += 0 if (self._btn[0] or self._btn[1].strip()) else 1
            self._btn = None

    def handle_data(self, d):
        if self._btn is not None:
            self._btn[1] += d


def test_every_page_has_labelled_fields_one_h1_ordered_headings_and_named_buttons(tmp_path):
    path = str(tmp_path / "a11y.db")
    seed.build(path, demo=True, admin_user="admin", admin_password="admin-pass-123")
    from app import create_app
    app = create_app({"DATABASE": path, "TESTING": True, "CSRF_ENABLED": False})
    c = client(app, "admin", "admin-pass-123")
    problems = []
    for p in PAGES:
        r = c.get(p)
        if r.status_code != 200:
            problems.append(f"{p}: status {r.status_code}")
            continue
        s = _Scan()
        s.feed(r.get_data(as_text=True))
        for fid, name, aria, wrapped in s.fields:
            if not (aria or wrapped or (fid and fid in s.labels)):
                problems.append(f"{p}: field {name!r} has no label")
        if s.heads.count(1) != 1:
            problems.append(f"{p}: {s.heads.count(1)} h1 elements")
        if any(b > a + 1 for a, b in zip(s.heads, s.heads[1:])):
            problems.append(f"{p}: heading levels skip")
        dup = sorted({i for i in s.ids if s.ids.count(i) > 1})
        if dup:
            problems.append(f"{p}: duplicate ids {dup[:4]}")
        if s.imgs or s.empty_buttons:
            problems.append(f"{p}: image without alt or button without a name")
    assert problems == []


# ------------------------------------------------------------------------------------------------ accounting review UI
def _csrf(client, path):
    import re
    m = re.search(r'name="csrf_token" value="([^"]+)"', client.get(path).get_data(as_text=True))
    return m.group(1) if m else ""


def test_accounting_review_flow_in_the_browser(app, make_user, login_as, db_path):
    c = connect(db_path)
    mine = create_establishment(c, "Flow Steel", "Steel", "Udupi", 5_000_000, 2022)
    theirs = create_establishment(c, "Flow Cement", "Cement", "Udupi", 5_000_000, 2022)
    for e in (mine, theirs):
        c.execute("INSERT INTO Activity_Data (est_id, source_id, quantity, period) VALUES (?, 3, 1000, '2026')", (e,))
        EC.sync(c, e)
    c.commit()
    ests = [mine, theirs]
    cid = c.execute("SELECT calc_id FROM Emission_Calc WHERE est_id = ? ORDER BY calc_id LIMIT 1", (mine,)).fetchone()[0]
    other = c.execute("SELECT calc_id FROM Emission_Calc WHERE est_id = ? LIMIT 1", (theirs,)).fetchone()[0]
    c.close()
    make_user("acme", role="company", est_id=ests[0])
    co = login_as("acme")
    page = co.get("/accounting")
    assert page.status_code == 200 and "Review queue" in page.get_data(as_text=True)
    assert "Legacy and digital-twin totals" not in page.get_data(as_text=True)                  # admin sections stay hidden
    assert co.get("/accounting/%d" % cid).status_code == 200
    assert co.get("/accounting/%d" % other).status_code == 404                                  # another company's record
    assert co.get("/accounting?est_id=%d" % ests[1]).status_code in (200, 403)
    assert co.get("/accounting?state=bogus").status_code == 200
    tok = _csrf(co, "/accounting/%d" % cid)
    assert co.post("/accounting/%d/review" % cid, data={"decision": "verified", "csrf_token": tok}).status_code == 403          # only admins review
    r = co.post("/accounting/%d/evidence" % cid, data={"description": "invoice", "sha256": "ab" * 32, "csrf_token": tok})
    assert r.status_code == 302
    assert co.post("/accounting/%d/evidence" % other, data={"description": "x", "sha256": "ab" * 32, "csrf_token": tok}).status_code in (403, 404)
    ad = login_as("admin", "admin-pass-123")
    page = ad.get("/accounting/%d" % cid).get_data(as_text=True)
    assert "Check a document you were sent" in page and ("ab" * 32) in page                      # the fingerprints reach the browser check
    tok = _csrf(ad, "/accounting/%d" % cid)
    ad.post("/accounting/%d/review" % cid, data={"decision": "verified", "note": "ok", "csrf_token": tok})
    c = connect(db_path)
    assert c.execute("SELECT verification_status FROM Emission_Calc WHERE calc_id = ?", (cid,)).fetchone()[0] == "verified"
    c.close()
    assert "Legacy and digital-twin totals" in ad.get("/accounting").get_data(as_text=True)


# ------------------------------------------------------------------------------------------------ account home page
def test_account_page_names_the_company_and_its_numbers(app, world):
    co = client(app, "coissuer")
    r = co.get("/account")
    t = text(r)
    assert r.status_code == 200 and "coissuer" in t and "Issuer Steel" in t and "Company account" in t
    assert "Steel" in t and "Udupi" in t and "Credits held" in t and "verified" in t
    assert "built-in method" not in t and "Active API keys 0" in t                       # a dict key named like a method must not leak into the page
    assert "Other Cement" not in t                                                        # never another company's name
    assert 'href="/account"' in r.get_data(as_text=True)                                   # reachable from the rail


def test_account_page_for_admin_and_for_a_company_without_an_establishment(app, world, make_user):
    ad = client(app, "admin", "admin-pass-123")
    t = text(ad.get("/account"))
    assert "Administrator" in t and "isn't tied to one company" in t
    make_user("loner", est_id=None)
    t = text(client(app, "loner").get("/account"))
    assert "No company linked yet" in t
    assert app.test_client().get("/account").status_code == 302                             # sign-in required


def test_change_password_checks_everything_and_really_changes_it(app, world):
    co = client(app, "coissuer")
    tok = _csrf(co, "/account")

    def go(cur, new, again):
        co.post("/account/password", data={"current": cur, "new": new, "confirm": again, "csrf_token": tok})
        return text(co.get("/account"))
    assert "current password is not right" in go("wrong-pass", "newpassword1", "newpassword1")
    assert "at least 8" in go("password123", "short", "short")
    assert "match" in go("password123", "newpassword1", "different1")
    assert "used here before" in go("password123", "password123", "password123")
    assert "Password changed" in go("password123", "newpassword1", "newpassword1")
    fresh = app.test_client()
    login(fresh, "coissuer", "newpassword1")
    assert fresh.get("/account").status_code == 200
    old = app.test_client()
    login(old, "coissuer", "password123")
    assert old.get("/account").status_code == 302                                           # the old password no longer works


# ------------------------------------------------------------------------------------------------ guidance, help, document check
def test_every_template_the_code_names_exists():
    import pathlib, re
    root = pathlib.Path(__file__).resolve().parent.parent / "app"
    named = set()
    for f in root.rglob("*.py"):
        named |= set(re.findall(r'render_template\(\s*"([^"]+)"', f.read_text()))
    for t in root.joinpath("templates").glob("*.html"):
        named |= set(re.findall(r'\{%\s*(?:extends|include)\s+"([^"]+)"', t.read_text()))
    missing = sorted(n for n in named if not (root / "templates" / n).exists())
    assert not missing, missing


def test_help_script_is_served_and_pages_carry_the_guidance(app, world):
    co = client(app, "coissuer")
    assert co.get("/static/help.js").status_code == 200
    assert "help.js" in co.get("/account").get_data(as_text=True)
    t = text(co.get("/add_activity"))
    assert "When to use this page" in t and "Operations" in t
    t = text(co.get("/operations"))
    assert "When to use this page" in t and "Record activity" in t
    t = text(co.get("/credits"))
    assert "How to read a serial number" in t and "never reused" in t and "not an official registry" in t
    assert "Whole tonnes only" in text(co.get("/trade"))
    assert "What the agent can and cannot do" in text(co.get("/agent"))
    ad = client(app, "admin", "admin-pass-123")
    for path, phrase in (("/integrity", "What these checks mean"), ("/causal", "What this page is for"), ("/neural", "What this page is for"),
                         ("/anchors", "What an anchor is"), ("/market-intel", "simulate_all.py")):
        assert phrase in text(ad.get(path)), path
    assert "simulate_market" not in text(ad.get("/market-intel"))


def test_account_page_shows_the_carbon_position(app, world):
    t = text(client(app, "coissuer").get("/account"))
    assert "Carbon neutrality, " in t
