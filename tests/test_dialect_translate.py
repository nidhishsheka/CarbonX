"""The SQLite -> PostgreSQL translator. Pure text in, text out: no database needed, so this runs everywhere."""
import random
import re
import string

import pytest

from app.dialect import translate as T


def pg(sql):
    return T.translate(sql).sql.replace(T.PARAM, "?")


# ------------------------------------------------------------------------------------------------ tokenizer
def test_tokenizer_round_trips_any_text():
    sql = "SELECT 'it''s', \"Q\"\"x\", 1.5e3, a<=?, /* c */ b -- tail\nFROM t;"
    assert T.render(T.tokenize(sql)) == sql


@pytest.mark.parametrize("bad", ["SELECT 'open", 'SELECT "open'])
def test_unterminated_quote_is_refused(bad):
    with pytest.raises(T.TranslateError):
        T.tokenize(bad)


def test_split_statements_respects_strings_and_comments():
    parts = T.split_statements("INSERT INTO a VALUES('x;y'); -- ; not a split\n INSERT INTO b VALUES(1);;  ")
    assert len(parts) == 2 and "x;y" in parts[0] and parts[1].lstrip().startswith("-- ;")


def test_split_statements_drops_blank_pieces():
    assert T.split_statements(" ; ;; -- only a comment\n") == []


# -------------------------------------------------------------------------------------- literals are never touched
@pytest.mark.parametrize("literal", ["'MAX(a, b)'", "'LIKE'", "'CURRENT_TIMESTAMP'", "'INSERT OR IGNORE'", "'datetime(now)'", "'x GLOB y'", "'?'", "'REAL'", "'%s'"])
def test_string_literals_survive_untouched(literal):
    out = pg("SELECT " + literal + " AS v")
    assert literal in out


def test_comments_do_not_leak_rules():
    assert "GREATEST" not in pg("SELECT 1 -- MAX(a, b)\n")
    assert "ILIKE" not in pg("SELECT 1 /* a LIKE b */")


def test_a_trailing_line_comment_cannot_swallow_an_appended_returning():
    r = T.translate("INSERT INTO Establishment (est_name) VALUES (?) -- why not")
    assert r.insert_table == "Establishment" and r.sql.endswith("VALUES (?)".replace("?", T.PARAM))


# ------------------------------------------------------------------------------------------------ placeholders
def test_placeholders_become_markers_and_are_counted():
    r = T.translate("SELECT * FROM t WHERE a = ? AND b IN (?, ?) AND c = '?'")
    assert r.nparams == 3
    assert r.sql.count(T.PARAM) == 3 and "'?'" in r.sql


# ----------------------------------------------------------------------------------------------------- functions
def test_two_argument_max_min_become_greatest_least():
    assert pg("SELECT MAX(a, 0), MIN(a, b, c) FROM t") == "SELECT GREATEST(a, 0), LEAST(a, b, c) FROM t"


def test_one_argument_max_min_stay_aggregates():
    assert pg("SELECT MAX(a), MIN(b) FROM t") == "SELECT MAX(a), MIN(b) FROM t"


def test_nested_max_splits_at_the_right_commas():
    assert pg("SELECT MAX(COALESCE(a, 0), ROUND(b, 2)) FROM t") == "SELECT GREATEST(COALESCE(a, 0), ROUND(CAST(b AS NUMERIC), 2)) FROM t"


def test_round_with_digits_goes_through_numeric_but_round_alone_does_not():
    assert pg("SELECT ROUND(x, 2), ROUND(y)") == "SELECT ROUND(CAST(x AS NUMERIC), 2), ROUND(y)"


def test_round_argument_with_commas_inside_calls():
    assert pg("SELECT ROUND(COALESCE(SUM(a), 0), 2)") == "SELECT ROUND(CAST(COALESCE(SUM(a), 0) AS NUMERIC), 2)"


def test_ifnull_and_instr():
    assert pg("SELECT IFNULL(a, 1), INSTR(s, 'x')") == "SELECT COALESCE(a, 1), STRPOS(s, 'x')"


def test_like_becomes_ilike_including_not_like():
    assert pg("WHERE a LIKE ? AND b NOT LIKE 'x%'") == "WHERE a ILIKE ? AND b NOT ILIKE 'x%'"


def test_a_column_named_like_a_function_is_left_alone():
    assert pg("SELECT max, date FROM t") == "SELECT max, date FROM t"


# -------------------------------------------------------------------------------------------------- date and time
def test_current_timestamp_is_utc_text():
    out = pg("UPDATE t SET at = CURRENT_TIMESTAMP")
    assert "to_char" in out and "'UTC'" in out and "CURRENT_TIMESTAMP" not in out


def test_datetime_now_with_literal_and_parameter_modifiers():
    assert "INTERVAL '-2 days'" in pg("SELECT datetime('now', '-2 days')")
    assert "CAST(? AS interval)" in pg("SELECT datetime('now', ?)")


def test_datetime_unixepoch():
    out = pg("SELECT datetime(?, 'unixepoch')")
    assert "to_timestamp(?)" in out


def test_date_function():
    assert "'YYYY-MM-DD'" in pg("SELECT DATE(created_at), DATE('now')")


def test_strftime_formats():
    assert "'YYYY-MM-DD HH24:MI:SS'" in pg("SELECT strftime('%Y-%m-%d %H:%M:%S', 'now')")
    assert "EXTRACT(EPOCH" in pg("SELECT strftime('%s', t)")


@pytest.mark.parametrize("bad", ["SELECT datetime('now', 'start of month')", "SELECT strftime('%j', 'now')", "SELECT strftime(?, 'now')"])
def test_unsupported_date_features_are_refused_not_guessed(bad):
    with pytest.raises(T.TranslateError):
        T.translate(bad)


# ----------------------------------------------------------------------------------------------- insert variants
def test_insert_or_ignore_appends_on_conflict_do_nothing():
    assert pg("INSERT OR IGNORE INTO t (a) VALUES (?)") == "INSERT INTO t (a) VALUES (?) ON CONFLICT DO NOTHING"


def test_insert_or_ignore_goes_before_returning_and_after_a_select():
    assert pg("INSERT OR IGNORE INTO t (a) SELECT x FROM u") == "INSERT INTO t (a) SELECT x FROM u ON CONFLICT DO NOTHING"
    assert pg("INSERT OR IGNORE INTO t (a) VALUES (1) RETURNING a") == "INSERT INTO t (a) VALUES (1) ON CONFLICT DO NOTHING RETURNING a"


def test_insert_or_replace_is_refused_with_the_portable_alternative():
    with pytest.raises(T.TranslateError, match="ON CONFLICT"):
        T.translate("INSERT OR REPLACE INTO t VALUES (1)")


def test_create_trigger_is_refused():
    with pytest.raises(T.TranslateError, match="per dialect"):
        T.translate("CREATE TRIGGER x AFTER INSERT ON t BEGIN SELECT 1; END")


def test_insert_table_is_reported_for_lastrowid():
    assert T.translate("INSERT INTO Webhook_Sub (a) VALUES (?)").insert_table == "Webhook_Sub"
    assert T.translate('INSERT INTO "Emission_Factor" VALUES (1)').insert_table == "Emission_Factor"
    assert T.translate("INSERT INTO t (a) VALUES (1) RETURNING a").insert_table is None
    assert T.translate("SELECT 1").insert_table is None


# ------------------------------------------------------------------------------------------------------- identifiers
def test_harmless_quotes_are_dropped_and_reserved_words_keep_theirs():
    assert pg('INSERT INTO "Emission_Record" VALUES (1)') == "INSERT INTO Emission_Record VALUES (1)"
    assert pg('SELECT "order" FROM "user"') == 'SELECT "order" FROM "user"'
    assert pg('SELECT "has space" FROM t') == 'SELECT "has space" FROM t'


# --------------------------------------------------------------------------------------------------------------- DDL
def test_create_table_types_and_identity():
    out = pg("CREATE TABLE T (id INTEGER PRIMARY KEY AUTOINCREMENT, v REAL NOT NULL, n TEXT DEFAULT CURRENT_TIMESTAMP)")
    assert "id INTEGER GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY" in out
    assert "v DOUBLE PRECISION NOT NULL" in out and "to_char" in out


def test_collate_nocase_becomes_citext_only_on_that_column():
    out = pg("CREATE TABLE T (name TEXT NOT NULL UNIQUE COLLATE NOCASE, other TEXT)")
    assert "name CITEXT NOT NULL UNIQUE" in out and "other TEXT" in out and "COLLATE" not in out


def test_glob_check_constraint_becomes_an_anchored_regex():
    out = pg("CREATE TABLE T (p TEXT CHECK (p GLOB '[0-9][0-9][0-9][0-9]-[0-1][0-9]'))")
    assert "p ~ '^[0-9][0-9][0-9][0-9]-[0-1][0-9]$'" in out


@pytest.mark.parametrize("glob, regex", [("a*b", "^a.*b$"), ("a?b", "^a.b$"), ("[abc]x", "^[abc]x$"), ("[^a]x", "^[^a]x$"), ("a.b", "^a\\.b$"), ("[!a]", "^[!a]$"), ("x[", "$.")])
def test_glob_to_regex(glob, regex):
    assert T.glob_to_regex(glob) == regex


@pytest.mark.parametrize("glob", ["[0-9][0-9][0-9][0-9]-[0-1][0-9]", "a*c", "?x", "[^0-9]*"])
def test_glob_and_regex_agree_on_random_strings(glob):
    """SQLite's GLOB semantics, re-implemented independently with fnmatch-style translation, agree with the regex."""
    import fnmatch
    rx = re.compile(T.glob_to_regex(glob))
    rnd = random.Random(1)
    alphabet = "09ax-b"
    for _ in range(400):
        s = "".join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 8)))
        want = fnmatch.fnmatchcase(s, glob.replace("[^", "[!"))
        assert bool(rx.match(s)) == want, (glob, s)


# ---------------------------------------------------------------------------------------------------- properties
def test_translation_is_idempotent_on_postgres_native_text():
    """Text that is already PostgreSQL passes through unchanged (apart from placeholder markers)."""
    for sql in ["SELECT GREATEST(a, 0), ROUND(CAST(x AS NUMERIC), 2) FROM t WHERE s ILIKE 'a%'",
                "INSERT INTO t (a) VALUES (1) ON CONFLICT (a) DO UPDATE SET a = excluded.a"]:
        assert pg(sql) == sql


def test_random_noise_in_literals_never_changes_the_literal():
    rnd = random.Random(7)
    chars = string.ascii_letters + string.digits + " ,()%_-;?\"/*"
    for _ in range(300):
        body = "".join(rnd.choice(chars) for _ in range(rnd.randint(0, 20))).replace("'", "''")
        lit = "'" + body + "'"
        out = pg("SELECT " + lit.replace("?", "?") + ", MAX(a, b) FROM t")
        assert lit in out, lit
        assert out.endswith("GREATEST(a, b) FROM t")


def test_translate_is_cached_and_pure():
    a = T.translate("SELECT MAX(a, b) FROM t")
    assert T.translate("SELECT MAX(a, b) FROM t") is a


# ------------------------------------------------------------------------------------------------ added after mutation testing
import pytest as _pytest
from app.dialect import translate as _T


@_pytest.mark.parametrize("pattern,regex", [
    ("a[bc]d", "^a[bc]d$"), ("a[^bc]d", "^a[^bc]d$"), ("a[!x]", "^a[!x]$"), ("a[]x]", "^a[]x]$"),
    ("a[b", "$."), ("[]", "$."), ("*.py", r"^.*\.py$"), ("a?c", "^a.c$"), ("[a-c]*", "^[a-c].*$"),
])
def test_glob_translation_exact(pattern, regex):
    assert _T.glob_to_regex(pattern) == regex


def test_glob_regex_agrees_with_sqlite_on_a_battery():
    import re
    import sqlite3
    c = sqlite3.connect(":memory:")
    pats = ["a[bc]d", "a[^bc]d", "a[!bc]d", "a[]x]", "a[\\b]", "a[[]", "a[[:alpha:]]", "a[b", "*.py", "a?c", "[a-c]*", "x.y", "[^a-c]", "a*b*c"]
    texts = ["abd", "aed", "a]", "ax", "a[b", "m.py", "mpy", "abc", "xzy", "x.y", "d", "b", "aXbYc", "ac", "a\\", "a[", "a:", "a!", "a]d"]
    for p in pats:
        rx = re.compile(_T.glob_to_regex(p), re.S)
        for t in texts:
            assert bool(rx.match(t)) == bool(c.execute("SELECT ? GLOB ?", (t, p)).fetchone()[0]), (p, t)


def test_strftime_literal_letters_are_quoted_and_punctuation_is_not():
    sql = _T.translate("SELECT strftime('%Y week %m', created_at)").sql
    assert sql.endswith("""'YYYY "w""e""e""k" MM')""") or '"w"' in sql
    assert _T.translate("SELECT strftime('%Y/%m', x)").sql.endswith("'YYYY/MM')")
    with _pytest.raises(_T.TranslateError):
        _T.translate("SELECT strftime('%W', x)")
    with _pytest.raises(_T.TranslateError):
        _T.translate("SELECT strftime(fmt, x)")
    with _pytest.raises(_T.TranslateError):
        _T.translate("SELECT strftime('%Y')")


def test_strftime_now_is_utc_and_only_exactly_now():
    assert "AT TIME ZONE 'UTC'" in _T.translate("SELECT strftime('%Y', 'now')").sql
    assert "AT TIME ZONE" not in _T.translate("SELECT strftime('%Y', 'nowhere')").sql


def test_insert_table_detection():
    assert _T.translate("INSERT INTO Foo(a) VALUES (?)").insert_table == "Foo"
    assert _T.translate('insert  into "Foo" (a) VALUES (?)').insert_table == "Foo"
    assert _T.translate("INSERT OR IGNORE INTO Foo(a) VALUES (?)").insert_table == "Foo"
    assert _T.translate("SELECT 1 INTO x").insert_table is None
    assert _T.translate("INSERT INTO").insert_table is None
    assert _T.translate("SELECT 1").insert_table is None


def test_collate_nocase_only_turns_text_columns_into_citext():
    assert _T.translate("CREATE TABLE t(a TEXT COLLATE NOCASE, b TEXT)").sql == "CREATE TABLE t(a CITEXT, b TEXT)"
    assert _T.translate("CREATE TEMP TABLE t(a TEXT COLLATE NOCASE)").sql == "CREATE TEMP TABLE t(a CITEXT)"
    assert _T.translate("CREATE TABLE t(a INTEGER COLLATE NOCASE)").sql == "CREATE TABLE t(a INTEGER)"
    assert _T.translate("CREATE INDEX i ON t(a COLLATE NOCASE)").sql == "CREATE INDEX i ON t(a COLLATE NOCASE)"
    assert _T.translate("CREATE TABLE t(a TEXT COLLATE BINARY)").sql == "CREATE TABLE t(a TEXT COLLATE BINARY)"


def test_drop_trigger_forms():
    name, table = next(iter(_T.TRIGGER_TABLES.items()))
    assert _T.translate("DROP TRIGGER IF EXISTS %s" % name).sql == "DROP TRIGGER IF EXISTS %s ON %s" % (name, table)
    assert _T.translate("DROP TRIGGER %s;" % name).sql == "DROP TRIGGER %s ON %s" % (name, table)
    legacy = next(iter(_T.LEGACY_TRIGGERS))
    assert _T.translate("DROP TRIGGER IF EXISTS %s" % legacy).sql == "SELECT 1"
    with _pytest.raises(_T.TranslateError):
        _T.translate("DROP TRIGGER %s" % legacy)                # without IF EXISTS a legacy name is an error, not silently skipped
    with _pytest.raises(_T.TranslateError):
        _T.translate("DROP TRIGGER IF EXISTS nobody_knows_me")


def test_split_statements_ignores_semicolons_in_strings_and_comments():
    assert _T.split_statements("SELECT 'a;b'; SELECT 2; SELECT 3") == ["SELECT 'a;b'", "SELECT 2", "SELECT 3"]
    assert _T.split_statements("SELECT 1 -- x;y\n; SELECT 2")[1] == "SELECT 2"
    assert _T.split_statements("SELECT 1; /* x;y */ SELECT 2")[-1].endswith("SELECT 2")
    assert _T.split_statements("  ;; ") == []


def test_call_arguments_with_nested_parentheses_and_commas():
    s = _T.translate("SELECT MAX(a, COALESCE(b, 0), ROUND(c, 2)) FROM t").sql
    assert s.startswith("SELECT GREATEST(a, COALESCE(b, 0), ROUND(CAST(c AS NUMERIC), 2))")
    with _pytest.raises(_T.TranslateError):
        _T.translate("SELECT MAX(a, (b FROM t")
