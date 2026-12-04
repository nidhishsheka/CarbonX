"""Database-backed throttling for login and signup.

Stored in the database (not in memory) so the limits hold across gunicorn workers and restarts.
Keys, so that one attacker can't lock a victim out and a distributed attack still hits a ceiling:
  login failures   per (username, ip)  - default 5 / 15 min
                   per ip              - default 20 / 15 min
                   per username        - default 50 / 15 min  (many IPs against one account)
  signups          per ip              - default 10 / hour
The lock is checked BEFORE the password is verified, so a locked account can't be used to test guesses.
Unknown usernames are counted exactly like real ones, so the response never reveals which exist.
Behind a proxy, enable CARBONX_BEHIND_PROXY so request.remote_addr is the real client address.
"""
DEFAULTS = {
    "LOGIN_WINDOW_MINUTES": 15, "LOGIN_MAX_PER_USER_IP": 5, "LOGIN_MAX_PER_IP": 20, "LOGIN_MAX_PER_USER": 50,
    "SIGNUP_WINDOW_MINUTES": 60, "SIGNUP_MAX_PER_IP": 10,
}


def _cfg(config, key):
    return config.get(key, DEFAULTS[key])


def count(conn, kind, minutes, ip=None, username=None):
    sql, args = "SELECT COUNT(*) FROM Login_Attempt WHERE kind = ? AND attempted_at >= datetime('now', ?)", [kind, f"-{int(minutes)} minutes"]
    if ip is not None:
        sql, args = sql + " AND ip = ?", args + [ip]
    if username is not None:
        sql, args = sql + " AND username = ?", args + [username]
    return conn.execute(sql, args).fetchone()[0]


def record(conn, kind, ip, username=""):
    conn.execute("DELETE FROM Login_Attempt WHERE attempted_at < datetime('now', '-2 days')")   # keep the table small
    conn.execute("INSERT INTO Login_Attempt (kind, username, ip) VALUES (?, ?, ?)", (kind, username.lower(), ip))
    conn.commit()


def login_locked(conn, config, username, ip):
    w, u = _cfg(config, "LOGIN_WINDOW_MINUTES"), username.lower()
    return (count(conn, "login_fail", w, ip=ip, username=u) >= _cfg(config, "LOGIN_MAX_PER_USER_IP")
            or count(conn, "login_fail", w, ip=ip) >= _cfg(config, "LOGIN_MAX_PER_IP")
            or count(conn, "login_fail", w, username=u) >= _cfg(config, "LOGIN_MAX_PER_USER"))


def signup_locked(conn, config, ip):
    return count(conn, "signup", _cfg(config, "SIGNUP_WINDOW_MINUTES"), ip=ip) >= _cfg(config, "SIGNUP_MAX_PER_IP")


def clear_failures(conn, username, ip):
    conn.execute("DELETE FROM Login_Attempt WHERE kind = 'login_fail' AND username = ? AND ip = ?", (username.lower(), ip))
    conn.commit()
