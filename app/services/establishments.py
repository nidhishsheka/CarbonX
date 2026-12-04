"""Creating an establishment: the one place that knows which rows a new establishment needs."""


def create_establishment(conn, name, est_type, location, baseline_kg=9000, baseline_year=2024):
    """Inserts the establishment with its baseline, carbon-credit row and wallet. The caller commits."""
    est_id = conn.execute(
        "INSERT INTO Establishment (est_name, est_type, location) VALUES (?,?,?)", (name, est_type, location)).lastrowid
    conn.execute("INSERT INTO Baseline_Emission (est_id, baseline_emission_kg, baseline_year) VALUES (?,?,?)",
                 (est_id, baseline_kg, baseline_year))
    conn.execute("INSERT INTO Carbon_Credit (est_id, credit, status) VALUES (?, 0, 'Neutral')", (est_id,))
    conn.execute("INSERT INTO Credit_Wallet (est_id, available_credit, reserved_credit, generated_credit) VALUES (?, 0, 0, 0)",
                 (est_id,))
    return est_id
