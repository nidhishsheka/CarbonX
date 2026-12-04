from app import create_app

# `python wsgi.py` = local dev (dev secret allowed). Under gunicorn, SECRET_KEY is required.
app = create_app({"ALLOW_DEV_KEY": True} if __name__ == "__main__" else None)

if __name__ == "__main__":
    app.run(debug=True)
