## Assumptions
- You want a Python script for **secure user authentication** (not system authentication or OAuth2 provider implementation).
- Assumed scenario: a web API (Flask) with password‑based login, password hashing (bcrypt), JWT‑based session tokens, and basic security measures (input validation, environment variable usage, rate limiting).
- This is for **educational / lab / internal use** – production deployment would require additional hardening (e.g., HTTPS, CSP, CSRF protection, secret rotation, database security).
- The script is meant to be run on your own machine for learning or local testing.

## Commands / Code

```python
# secure_auth.py
# A minimal but secure authentication module using Flask, bcrypt, PyJWT, and Flask-Limiter.
# Dependencies: pip install flask flask-bcrypt pyjwt flask-limiter python-dotenv

import os
import re
from datetime import datetime, timedelta, timezone

import jwt
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from flask_bcrypt import Bcrypt
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

# Load environment variables from .env file (never commit this file)
load_dotenv()

app = Flask(__name__)

# Security configuration from environment variables
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'change-this-in-production')
app.config['JWT_SECRET'] = os.getenv('JWT_SECRET', app.config['SECRET_KEY'])
app.config['JWT_EXPIRY_HOURS'] = int(os.getenv('JWT_EXPIRY_HOURS', '24'))
app.config['BCRYPT_ROUNDS'] = int(os.getenv('BCRYPT_ROUNDS', '12'))

# Initialize extensions
bcrypt = Bcrypt(app)
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=["200 per day", "50 per hour"],
    storage_uri="memory://",   # Use Redis in production
)

# In-memory user store (replace with a real database in production)
users_db = {}

# Password policy: at least 8 chars, one uppercase, one lowercase, one digit, one special
PASSWORD_REGEX = re.compile(r'^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[!@#$%^&*()_+\-=\[\]{};:\'",.<>?/\\|`~])[A-Za-z\d!@#$%^&*()_+\-=\[\]{};:\'",.<>?/\\|`~]{8,}$')


def validate_password(password: str) -> bool:
    """Check password strength against policy."""
    return bool(PASSWORD_REGEX.match(password))


def create_jwt(user_id: str) -> str:
    """Create a signed JWT token with user ID and expiration."""
    payload = {
        'sub': user_id,
        'iat': datetime.now(timezone.utc),
        'exp': datetime.now(timezone.utc) + timedelta(hours=app.config['JWT_EXPIRY_HOURS']),
    }
    token = jwt.encode(payload, app.config['JWT_SECRET'], algorithm='HS256')
    return token


def verify_jwt(token: str) -> dict:
    """Verify and decode a JWT token. Returns payload or raises exception."""
    try:
        payload = jwt.decode(token, app.config['JWT_SECRET'], algorithms=['HS256'])
        return payload
    except jwt.ExpiredSignatureError:
        raise PermissionError("Token expired")
    except jwt.InvalidTokenError:
        raise PermissionError("Invalid token")


@app.route('/register', methods=['POST'])
@limiter.limit("10 per minute")
def register():
    """Register a new user with a secure password."""
    data = request.get_json()
    if not data or not data.get('username') or not data.get('password'):
        return jsonify({'error': 'Username and password required'}), 400

    username = data['username'].strip()
    password = data['password']

    if username in users_db:
        return jsonify({'error': 'Username already exists'}), 409

    if not validate_password(password):
        return jsonify({
            'error': 'Password must be at least 8 characters, include uppercase, lowercase, digit, and special character'
        }), 422

    # Hash the password with bcrypt (includes salt)
    hashed = bcrypt.generate_password_hash(password, rounds=app.config['BCRYPT_ROUNDS']).decode('utf-8')
    users_db[username] = hashed

    token = create_jwt(username)
    return jsonify({'message': 'User created', 'token': token}), 201


@app.route('/login', methods=['POST'])
@limiter.limit("10 per minute")
def login():
    """Authenticate user and return JWT token."""
    data = request.get_json()
    if not data or not data.get('username') or not data.get('password'):
        return jsonify({'error': 'Username and password required'}), 400

    username = data['username'].strip()
    password = data['password']

    stored_hash = users_db.get(username)
    if not stored_hash or not bcrypt.check_password_hash(stored_hash, password):
        # Generic error to avoid user enumeration
        return jsonify({'error': 'Invalid username or password'}), 401

    token = create_jwt(username)
    return jsonify({'message': 'Login successful', 'token': token}), 200


@app.route('/protected', methods=['GET'])
def protected():
    """Example protected route – requires valid JWT in Authorization header."""
    auth_header = request.headers.get('Authorization', '')
    if not auth_header.startswith('Bearer '):
        return jsonify({'error': 'Missing or malformed token'}), 401

    token = auth_header.split(' ')[1]
    try:
        payload = verify_jwt(token)
    except PermissionError as e:
        return jsonify({'error': str(e)}), 401

    return jsonify({'message': f'Hello {payload["sub"]}, you are authenticated.'}), 200


if __name__ == '__main__':
    # For development only – use a WSGI server like gunicorn in production
    app.run(host='127.0.0.1', port=5000, debug=False)
```

## What each command does
1. **`from flask import ...`** – Imports Flask web framework and request/response handling.
2. **`from flask_bcrypt import Bcrypt`** – Imports bcrypt for strong password hashing (salted, slow hash).
3. **`from flask_limiter import Limiter`** – Imports rate limiter to prevent brute‑force attacks.
4. **`from dotenv import load_dotenv`** – Loads secrets from a `.env` file (not committed to git).
5. **`jwt.encode(...)`** – Creates a signed JWT containing user ID and expiration.
6. **`jwt.decode(...)`** – Verifies token signature and expiration; raises exceptions on invalid/expired tokens.
7. **`bcrypt.generate_password_hash(password, rounds=...)`** – Hashes password with bcrypt (salted, configurable cost).
8. **`bcrypt.check_password_hash(...)`** – Compares plaintext password against stored hash.
9. **`@limiter.limit(...)`** – Decorates routes with per‑client rate limits (e.g., 10 requests per minute for login/register).
10. **`validate_password(password)`** – Uses regex to enforce minimum password complexity.
11. **`register()`** – Accepts username + password, validates strength, hashes password, stores user, returns JWT.
12. **`login()`** – Accepts credentials, verifies hash, returns JWT on success.
13. **`protected()`** – Demonstrates JWT verification; extracts Bearer token from `Authorization` header.

## Next safe steps
1. **Create a `.env` file** with strong random secrets:
   ```
   SECRET_KEY=your-strong-random-secret-here
   JWT_SECRET=another-strong-random-secret
   ```
2. **Install dependencies**: `pip install flask flask-bcrypt pyjwt flask-limiter python-dotenv`
3. **Run the script**: `python secure_auth.py`
4. **Test endpoints** using `curl`, Postman, or a frontend client:
   - `POST /register` with `{"username":"test","password":"P@ssw0rd!"}`
   - `POST /login` with same credentials
   - `GET /protected` with `Authorization: Bearer <token>`
5. **Replace the in‑memory `users_db` with a secure database** (e.g., SQLite with hashed passwords, or a proper RDBMS).
6. **Add HTTPS** in production – never expose plaintext authentication endpoints.
7. **Use a production‑grade rate limiter backend** (Redis) and configure proper CORS if needed.
8. **Never commit the `.env` file** or any secrets to version control.