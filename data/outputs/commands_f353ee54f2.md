## Assumptions
- The user wants a **practical, secure authentication flow** in Python for a web application (e.g., FastAPI or Flask) with local or API-based authentication.
- The system uses **password hashing**, **session/JWT management**, **rate limiting**, and **input validation**.
- This code is for **educational/authorized defensive development** — not for bypassing any system.
- The user will replace placeholder secrets with their own environment variables.

---

## Code

```python
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

import bcrypt
import jwt
from fastapi import FastAPI, HTTPException, Depends, Request, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, EmailStr, validator

# ============================================
# Configuration (use environment variables)
# ============================================
SECRET_KEY = os.environ.get("AUTH_SECRET_KEY")          # Must be set in production
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(
    os.environ.get("ACCESS_TOKEN_EXPIRE_MINUTES", 30)
)
RATE_LIMIT_WINDOW_SECONDS = 60
RATE_LIMIT_MAX_ATTEMPTS = 5

# ============================================
# In-memory storage (for demo only)
# Use a real database in production
# ============================================
users_db = {}          # username -> hashed password & profile
rate_limiter = {}      # IP -> list of timestamps

# ============================================
# Pydantic Models (with validation)
# ============================================
class UserRegister(BaseModel):
    username: str
    password: str
    email: EmailStr

    @validator("username")
    def username_alphanumeric(cls, v):
        if not re.match(r"^[a-zA-Z0-9_]{3,30}$", v):
            raise ValueError("Username must be 3-30 alphanumeric characters or underscores")
        return v

    @validator("password")
    def password_strength(cls, v):
        if len(v) < 12:
            raise ValueError("Password must be at least 12 characters")
        if not re.search(r"[A-Z]", v):
            raise ValueError("Password must contain an uppercase letter")
        if not re.search(r"[a-z]", v):
            raise ValueError("Password must contain a lowercase letter")
        if not re.search(r"[0-9]", v):
            raise ValueError("Password must contain a digit")
        if not re.search(r"[!@#$%^&*(),.?\":{}|<>]", v):
            raise ValueError("Password must contain a special character")
        return v

class UserLogin(BaseModel):
    username: str
    password: str

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"

class UserProfile(BaseModel):
    username: str
    email: str
    created_at: datetime

# ============================================
# Rate Limiting Middleware
# ============================================
def rate_limit(request: Request):
    client_ip = request.client.host
    now = datetime.now(timezone.utc)

    # Clean old entries
    if client_ip in rate_limiter:
        rate_limiter[client_ip] = [
            t for t in rate_limiter[client_ip]
            if (now - t).total_seconds() < RATE_LIMIT_WINDOW_SECONDS
        ]
    else:
        rate_limiter[client_ip] = []

    if len(rate_limiter[client_ip]) >= RATE_LIMIT_MAX_ATTEMPTS:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Try again later.",
        )

    rate_limiter[client_ip].append(now)

# ============================================
# Password Hashing (bcrypt)
# ============================================
def hash_password(password: str) -> str:
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")

def verify_password(password: str, hashed: str) -> bool:
    return bcrypt.checkpw(password.encode("utf-8"), hashed.encode("utf-8"))

# ============================================
# JWT Token Creation & Validation
# ============================================
def create_access_token(username: str) -> str:
    expire = datetime.now(timezone.utc) + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    payload = {
        "sub": username,
        "iat": datetime.now(timezone.utc),
        "exp": expire,
        "jti": secrets.token_urlsafe(16),   # unique token ID
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

def decode_access_token(token: str) -> dict:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token expired",
        )
    except jwt.InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token",
        )

# ============================================
# API Endpoints (FastAPI)
# ============================================
app = FastAPI(title="Secure Auth Demo")

@app.post("/register", status_code=status.HTTP_201_CREATED)
def register(user: UserRegister, _=Depends(rate_limit)):
    if user.username in users_db:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Username already exists",
        )
    hashed = hash_password(user.password)
    users_db[user.username] = {
        "password": hashed,
        "email": user.email,
        "created_at": datetime.now(timezone.utc),
    }
    return {"message": "User registered successfully"}

@app.post("/login", response_model=TokenResponse)
def login(user: UserLogin, _=Depends(rate_limit)):
    stored = users_db.get(user.username)
    if not stored or not verify_password(user.password, stored["password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password",
        )
    token = create_access_token(user.username)
    return TokenResponse(access_token=token)

@app.get("/profile", response_model=UserProfile)
def profile(credentials: HTTPAuthorizationCredentials = Depends(HTTPBearer())):
    payload = decode_access_token(credentials.credentials)
    username = payload["sub"]
    stored = users_db.get(username)
    if not stored:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found",
        )
    return UserProfile(
        username=username,
        email=stored["email"],
        created_at=stored["created_at"],
    )

@app.get("/")
def root():
    return {"message": "Secure Auth API is running"}
```

---

## What each part does

| Section | Purpose |
|---------|---------|
| **Environment variables** | Keeps secrets out of code – must be set before running |
| **Pydantic validation** | Ensures username, email, and password meet security rules |
| **bcrypt hashing** | One-way hashing with salt – protects stored passwords |
| **Rate limiting** | Prevents brute‑force attacks per IP |
| **JWT with expiry & jti** | Short‑lived token with unique ID – reduces token theft risk |
| **HTTPBearer** | Forces token in `Authorization` header |
| **HTTPException** | Returns proper HTTP codes (401, 429, 409) instead of generic errors |

---

## Next safe steps

1. **Install dependencies**  
   ```bash
   pip install fastapi uvicorn bcrypt pyjwt pydantic[email]
   ```

2. **Set the secret key**  
   In production:  
   ```bash
   export AUTH_SECRET_KEY="$(openssl rand -hex 32)"
   ```

3. **Run the server**  
   ```bash
   uvicorn main:app --reload
   ```

4. **Test endpoints**  
   - `POST /register` with JSON `{"username":"demo","password":"Str0ng!Passphrase#2025","email":"demo@example.com"}`
   - `POST /login` with `{"username":"demo","password":"Str0ng!Passphrase#2025"}`
   - Use returned token in `Authorization: Bearer <token>` for `GET /profile`

5. **Replace in‑memory storage** with a real database (PostgreSQL, SQLite with proper hashing) and implement refresh tokens for production.

> ⚠️ **Security reminder**: This code is a **foundation** – for a real application, add HTTPS, CSRF protection (if session‑based), account lockout after many failures, logging without secrets, and regular dependency updates.