# Security notes

## Assets
Transaction data (amounts, dates, merchant descriptions), account credentials, and session tokens.

## Controls in place

| Threat | Control | Where |
|---|---|---|
| Password database theft | scrypt (N=2^14, r=8, p=1) with a per-user random salt. Plaintext is never stored or logged. | `core/security.py` |
| Account enumeration | Login returns the same message for unknown email and wrong password. | `api/auth.py` |
| Brute force on login/registration | Fixed-window rate limit per client IP (default 10 per minute). | `core/ratelimit.py` |
| Session token theft via JavaScript | Tokens live in httpOnly cookies. The frontend never reads them. | `api/auth.py`, `frontend/src/api.ts` |
| CSRF | SameSite=Lax cookies, and state changes use POST/DELETE only (no GET side effects). CORS is an explicit allow-list, so other origins cannot read responses. | `api/auth.py`, `main.py` |
| Long-lived stolen refresh token | Rotation on every use. Reuse of a revoked token revokes all of that user's sessions. | `api/auth.py` |
| Refresh token database leak | Only SHA-256 hashes are stored. | `core/security.py` |
| Cross-user data access (IDOR) | Every query filters on `user_id`. Foreign IDs return 404. | `api/uploads.py` (`owned_upload`) |
| Privilege escalation | Admin role comes only from `ADMIN_EMAILS` at registration. | `api/auth.py`, `api/deps.py` |
| Oversized or malicious uploads | Size limit read in a bounded chunk, row limit, column validation, and only `.csv` accepted. | `api/uploads.py` |
| Data leaving the system to an LLM | PII redaction on every description. Facts exclude raw rows. Chat tools are fixed and scoped to one upload. | `core/pii.py`, `llm/` |
| LLM outage or misbehaviour | Automatic fallback to the local provider. Fixed category list for LLM output. | `llm/providers.py` |
| Silent data access | Audit log of sign-ins, failures, uploads, deletes, and refresh-token reuse, with IP. | `core/db.py` (`AuditLog`) |
| Browser attacks | Strict CORS allow-list, `nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, CSP on API responses, `Cache-Control: no-store`. | `main.py`, `frontend/nginx.conf` |
| Secrets in code | All secrets come from environment variables. `.env` is gitignored. | `core/config.py`, `.gitignore` |

## Known gaps (honest list)

- **No email verification or password reset.** Anyone can register any address they can type.
- **No MFA.**
- **Rate limiter is per process and in memory.** It resets on restart and does not span instances.
- **Default JWT secret is for development only.** The code does not refuse to start with it. Set `JWT_SECRET` in any real deployment.
- **Redaction is pattern-based.** It will miss some personal data, for example names inside free text.
- **Uploaded data is stored in plaintext** in the database. Encryption at rest depends on the database host.
- **No deletion schedule.** Uploads persist until the user deletes them. There is no automatic retention limit.
- **CSRF protection relies on SameSite=Lax.** Older browsers that ignore the attribute are not protected by it.
- **Chat and insights** have no per-user daily cost cap. The rate limit only bounds request frequency.
- **Logs** include raw exception text for failed analyses, which may contain fragments of the uploaded data.

## Reporting
This is a portfolio project. If you find a vulnerability, please open a private issue on the repository.
