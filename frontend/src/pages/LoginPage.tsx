import { useState, type FormEvent } from "react";
import { Navigate, useNavigate } from "react-router-dom";
import { api } from "../api";
import { errorMessage, useAuth } from "../auth";
import { Button } from "../components/Button";

const FEATURES = [
  "Categorises spending with a hybrid ML + LLM pipeline",
  "Forecasts with backtested models and 90% intervals",
  "Explains unusual transactions feature by feature",
  "Answers questions from your own data",
];

type Mode = "login" | "register" | "forgot" | "reset";

const HEADINGS: Record<Mode, [string, string]> = {
  login: ["Welcome back", "Sign in to open your analyses."],
  register: ["Create your account", "Set an email and a password to get started."],
  forgot: ["Reset your password", "Enter your email and we will send a reset link."],
  reset: ["Choose a new password", "Paste the token from your reset link and pick a new password."],
};

export function LoginPage() {
  const { user, login, register } = useAuth();
  const navigate = useNavigate();
  const [mode, setMode] = useState<Mode>("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [code, setCode] = useState("");
  const [needCode, setNeedCode] = useState(false);
  const [token, setToken] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  if (user) return <Navigate to="/" replace />;

  function switchMode(next: Mode) {
    setMode(next);
    setError(null);
    setNotice(null);
    setNeedCode(false);
    setCode("");
  }

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setNotice(null);
    setBusy(true);
    try {
      if (mode === "login") {
        await login(email, password, needCode ? code : undefined);
        navigate("/");
      } else if (mode === "register") {
        await register(email, password);
        navigate("/");
      } else if (mode === "forgot") {
        const res = await api.post<{ detail: string }>("/auth/password-reset/request", { email });
        setNotice(`${res.detail} In this local setup the reset link is written to the server log.`);
        setMode("reset");
      } else {
        await api.post("/auth/password-reset/confirm", { token: token.trim(), password });
        setPassword("");
        setToken("");
        switchMode("login");
        setNotice("Your password has been changed. Sign in with the new one.");
      }
    } catch (err) {
      const msg = errorMessage(err);
      if (mode === "login" && msg === "TOTP_REQUIRED") {
        setNeedCode(true);
        setNotice("Enter the 6-digit code from your authenticator app.");
      } else if (mode === "login" && msg === "TOTP_INVALID") {
        setError("That code is not valid. Check your authenticator app and try again.");
      } else {
        setError(msg);
      }
    } finally {
      setBusy(false);
    }
  }

  const [title, subtitle] = HEADINGS[mode];
  const submitLabel = { login: "Sign in", register: "Create account", forgot: "Send reset link", reset: "Set new password" }[mode];

  return (
    <div className="auth-page">
      <aside className="auth-brand">
        <div className="brand">
          <span className="brand-mark" aria-hidden>F</span>
          <div>
            <div className="brand-name">Finance Analyzer</div>
            <div className="brand-sub">Spending analysis</div>
          </div>
        </div>
        <h2 className="auth-headline">Categorise, forecast and question your bank transactions.</h2>
        <ul className="auth-features">
          {FEATURES.map((f) => <li key={f}>{f}</li>)}
        </ul>
        <p className="hint">Your uploads are visible only to your account.</p>
      </aside>

      <section className="auth-panel">
        <div className="auth-card">
          <h1>{title}</h1>
          <p className="muted">{subtitle}</p>

          <form onSubmit={onSubmit} className="stack">
            {(mode === "login" || mode === "register" || mode === "forgot") && (
              <label>
                Email
                <input type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} placeholder="you@example.com" />
              </label>
            )}
            {mode === "reset" && (
              <label>
                Reset token
                <input type="text" required value={token} onChange={(e) => setToken(e.target.value)} autoComplete="off" spellCheck={false} />
              </label>
            )}
            {(mode === "login" || mode === "register" || mode === "reset") && (
              <label>
                {mode === "reset" ? "New password" : "Password"}
                <input
                  type="password"
                  autoComplete={mode === "login" ? "current-password" : "new-password"}
                  required
                  minLength={10}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder={mode === "login" ? "" : "At least 10 characters"}
                />
              </label>
            )}
            {mode === "login" && needCode && (
              <label>
                Authenticator code
                <input
                  type="text" inputMode="numeric" autoComplete="one-time-code" required maxLength={10}
                  value={code} onChange={(e) => setCode(e.target.value)} placeholder="123 456"
                />
              </label>
            )}

            {notice && <div className="notice" role="status">{notice}</div>}
            {error && <div className="alert" role="alert">{error}</div>}

            <Button type="submit" variant="primary" className="btn-block" loading={busy}>
              {submitLabel}
            </Button>
          </form>

          {mode === "login" && (
            <p className="switch">
              <Button variant="link" onClick={() => switchMode("forgot")}>Forgot password?</Button>
            </p>
          )}
          <p className="switch">
            {mode === "login" && (<>New here?{" "}<Button variant="link" onClick={() => switchMode("register")}>Create an account</Button></>)}
            {mode === "register" && (<>Already have an account?{" "}<Button variant="link" onClick={() => switchMode("login")}>Sign in</Button></>)}
            {(mode === "forgot" || mode === "reset") && (<Button variant="link" onClick={() => switchMode("login")}>Back to sign in</Button>)}
          </p>
        </div>
      </section>
    </div>
  );
}
