import { useState, type FormEvent } from "react";
import { Navigate, useNavigate } from "react-router-dom";
import { errorMessage, useAuth } from "../auth";
import { Button } from "../components/Button";

const FEATURES = [
  "Categorises spending with a hybrid ML + LLM pipeline",
  "Forecasts with backtested models and 90% intervals",
  "Explains unusual transactions feature by feature",
  "Answers questions from your own data",
];

export function LoginPage() {
  const { user, login, register } = useAuth();
  const navigate = useNavigate();
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  if (user) return <Navigate to="/" replace />;

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      if (mode === "login") await login(email, password);
      else await register(email, password);
      navigate("/");
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  const isLogin = mode === "login";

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
          <h1>{isLogin ? "Welcome back" : "Create your account"}</h1>
          <p className="muted">{isLogin ? "Sign in to open your analyses." : "Set an email and a password to get started."}</p>

          <form onSubmit={onSubmit} className="stack">
            <label>
              Email
              <input type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} placeholder="you@example.com" />
            </label>
            <label>
              Password
              <input
                type="password"
                autoComplete={isLogin ? "current-password" : "new-password"}
                required
                minLength={10}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder={isLogin ? "" : "At least 10 characters"}
              />
            </label>
            {error && <div className="alert" role="alert">{error}</div>}
            <Button type="submit" variant="primary" className="btn-block" loading={busy}>
              {isLogin ? "Sign in" : "Create account"}
            </Button>
          </form>

          <p className="switch">
            {isLogin ? "New here?" : "Already have an account?"}{" "}
            <Button variant="link" onClick={() => setMode(isLogin ? "register" : "login")}>
              {isLogin ? "Create an account" : "Sign in"}
            </Button>
          </p>
        </div>
      </section>
    </div>
  );
}
