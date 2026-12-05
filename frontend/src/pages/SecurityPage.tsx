import { useEffect, useState, type FormEvent } from "react";
import { api } from "../api";
import { errorMessage } from "../auth";
import { Button } from "../components/Button";

interface TwoFactorStatus {
  enabled: boolean;
  pending_setup: boolean;
}

interface TwoFactorSetup {
  secret: string;
  otpauth_uri: string;
}

export function SecurityPage() {
  const [status, setStatus] = useState<TwoFactorStatus | null>(null);
  const [setup, setSetup] = useState<TwoFactorSetup | null>(null);
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [success, setSuccess] = useState<string | null>(null);

  async function loadStatus() {
    setStatus(await api.get<TwoFactorStatus>("/auth/2fa/status"));
  }

  useEffect(() => {
    loadStatus().catch((err) => setError(errorMessage(err)));
  }, []);

  async function run(action: () => Promise<unknown>, done: string) {
    setError(null);
    setSuccess(null);
    setBusy(true);
    try {
      await action();
      setCode("");
      setSuccess(done);
      await loadStatus();
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  }

  async function startSetup() {
    await run(async () => setSetup(await api.post<TwoFactorSetup>("/auth/2fa/setup")), "Scan the key below, then enter a code to turn two-factor on.");
  }

  function onEnable(e: FormEvent) {
    e.preventDefault();
    // Hide the setup key only once the code is accepted, so a typo does not force a new key.
    run(async () => {
      await api.post("/auth/2fa/enable", { code });
      setSetup(null);
    }, "Two-factor sign-in is on. You will be asked for a code at each sign-in.");
  }

  function onDisable(e: FormEvent) {
    e.preventDefault();
    run(() => api.post("/auth/2fa/disable", { code }), "Two-factor sign-in is off.");
  }

  return (
    <div className="stack-lg">
      <header className="page-header">
        <div>
          <h1>Security</h1>
          <p className="muted">Protect your account with a second step at sign-in.</p>
        </div>
      </header>

      <section className="card stack">
        <div className="row between">
          <h2>Two-factor sign-in</h2>
          {status && (
            <span className={`badge ${status.enabled ? "badge-completed" : "badge-processing"}`}>
              {status.enabled ? "On" : "Off"}
            </span>
          )}
        </div>

        {status === null && <div className="skeleton" style={{ width: "60%" }} />}

        {status?.enabled && (
          <form onSubmit={onDisable} className="stack">
            <p className="muted small">Sign-in asks for a code from your authenticator app. To turn this off, enter a current code.</p>
            <label>
              Authenticator code
              <input type="text" inputMode="numeric" autoComplete="one-time-code" required maxLength={10} value={code} onChange={(e) => setCode(e.target.value)} />
            </label>
            <Button type="submit" variant="danger" loading={busy}>Turn off two-factor</Button>
          </form>
        )}

        {status && !status.enabled && !setup && (
          <div className="stack">
            <p className="muted small">
              Uses a free authenticator app (Google Authenticator, Microsoft Authenticator, Aegis, 1Password and others).
            </p>
            <Button variant="primary" loading={busy} onClick={startSetup}>
              {status.pending_setup ? "Start set-up again" : "Set up two-factor"}
            </Button>
          </div>
        )}

        {status && !status.enabled && setup && (
          <form onSubmit={onEnable} className="stack">
            <p className="small"><strong>1.</strong> In your authenticator app, choose “Enter a setup key” and paste this key:</p>
            <code className="setup-key" aria-label="Setup key">{setup.secret}</code>
            <p className="small"><strong>2.</strong> Enter the six-digit code the app shows now:</p>
            <label>
              Code
              <input type="text" inputMode="numeric" autoComplete="one-time-code" required maxLength={10} value={code} onChange={(e) => setCode(e.target.value)} placeholder="123 456" />
            </label>
            <Button type="submit" variant="primary" loading={busy}>Turn on two-factor</Button>
          </form>
        )}

        {error && <div className="alert" role="alert">{error}</div>}
        {success && <div className="notice" role="status">{success}</div>}
      </section>

      <section className="card stack">
        <h2>Password</h2>
        <p className="muted small">
          Forgot your password? Choose “Forgot password?” on the sign-in page. Changing your password
          signs out every other session.
        </p>
      </section>
    </div>
  );
}
