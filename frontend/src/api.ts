// Thin API client. Cookies (httpOnly) carry the session, so nothing sensitive is stored in JS.
// On a 401 the client tries one silent refresh (rotating the refresh token) and retries once.

const BASE = import.meta.env.VITE_API_URL ?? "";

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

let refreshing: Promise<boolean> | null = null;

async function refreshSession(): Promise<boolean> {
  if (!refreshing) {
    refreshing = fetch(`${BASE}/api/auth/refresh`, { method: "POST", credentials: "include" })
      .then((r) => r.ok)
      .catch(() => false)
      .finally(() => {
        refreshing = null;
      });
  }
  return refreshing;
}

export async function request<T>(path: string, init: RequestInit = {}, retry = true): Promise<T> {
  const headers: Record<string, string> = { ...(init.headers as Record<string, string> | undefined) };
  if (init.body && !(init.body instanceof FormData)) headers["Content-Type"] = "application/json";

  const res = await fetch(`${BASE}/api${path}`, { ...init, headers, credentials: "include" });

  if (res.status === 401 && retry && !path.startsWith("/auth/")) {
    if (await refreshSession()) return request<T>(path, init, false);
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: res.statusText }));
    const detail = typeof body.detail === "string" ? body.detail : "Request failed";
    throw new ApiError(detail, res.status);
  }
  if (res.status === 204) return undefined as T;
  return (await res.json()) as T;
}

export const api = {
  get: <T,>(path: string) => request<T>(path),
  post: <T,>(path: string, body?: unknown) =>
    request<T>(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) }),
  put: <T,>(path: string, body: unknown) =>
    request<T>(path, { method: "PUT", body: JSON.stringify(body) }),
  del: (path: string) => request<void>(path, { method: "DELETE" }),
  // columnMap names the file's own columns, for example { date: "Posted", amount: "Value" }.
  // Empty entries are left out so the server auto-detects those fields.
  upload: <T,>(file: File, columnMap?: Record<string, string>) => {
    const form = new FormData();
    form.append("file", file);
    const chosen = Object.fromEntries(Object.entries(columnMap ?? {}).filter(([, v]) => v.trim() !== ""));
    if (Object.keys(chosen).length > 0) form.append("column_map", JSON.stringify(chosen));
    return request<T>("/uploads", { method: "POST", body: form });
  },
};
