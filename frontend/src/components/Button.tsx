import type { ButtonHTMLAttributes, ReactNode } from "react";

type Variant = "primary" | "secondary" | "ghost" | "danger" | "link" | "chip";

interface Props extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  loading?: boolean;
  children: ReactNode;
}

/**
 * The only button in the app. The loading state keeps the label in place (so the
 * width does not jump) and shows a spinner over it; the button is disabled while busy.
 */
export function Button({ variant = "primary", loading = false, disabled, className, children, type = "button", ...rest }: Props) {
  const cls = ["btn", `btn-${variant}`, loading && "is-loading", className].filter(Boolean).join(" ");
  return (
    <button {...rest} type={type} className={cls} disabled={disabled || loading} aria-busy={loading || undefined}>
      {loading && <span className="btn-spinner" aria-hidden />}
      <span className="btn-label">{children}</span>
    </button>
  );
}
