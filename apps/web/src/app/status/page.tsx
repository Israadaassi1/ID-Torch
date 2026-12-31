// This page is rendered on the server, where the same-origin build's empty
// NEXT_PUBLIC_API_URL is no address: the compose stack names the API instead.
function apiUrl(): string {
  return (
    process.env.STUDIO_API_INTERNAL_URL ||
    process.env.NEXT_PUBLIC_API_URL ||
    "http://localhost:8000"
  );
}

type ReadyResponse = {
  status: string;
  checks: Record<string, string>;
};

async function getReadiness(): Promise<ReadyResponse | null> {
  try {
    const res = await fetch(`${apiUrl()}/api/v1/health/ready`, {
      cache: "no-store",
    });
    if (!res.ok) return null;
    return (await res.json()) as ReadyResponse;
  } catch {
    return null;
  }
}

function StatusDot({ ok }: { ok: boolean }) {
  return (
    <span
      className={`inline-block size-2.5 rounded-full ${
        ok ? "bg-success" : "bg-danger"
      }`}
    />
  );
}

export default async function Home() {
  const ready = await getReadiness();
  const checks: [string, string][] = [
    ["api", ready ? "ok" : "unreachable"],
    ...Object.entries(ready?.checks ?? {}),
  ];

  return (
    <main className="flex flex-1 flex-col items-center justify-center gap-10 px-6 py-24">
      <div className="text-center">
        <p className="mb-3 text-sm font-medium tracking-widest text-primary uppercase">
          ID-Torch
        </p>
        <h1 className="max-w-2xl text-4xl font-semibold tracking-tight text-fg sm:text-5xl">
          The intelligent operating system for{" "}
          <span className="text-accent">PyTorch</span> models.
        </h1>
        <p className="mx-auto mt-4 max-w-xl text-lg text-fg-secondary">
          Build, train, deploy, and understand — through conversation, canvas,
          and code.
        </p>
      </div>

      <section
        aria-label="System status"
        className="w-full max-w-md rounded-xl border border-white/8 bg-surface p-6"
      >
        <h2 className="mb-4 text-sm font-medium text-fg-secondary">
          Dev environment status
        </h2>
        <ul className="flex flex-col gap-3">
          {checks.map(([name, status]) => (
            <li
              key={name}
              className="flex items-center justify-between rounded-lg bg-elevated px-4 py-2.5"
            >
              <span className="font-mono text-sm text-fg">{name}</span>
              <span className="flex items-center gap-2 text-sm text-fg-secondary">
                <StatusDot ok={status === "ok"} />
                {status}
              </span>
            </li>
          ))}
        </ul>
      </section>

      <p className="text-sm text-fg-muted">
        Phase 0 foundations · see <span className="font-mono">docs/ROADMAP.md</span>
      </p>
    </main>
  );
}
