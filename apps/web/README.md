# Web app

Next.js (App Router) frontend for ID-Torch. Run commands from the repository root.

```sh
pnpm install
pnpm dev:web          # http://localhost:3000
pnpm test:web         # vitest
pnpm lint:web
pnpm typecheck:web
pnpm --filter web e2e # Playwright; needs a running API and web app
```

- In the Docker dev stack the web container has no source mount. For live editing run `docker compose -f infra/compose.dev.yaml watch web`.
- Only a 401 from refresh signs the user out. Other failures keep the session and show a retry banner (`src/lib/auth-store.ts`, `src/components/connection-banner.tsx`).
- The API address is `NEXT_PUBLIC_API_URL`, default `http://localhost:8000`.
- API types in `src/lib/api/schema.d.ts` are generated: `pnpm gen:api`.

Setup of the API and infrastructure is in the [root README](../../README.md).
