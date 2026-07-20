// k6 API load test — enforces the NFR-1 latency budgets (docs/09-testing-strategy.md §8).
//
//   CRUD read endpoints:  p95 < 300 ms   at a sustained target rate
//   Aggregate/analytics:  p95 < 1 s
//   Error rate:           < 1%
//
// Usage (run against a deployed/staging API, never your laptop for real numbers):
//   k6 run -e BASE_URL=https://staging.example.com -e TARGET_RPS=200 load/k6/api-crud.js
//
// Defaults are modest so a smoke run works locally; pass TARGET_RPS=200 on the
// reference host to validate the real NFR-1 gate.

import http from "k6/http";
import { check, fail } from "k6";
import { Trend } from "k6/metrics";

const BASE_URL = __ENV.BASE_URL || "http://localhost:8000";
const TARGET_RPS = Number(__ENV.TARGET_RPS || 50);
const DURATION = __ENV.DURATION || "1m";
const PASSWORD = "s3cret-passw0rd!";

// Separate latency trends per endpoint class so the thresholds map to NFR-1.
const crudLatency = new Trend("crud_latency", true);
const analyticsLatency = new Trend("analytics_latency", true);

export const options = {
  scenarios: {
    crud: {
      executor: "ramping-arrival-rate",
      startRate: Math.ceil(TARGET_RPS / 10),
      timeUnit: "1s",
      preAllocatedVUs: Math.max(50, TARGET_RPS),
      maxVUs: Math.max(200, TARGET_RPS * 4),
      stages: [
        { target: TARGET_RPS, duration: "20s" }, // ramp up
        { target: TARGET_RPS, duration: DURATION }, // hold
        { target: 0, duration: "10s" }, // ramp down
      ],
    },
  },
  thresholds: {
    crud_latency: ["p(95)<300"], // NFR-1: CRUD p95 < 300 ms
    analytics_latency: ["p(95)<1000"], // NFR-1: analytics p95 < 1 s
    http_req_failed: ["rate<0.01"], // < 1% errors
  },
};

// Provision one user + project once; every VU reuses the token.
export function setup() {
  const email = `load-${Date.now()}@example.com`;
  const reg = http.post(
    `${BASE_URL}/api/v1/auth/register`,
    JSON.stringify({ email, password: PASSWORD, name: "Load" }),
    { headers: { "Content-Type": "application/json" } },
  );
  if (reg.status !== 201) fail(`register failed: ${reg.status} ${reg.body}`);

  const login = http.post(
    `${BASE_URL}/api/v1/auth/login`,
    JSON.stringify({ email, password: PASSWORD }),
    { headers: { "Content-Type": "application/json" } },
  );
  if (login.status !== 200) fail(`login failed: ${login.status}`);
  const token = login.json("access_token");

  const auth = { headers: { Authorization: `Bearer ${token}` } };
  const project = http.post(
    `${BASE_URL}/api/v1/projects`,
    JSON.stringify({ name: "Load Test" }),
    { headers: { ...auth.headers, "Content-Type": "application/json" } },
  );
  if (project.status !== 201) fail(`project create failed: ${project.status}`);

  return { token, projectId: project.json("id") };
}

export default function (data) {
  const auth = { headers: { Authorization: `Bearer ${data.token}` } };
  const pid = data.projectId;

  // CRUD read endpoints — the p95<300ms budget.
  const crud = [
    ["list_projects", `${BASE_URL}/api/v1/projects`],
    ["get_project", `${BASE_URL}/api/v1/projects/${pid}`],
    ["list_datasets", `${BASE_URL}/api/v1/projects/${pid}/datasets`],
    ["list_models", `${BASE_URL}/api/v1/projects/${pid}/models`],
    ["list_runs", `${BASE_URL}/api/v1/projects/${pid}/runs`],
    ["list_deployments", `${BASE_URL}/api/v1/projects/${pid}/deployments`],
  ];
  const [name, url] = crud[Math.floor(Math.random() * crud.length)];
  const res = http.get(url, { ...auth, tags: { endpoint: name } });
  crudLatency.add(res.timings.duration);
  check(res, { "crud 2xx": (r) => r.status >= 200 && r.status < 300 });

  // An aggregate/analytics endpoint — the p95<1s budget.
  const activity = http.get(`${BASE_URL}/api/v1/projects/${pid}/activity?limit=20`, {
    ...auth,
    tags: { endpoint: "activity_feed" },
  });
  analyticsLatency.add(activity.timings.duration);
  check(activity, { "activity 2xx": (r) => r.status >= 200 && r.status < 300 });
}
