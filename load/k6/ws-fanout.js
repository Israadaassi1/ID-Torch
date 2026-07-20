// k6 WebSocket capacity test — validates the NFR-2 gateway scale claim:
// "200 concurrent telemetry streams per API node with < 2 s latency"
// (docs/01-srs.md NFR-2, docs/09-testing-strategy.md §8).
//
// Each virtual user opens one socket, subscribes to a project channel, and
// then measures round-trip latency by pinging the gateway on an interval —
// exercising the read/write path while N sockets are held concurrently.
//
// Usage (against a deployed/staging API):
//   k6 run -e BASE_URL=https://staging.example.com -e STREAMS=200 load/k6/ws-fanout.js
//
// STREAMS defaults low for a local smoke run; pass 200 on the reference host.

import ws from "k6/ws";
import http from "k6/http";
import { check } from "k6";
import { Trend, Counter } from "k6/metrics";

const BASE_URL = __ENV.BASE_URL || "http://localhost:8000";
const WS_URL = BASE_URL.replace(/^http/, "ws");
const STREAMS = Number(__ENV.STREAMS || 25);
const DURATION = __ENV.DURATION || "1m";
const HOLD_MS = Number(__ENV.HOLD_MS || 30000); // socket lifetime before reconnect
const PING_MS = 5000;
const PASSWORD = "s3cret-passw0rd!";

const rtt = new Trend("ws_ping_rtt", true);
const wsErrors = new Counter("ws_errors");
const wsConnected = new Counter("ws_connected");

export const options = {
  scenarios: {
    fanout: {
      executor: "constant-vus",
      vus: STREAMS,
      duration: DURATION,
    },
  },
  thresholds: {
    ws_ping_rtt: ["p(95)<2000"], // NFR-2: < 2 s under concurrent load
    ws_errors: ["count<1"], // no socket errors
    "checks{type:handshake}": ["rate>0.99"], // ≥99% sockets reach 101
  },
};

// One user + project shared by every stream — all VUs subscribe to the same
// project channel, so this also fans one channel out to STREAMS subscribers.
export function setup() {
  const email = `wsload-${Date.now()}@example.com`;
  const reg = http.post(
    `${BASE_URL}/api/v1/auth/register`,
    JSON.stringify({ email, password: PASSWORD, name: "WsLoad" }),
    { headers: { "Content-Type": "application/json" } },
  );
  check(reg, { "register 201": (r) => r.status === 201 });

  const login = http.post(
    `${BASE_URL}/api/v1/auth/login`,
    JSON.stringify({ email, password: PASSWORD }),
    { headers: { "Content-Type": "application/json" } },
  );
  const token = login.json("access_token");

  const project = http.post(
    `${BASE_URL}/api/v1/projects`,
    JSON.stringify({ name: "WS Load" }),
    {
      headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
    },
  );
  return { token, projectId: project.json("id") };
}

export default function (data) {
  // Tickets are single-use, so mint a fresh one for each connection.
  const ticket = http
    .get(`${BASE_URL}/api/v1/ws/ticket`, {
      headers: { Authorization: `Bearer ${data.token}` },
    })
    .json("ticket");

  const res = ws.connect(`${WS_URL}/api/v1/ws?ticket=${ticket}`, {}, function (socket) {
    let pingSentAt = 0;

    socket.on("open", () => {
      wsConnected.add(1);
      socket.send(
        JSON.stringify({ op: "subscribe", channels: [`project:${data.projectId}`] }),
      );
      socket.setInterval(() => {
        pingSentAt = Date.now();
        socket.send(JSON.stringify({ op: "ping" }));
      }, PING_MS);
    });

    socket.on("message", (msg) => {
      let frame;
      try {
        frame = JSON.parse(msg);
      } catch {
        return;
      }
      if (frame.op === "pong" && pingSentAt) rtt.add(Date.now() - pingSentAt);
    });

    socket.on("error", (e) => {
      // Normal closes surface here too; only count real transport errors.
      if (e && e.error && e.error() !== "websocket: close sent") wsErrors.add(1);
    });

    // Hold the stream, then close so the VU recycles into a fresh connection.
    socket.setTimeout(() => socket.close(), HOLD_MS);
  });

  check(res, { "ws handshake 101": (r) => r && r.status === 101 }, { type: "handshake" });
}
