import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

// The socket pulls a ticket from the API and reads API_URL; stub both so the
// unit under test is just the socket's own multiplexing/heartbeat logic.
vi.mock("@/lib/api/client", () => ({
  api: { GET: vi.fn(async () => ({ data: { ticket: "test-ticket" } })) },
}));
vi.mock("@/lib/auth-store", () => ({ API_URL: "http://localhost:8000" }));

import { api } from "@/lib/api/client";
import { StudioSocket } from "@/lib/ws";

/** Minimal WebSocket double: records sent frames, opens on next microtask. */
class FakeWebSocket {
  static OPEN = 1;
  static instances: FakeWebSocket[] = [];
  readyState = 0;
  sent: string[] = [];
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: (() => void) | null = null;
  onmessage: ((e: { data: string }) => void) | null = null;

  constructor(public url: string) {
    FakeWebSocket.instances.push(this);
    queueMicrotask(() => {
      this.readyState = FakeWebSocket.OPEN;
      this.onopen?.();
    });
  }
  send(data: string) {
    this.sent.push(data);
  }
  close() {
    this.readyState = 3;
    this.onclose?.();
  }
  get frames() {
    return this.sent.map((s) => JSON.parse(s));
  }
}

function ops(ws: FakeWebSocket): string[] {
  return ws.frames.map((f) => f.op);
}

beforeEach(() => {
  FakeWebSocket.instances = [];
  vi.stubGlobal("WebSocket", FakeWebSocket as unknown as typeof WebSocket);
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("StudioSocket", () => {
  it("connects once and sends a subscribe frame for a new channel", async () => {
    const socket = new StudioSocket();
    socket.subscribe("project:a", () => {});
    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1));
    const ws = FakeWebSocket.instances[0];

    await vi.waitFor(() =>
      expect(ws.frames).toContainEqual({ op: "subscribe", channels: ["project:a"] }),
    );
    expect(ws.url).toContain("ticket=test-ticket");
  });

  it("dedups handlers on one channel and only unsubscribes on the last", async () => {
    const socket = new StudioSocket();
    const off1 = socket.subscribe("project:a", () => {});
    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1));
    const ws = FakeWebSocket.instances[0];
    await vi.waitFor(() =>
      expect(ws.frames).toContainEqual({ op: "subscribe", channels: ["project:a"] }),
    );

    // Second handler on the same channel → no second subscribe frame.
    const off2 = socket.subscribe("project:a", () => {});
    expect(ops(ws).filter((o) => o === "subscribe")).toHaveLength(1);

    // First handler off → still subscribed, no unsubscribe yet.
    off1();
    expect(ops(ws)).not.toContain("unsubscribe");

    // Last handler off → unsubscribe frame sent.
    off2();
    await vi.waitFor(() =>
      expect(ws.frames).toContainEqual({ op: "unsubscribe", channels: ["project:a"] }),
    );
  });

  it("routes an envelope only to handlers of its channel", async () => {
    const socket = new StudioSocket();
    const a = vi.fn();
    const b = vi.fn();
    socket.subscribe("project:a", a);
    socket.subscribe("project:b", b);
    await vi.waitFor(() => expect(FakeWebSocket.instances).toHaveLength(1));
    const ws = FakeWebSocket.instances[0];

    const envelope = { channel: "project:a", event: "x", data: {}, ts: "t" };
    ws.onmessage?.({ data: JSON.stringify(envelope) });

    expect(a).toHaveBeenCalledWith(envelope);
    expect(b).not.toHaveBeenCalled();
  });

  it("reconnects and re-subscribes after an unexpected close", async () => {
    vi.useFakeTimers();
    const socket = new StudioSocket();
    socket.subscribe("project:a", () => {});
    await vi.advanceTimersByTimeAsync(0); // initial connect
    expect(FakeWebSocket.instances).toHaveLength(1);

    FakeWebSocket.instances[0].close(); // server drops the connection
    // First backoff ceiling is 1s (full jitter → 0–1000ms); flush it + the
    // async ticket fetch + onopen so the reconnect completes.
    await vi.advanceTimersByTimeAsync(1_000);
    expect(FakeWebSocket.instances.length).toBeGreaterThanOrEqual(2);

    const reconnected = FakeWebSocket.instances[FakeWebSocket.instances.length - 1];
    await vi.advanceTimersByTimeAsync(0);
    expect(reconnected.frames).toContainEqual({
      op: "subscribe",
      channels: ["project:a"],
    });
  });

  it("emits heartbeat pings on an interval while connected", async () => {
    vi.useFakeTimers();
    const socket = new StudioSocket();
    socket.subscribe("project:a", () => {});
    // Flush the async connect (ticket fetch + onopen microtask).
    await vi.advanceTimersByTimeAsync(0);
    const ws = FakeWebSocket.instances[0];
    expect(ws).toBeDefined();

    await vi.advanceTimersByTimeAsync(12_000);
    expect(ops(ws)).toContain("ping");
  });

  it("reports a section change immediately, and carries it on later heartbeats (FR-16.6)", async () => {
    vi.useFakeTimers();
    const socket = new StudioSocket();
    socket.subscribe("project:a", () => {});
    await vi.advanceTimersByTimeAsync(0);
    const ws = FakeWebSocket.instances[0];

    socket.setSection("Models");
    expect(ws.frames).toContainEqual({ op: "ping", section: "Models" });

    await vi.advanceTimersByTimeAsync(12_000);
    const pings = ws.frames.filter((f) => f.op === "ping");
    expect(pings[pings.length - 1]).toEqual({ op: "ping", section: "Models" });
  });

  it("does not resend a section that hasn't changed", async () => {
    vi.useFakeTimers();
    const socket = new StudioSocket();
    socket.subscribe("project:a", () => {});
    await vi.advanceTimersByTimeAsync(0);
    const ws = FakeWebSocket.instances[0];

    socket.setSection("Models");
    const sentAfterFirst = ws.sent.length;
    socket.setSection("Models"); // same value again
    expect(ws.sent.length).toBe(sentAfterFirst);
  });

  it("setSection before any connection exists does not throw", () => {
    const socket = new StudioSocket();
    expect(() => socket.setSection("Data")).not.toThrow();
  });

  it.each(["ticket", "open"])("keeps trying after a failed %s", async (step) => {
    vi.useFakeTimers();
    let down = true;
    vi.mocked(api.GET).mockImplementation((async () =>
      step === "ticket" && down ? { error: {} } : { data: { ticket: "t" } }) as never);
    class Flaky extends FakeWebSocket {
      constructor(url: string) {
        super(url);
        if (step === "open" && down) {
          queueMicrotask(() => this.onerror?.());
          this.onopen = null;
          Object.defineProperty(this, "onopen", { get: () => null, set: () => {} });
        }
      }
    }
    vi.stubGlobal("WebSocket", Flaky as unknown as typeof WebSocket);
    const socket = new StudioSocket();
    socket.subscribe("project:a", () => {});
    await vi.advanceTimersByTimeAsync(5_000);
    down = false;
    await vi.advanceTimersByTimeAsync(60_000);
    const last = FakeWebSocket.instances.at(-1)!;
    expect(last.frames).toContainEqual({ op: "subscribe", channels: ["project:a"] });
    socket.close();
  });
});
