"use client";

import { api } from "@/lib/api/client";
import { API_URL } from "@/lib/auth-store";

/** Server envelope shape — docs/05-api-spec.md §3. */
export type WsEnvelope = {
  channel: string;
  event: string;
  data: Record<string, unknown>;
  ts: string;
};

type Handler = (envelope: WsEnvelope) => void;

/**
 * Single multiplexed realtime socket. Channels are subscribed on demand
 * and re-subscribed automatically after reconnect.
 */
/** Heartbeat cadence — must stay below the server presence TTL (30s). */
const HEARTBEAT_MS = 12_000;

export class StudioSocket {
  private ws: WebSocket | null = null;
  private handlers = new Map<string, Set<Handler>>();
  private connecting = false;
  private closedByUser = false;
  private heartbeat: ReturnType<typeof setInterval> | null = null;
  private reconnectAttempts = 0;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  // FR-16.6 "viewing what" presence: the server carries this forward across
  // heartbeats, so it only needs to be sent again when it actually changes.
  private section: string | null = null;

  subscribe(channel: string, handler: Handler): () => void {
    let set = this.handlers.get(channel);
    if (!set) {
      set = new Set();
      this.handlers.set(channel, set);
      void this.sendSubscribe([channel]);
    }
    set.add(handler);

    return () => {
      const current = this.handlers.get(channel);
      if (!current) return;
      current.delete(handler);
      if (current.size === 0) {
        this.handlers.delete(channel);
        this.send({ op: "unsubscribe", channels: [channel] });
      }
    };
  }

  private async sendSubscribe(channels: string[]): Promise<void> {
    try {
      await this.ensureConnected();
    } catch {
      // No ticket or no socket yet: there is no close event to retry from.
      this.scheduleReconnect();
      return;
    }
    this.send({ op: "subscribe", channels });
  }

  private scheduleReconnect(): void {
    if (this.closedByUser || this.handlers.size === 0 || this.reconnectTimer !== null) return;
    // Exponential backoff with full jitter: a rolling restart drops every
    // client at once, so a flat delay would storm the gateway in unison.
    // Jitter spreads the herd; escalation (1s→30s cap) protects during a
    // sustained outage. Reset to 0 on a successful open (see onopen).
    const ceiling = Math.min(30_000, 1_000 * 2 ** this.reconnectAttempts);
    this.reconnectAttempts += 1;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (this.handlers.size > 0) void this.sendSubscribe([...this.handlers.keys()]);
    }, Math.random() * ceiling);
  }

  private async ensureConnected(): Promise<void> {
    if (this.ws?.readyState === WebSocket.OPEN || this.connecting) {
      // Wait for an in-flight connection to open.
      while (this.connecting) {
        await new Promise((r) => setTimeout(r, 50));
      }
      return;
    }
    this.connecting = true;
    this.closedByUser = false;
    try {
      const { data } = await api.GET("/api/v1/ws/ticket");
      if (!data) throw new Error("could not obtain ws ticket");
      const wsBase = API_URL.replace(/^http/, "ws");
      const socket = new WebSocket(`${wsBase}/api/v1/ws?ticket=${data.ticket}`);
      await new Promise<void>((resolve, reject) => {
        socket.onopen = () => {
          this.reconnectAttempts = 0; // healthy connection — reset backoff
          resolve();
        };
        socket.onerror = () => reject(new Error("ws connection failed"));
      });
      socket.onmessage = (msg) => {
        try {
          const envelope = JSON.parse(msg.data as string) as WsEnvelope;
          if (!envelope.channel) return; // op acks (subscribed/pong/...)
          this.handlers.get(envelope.channel)?.forEach((h) => h(envelope));
        } catch {
          // ignore malformed frames
        }
      };
      socket.onclose = () => {
        this.ws = null;
        this.stopHeartbeat();
        this.scheduleReconnect();
      };
      this.ws = socket;
      this.startHeartbeat();
    } finally {
      this.connecting = false;
    }
  }

  private startHeartbeat(): void {
    this.stopHeartbeat();
    // Keeps the connection warm and refreshes server-side presence (FR-16.6).
    this.heartbeat = setInterval(
      () => this.send({ op: "ping", section: this.section }),
      HEARTBEAT_MS,
    );
  }

  /** Report the section the user is currently viewing (FR-16.6). Sent right
   * away rather than waiting for the next heartbeat, so a teammate's view
   * updates promptly when someone switches pages. */
  setSection(section: string | null): void {
    if (section === this.section) return;
    this.section = section;
    this.send({ op: "ping", section });
  }

  private stopHeartbeat(): void {
    if (this.heartbeat !== null) {
      clearInterval(this.heartbeat);
      this.heartbeat = null;
    }
  }

  private send(frame: Record<string, unknown>): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(frame));
    }
  }

  close(): void {
    this.closedByUser = true;
    this.stopHeartbeat();
    if (this.reconnectTimer !== null) clearTimeout(this.reconnectTimer);
    this.reconnectTimer = null;
    this.ws?.close();
    this.ws = null;
    this.handlers.clear();
  }
}

export const studioSocket = new StudioSocket();
