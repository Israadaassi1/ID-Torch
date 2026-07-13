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
class StudioSocket {
  private ws: WebSocket | null = null;
  private handlers = new Map<string, Set<Handler>>();
  private connecting = false;
  private closedByUser = false;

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
    await this.ensureConnected();
    this.send({ op: "subscribe", channels });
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
        socket.onopen = () => resolve();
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
        if (!this.closedByUser && this.handlers.size > 0) {
          setTimeout(() => {
            void this.sendSubscribe([...this.handlers.keys()]);
          }, 2000);
        }
      };
      this.ws = socket;
    } finally {
      this.connecting = false;
    }
  }

  private send(frame: Record<string, unknown>): void {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify(frame));
    }
  }

  close(): void {
    this.closedByUser = true;
    this.ws?.close();
    this.ws = null;
    this.handlers.clear();
  }
}

export const studioSocket = new StudioSocket();
