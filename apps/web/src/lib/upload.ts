"use client";

import { zipSync } from "fflate";

import { api } from "@/lib/api/client";

/**
 * Chunked dataset upload (FR-3.1): start a session, PUT each part directly
 * to storage via its presigned URL, then complete with ETags.
 *
 * Resumable: progress is tracked per part (not just per file), so a dropped
 * connection retries only the failed part, and a lost page (reload, crash)
 * can resume from whatever storage already has — see resumeOrStart below.
 */

const PART_RETRY_ATTEMPTS = 3;
const PART_RETRY_BASE_MS = 500;

type CompletedPart = { part_number: number; etag: string };
type RemainingPart = { part_number: number; url: string };

type PendingUpload = {
  sessionId: string;
  partSize: number;
};

const PENDING_STORAGE_KEY = "studio.upload.pending.v1";

/** Identifies "the same file" across a reload well enough to resume: name,
 * size and the browser's last-modified timestamp, scoped to one dataset. */
function fingerprint(datasetId: string, file: File): string {
  return `${datasetId}:${file.name}:${file.size}:${file.lastModified}`;
}

function readPendingMap(): Record<string, PendingUpload> {
  try {
    const raw = localStorage.getItem(PENDING_STORAGE_KEY);
    return raw ? (JSON.parse(raw) as Record<string, PendingUpload>) : {};
  } catch {
    return {}; // storage disabled/unavailable — just can't resume later.
  }
}

function writePendingMap(all: Record<string, PendingUpload>): void {
  try {
    localStorage.setItem(PENDING_STORAGE_KEY, JSON.stringify(all));
  } catch {
    // best-effort; losing this just means a future reload can't resume.
  }
}

function loadPending(key: string): PendingUpload | null {
  return readPendingMap()[key] ?? null;
}

function savePending(key: string, value: PendingUpload): void {
  const all = readPendingMap();
  all[key] = value;
  writePendingMap(all);
}

function clearPending(key: string): void {
  const all = readPendingMap();
  if (key in all) {
    delete all[key];
    writePendingMap(all);
  }
}

async function putPartWithRetry(url: string, chunk: Blob, partNumber: number): Promise<string> {
  let lastError: unknown;
  for (let attempt = 1; attempt <= PART_RETRY_ATTEMPTS; attempt++) {
    try {
      const res = await fetch(url, { method: "PUT", body: chunk });
      if (!res.ok) throw new Error(`Part ${partNumber} upload failed (${res.status})`);
      const etag = res.headers.get("etag");
      if (!etag) throw new Error("Storage did not return an ETag for a part.");
      return etag;
    } catch (err) {
      lastError = err;
      if (attempt < PART_RETRY_ATTEMPTS) {
        await new Promise((r) => setTimeout(r, PART_RETRY_BASE_MS * 2 ** (attempt - 1)));
      }
    }
  }
  throw lastError instanceof Error ? lastError : new Error(String(lastError));
}

async function startSession(
  datasetId: string,
  file: File,
): Promise<{ sessionId: string; partSize: number; remaining: RemainingPart[] }> {
  const start = await api.POST("/api/v1/datasets/{dataset_id}/upload-sessions", {
    params: { path: { dataset_id: datasetId } },
    body: {
      filename: file.name,
      total_bytes: file.size,
      content_type: file.type || "application/octet-stream",
    },
  });
  if (start.error) throw start.error;
  const { session_id, part_size, part_urls } = start.data;
  return {
    sessionId: session_id,
    partSize: part_size,
    remaining: part_urls.map((url, i) => ({ part_number: i + 1, url })),
  };
}

/** Picks up a previously-started session where it left off — storage may
 * already have some parts, and the rest get freshly presigned URLs (the
 * originals may have expired during the pause). Falls back to a brand-new
 * session if the old one is gone, expired, or already finished. */
async function resumeOrStart(
  datasetId: string,
  file: File,
  pendingKey: string,
  pending: PendingUpload,
): Promise<{ sessionId: string; partSize: number; completed: CompletedPart[]; remaining: RemainingPart[] }> {
  const resume = await api.GET("/api/v1/upload-sessions/{session_id}/resume", {
    params: { path: { session_id: pending.sessionId } },
  });
  if (resume.error) {
    clearPending(pendingKey);
    const fresh = await startSession(datasetId, file);
    return { ...fresh, completed: [] };
  }
  return {
    sessionId: resume.data.session_id,
    partSize: resume.data.part_size,
    completed: resume.data.uploaded_parts,
    remaining: resume.data.part_urls,
  };
}

export async function uploadDatasetFile(
  datasetId: string,
  file: File,
  onProgress: (fraction: number) => void,
): Promise<string> {
  const pendingKey = fingerprint(datasetId, file);
  const pending = loadPending(pendingKey);

  const { sessionId, partSize, completed, remaining } = pending
    ? await resumeOrStart(datasetId, file, pendingKey, pending)
    : { ...(await startSession(datasetId, file)), completed: [] as CompletedPart[] };

  savePending(pendingKey, { sessionId, partSize });

  const parts = [...completed];
  const totalParts = parts.length + remaining.length;
  onProgress(totalParts === 0 ? 1 : parts.length / totalParts);

  for (const { part_number, url } of remaining) {
    const chunk = file.slice(
      (part_number - 1) * partSize,
      Math.min(part_number * partSize, file.size),
    );
    const etag = await putPartWithRetry(url, chunk, part_number);
    parts.push({ part_number, etag });
    onProgress(parts.length / totalParts);
  }

  parts.sort((a, b) => a.part_number - b.part_number);
  const done = await api.POST("/api/v1/upload-sessions/{session_id}/complete", {
    params: { path: { session_id: sessionId } },
    body: { parts },
  });
  if (done.error) throw done.error;
  clearPending(pendingKey);
  return done.data.id;
}

/** The file picker's `accept` list. Must match datasets/service.py's
 * ALLOWED_EXTENSIONS, which is derived from what ingest can read: tables,
 * text, zips, and single images, audio clips and videos (R4.2). */
export const DATASET_EXTENSIONS = [
  ".csv", ".json", ".jsonl", ".zip", ".txt", ".md",
  ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif",
  ".wav", ".mp3", ".flac",
  ".mp4", ".m4v", ".mov", ".webm", ".mkv",
] as const;
export const DATASET_FILE_ACCEPT = DATASET_EXTENSIONS.join(",");

/** webkitdirectory isn't in the DOM lib types yet — read it loosely. */
type FileWithRelativePath = File & { webkitRelativePath?: string };

/**
 * Folder upload (FR-3.1): zips the selected files client-side — stripping
 * the picked folder's own name so each entry is "<class>/<file>", matching
 * datasets/ingest.py's folder-per-class zip convention exactly — then
 * reuses the ordinary file upload path. No server changes needed: ingest
 * parses this exact zip shape for image, audio and video folders alike.
 */
export async function uploadDatasetFolder(
  datasetId: string,
  files: FileList | File[],
  zipName: string,
  onProgress: (fraction: number) => void,
): Promise<string> {
  const list = Array.from(files).filter((f) => {
    const name = f.name.split("/").pop() ?? f.name;
    return name && !name.startsWith(".");
  });
  if (list.length === 0) throw new Error("The selected folder has no files.");

  const entries: Record<string, Uint8Array> = {};
  for (const file of list) {
    const relPath = (file as FileWithRelativePath).webkitRelativePath || file.name;
    const segments = relPath.split("/");
    const withoutRoot = segments.length > 1 ? segments.slice(1).join("/") : segments[0];
    entries[withoutRoot] = new Uint8Array(await file.arrayBuffer());
  }

  const zipped = zipSync(entries, { level: 6 });
  const blob = new Blob([zipped], { type: "application/zip" });
  const name = zipName.toLowerCase().endsWith(".zip") ? zipName : `${zipName}.zip`;
  const zipFile = new File([blob], name, { type: "application/zip" });
  return uploadDatasetFile(datasetId, zipFile, onProgress);
}
