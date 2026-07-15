"use client";

import { api } from "@/lib/api/client";

/**
 * Chunked dataset upload (FR-3.1): start a session, PUT each part
 * directly to storage via its presigned URL, then complete with ETags.
 */
export async function uploadDatasetFile(
  datasetId: string,
  file: File,
  onProgress: (fraction: number) => void,
): Promise<string> {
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

  const parts: { part_number: number; etag: string }[] = [];
  for (let i = 0; i < part_urls.length; i++) {
    const chunk = file.slice(i * part_size, Math.min((i + 1) * part_size, file.size));
    const res = await fetch(part_urls[i], { method: "PUT", body: chunk });
    if (!res.ok) throw new Error(`Part ${i + 1} upload failed (${res.status})`);
    const etag = res.headers.get("etag");
    if (!etag) throw new Error("Storage did not return an ETag for a part.");
    parts.push({ part_number: i + 1, etag });
    onProgress((i + 1) / part_urls.length);
  }

  const done = await api.POST("/api/v1/upload-sessions/{session_id}/complete", {
    params: { path: { session_id } },
    body: { parts },
  });
  if (done.error) throw done.error;
  return done.data.id;
}
