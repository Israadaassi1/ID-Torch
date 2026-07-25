import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/api/client", () => ({ api: { POST: vi.fn() } }));

import { api } from "@/lib/api/client";
import { uploadDatasetFile } from "@/lib/upload";

const POST = api.POST as unknown as ReturnType<typeof vi.fn>;

/** Minimal File double — only the fields uploadDatasetFile touches. */
function fakeFile(size: number, name = "data.csv", type = "text/csv"): File {
  return {
    name,
    type,
    size,
    slice: (start: number, end: number) => ({ start, end }),
  } as unknown as File;
}

/** fetch Response double with a controllable ETag header. */
function putResponse(etag: string | null, ok = true, status = 200) {
  return {
    ok,
    status,
    headers: { get: (h: string) => (h.toLowerCase() === "etag" ? etag : null) },
  };
}

function mockSession(part_urls: string[], part_size: number) {
  // Call 1: start the upload session. Call 2: complete it.
  POST.mockResolvedValueOnce({ data: { session_id: "sess_1", part_size, part_urls } });
  POST.mockResolvedValueOnce({ data: { id: "dsv_final" } });
}

beforeEach(() => POST.mockReset());
afterEach(() => vi.unstubAllGlobals());

describe("uploadDatasetFile", () => {
  it("uploads every part and completes with the collected ETags", async () => {
    mockSession(["u1", "u2", "u3"], 100);
    const fetchMock = vi.fn<
      (url: string, init?: RequestInit) => Promise<ReturnType<typeof putResponse>>
    >(() => Promise.resolve(putResponse('"etag-x"')));
    vi.stubGlobal("fetch", fetchMock);
    const progress: number[] = [];

    const id = await uploadDatasetFile("ds_1", fakeFile(250), (f) => progress.push(f));

    expect(id).toBe("dsv_final");
    expect(fetchMock).toHaveBeenCalledTimes(3);
    expect(fetchMock.mock.calls[0][1]).toMatchObject({ method: "PUT" });

    // The completion call (2nd POST) carries one part per URL, in order, with its ETag.
    const complete = POST.mock.calls[1];
    expect(complete[1].body.parts).toEqual([
      { part_number: 1, etag: '"etag-x"' },
      { part_number: 2, etag: '"etag-x"' },
      { part_number: 3, etag: '"etag-x"' },
    ]);
    expect(progress.at(-1)).toBeCloseTo(1);
  });

  it("throws when storage returns no ETag (the bucket-CORS failure mode)", async () => {
    mockSession(["u1"], 100);
    vi.stubGlobal("fetch", vi.fn(async () => putResponse(null)));
    await expect(uploadDatasetFile("ds_1", fakeFile(50), () => {})).rejects.toThrow(
      /ETag/,
    );
  });

  it("throws when a part PUT fails", async () => {
    mockSession(["u1"], 100);
    vi.stubGlobal("fetch", vi.fn(async () => putResponse('"e"', false, 503)));
    await expect(uploadDatasetFile("ds_1", fakeFile(50), () => {})).rejects.toThrow(
      /Part 1 upload failed/,
    );
  });
});
