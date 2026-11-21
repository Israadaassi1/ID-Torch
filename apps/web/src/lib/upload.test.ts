import { unzipSync } from "fflate";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("@/lib/api/client", () => ({ api: { POST: vi.fn(), GET: vi.fn() } }));

import { api } from "@/lib/api/client";
import { uploadDatasetFile, uploadDatasetFolder } from "@/lib/upload";

const POST = api.POST as unknown as ReturnType<typeof vi.fn>;
const GET = api.GET as unknown as ReturnType<typeof vi.fn>;

/** Minimal File double — only the fields uploadDatasetFile touches. */
function fakeFile(size: number, name = "data.csv", type = "text/csv", lastModified = 1): File {
  return {
    name,
    type,
    size,
    lastModified,
    slice: (start: number, end: number) => ({ start, end }),
  } as unknown as File;
}

/** In-memory localStorage stand-in — the vitest environment is "node", which
 * has no real localStorage; resume persistence needs one to exercise. */
function fakeLocalStorage(): Storage {
  const store = new Map<string, string>();
  return {
    getItem: (k: string) => store.get(k) ?? null,
    setItem: (k: string, v: string) => store.set(k, v),
    removeItem: (k: string) => store.delete(k),
    clear: () => store.clear(),
    key: () => null,
    get length() {
      return store.size;
    },
  } as unknown as Storage;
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

beforeEach(() => {
  POST.mockReset();
  GET.mockReset();
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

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

  it("retries a failed part and succeeds once a later attempt gets through", async () => {
    mockSession(["u1"], 100);
    let calls = 0;
    const fetchMock = vi.fn(async () => {
      calls += 1;
      return calls < 3 ? putResponse(null) : putResponse('"etag-ok"');
    });
    vi.stubGlobal("fetch", fetchMock);
    vi.useFakeTimers();

    const promise = uploadDatasetFile("ds_1", fakeFile(50), () => {});
    await vi.runAllTimersAsync();
    const id = await promise;

    expect(id).toBe("dsv_final");
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });

  it("throws after exhausting retries when a part PUT keeps failing", async () => {
    mockSession(["u1"], 100);
    const fetchMock = vi.fn(async () => putResponse('"e"', false, 503));
    vi.stubGlobal("fetch", fetchMock);
    vi.useFakeTimers();

    const promise = uploadDatasetFile("ds_1", fakeFile(50), () => {});
    const expectation = expect(promise).rejects.toThrow(/Part 1 upload failed/);
    await vi.runAllTimersAsync();
    await expectation;
    expect(fetchMock).toHaveBeenCalledTimes(3); // PART_RETRY_ATTEMPTS
  });

  it("throws when storage returns no ETag (the bucket-CORS failure mode)", async () => {
    mockSession(["u1"], 100);
    vi.stubGlobal("fetch", vi.fn(async () => putResponse(null)));
    vi.useFakeTimers();

    const promise = uploadDatasetFile("ds_1", fakeFile(50), () => {});
    const expectation = expect(promise).rejects.toThrow(/ETag/);
    await vi.runAllTimersAsync();
    await expectation;
  });

  it("persists progress to localStorage and resumes a lost upload, skipping done parts", async () => {
    vi.stubGlobal("localStorage", fakeLocalStorage());
    // Only the start-session call happens on this attempt — it fails before
    // ever reaching .../complete, so no completion response is queued here.
    POST.mockResolvedValueOnce({
      data: { session_id: "sess_1", part_size: 100, part_urls: ["u1", "u2"] },
    });
    vi.stubGlobal(
      "fetch",
      vi.fn(() => Promise.resolve(putResponse('"etag-1"'))),
    );

    // First attempt: part 1 succeeds, then the connection drops before part 2.
    let putCount = 0;
    (global.fetch as unknown as ReturnType<typeof vi.fn>).mockImplementation(() => {
      putCount += 1;
      if (putCount === 1) return Promise.resolve(putResponse('"etag-1"'));
      return Promise.reject(new Error("network drop"));
    });
    vi.useFakeTimers();
    const firstAttempt = uploadDatasetFile("ds_1", fakeFile(250, "f.csv", "text/csv", 42), () => {});
    const firstExpectation = expect(firstAttempt).rejects.toThrow(/network drop/);
    await vi.runAllTimersAsync();
    await firstExpectation;
    vi.useRealTimers();

    // The page reloads; the same file is picked again. Resume should report
    // part 1 already done and only presign part 2.
    GET.mockResolvedValueOnce({
      data: {
        session_id: "sess_1",
        part_size: 100,
        total_bytes: 250,
        uploaded_parts: [{ part_number: 1, etag: '"etag-1"' }],
        part_urls: [{ part_number: 2, url: "u2-fresh" }],
      },
    });
    POST.mockResolvedValueOnce({ data: { id: "dsv_resumed" } }); // complete

    // A fresh mock for this phase, so its call count only reflects the
    // resumed attempt's own PUTs, not phase 1's.
    const resumeFetch = vi.fn(() => Promise.resolve(putResponse('"etag-2"')));
    vi.stubGlobal("fetch", resumeFetch);
    const progress: number[] = [];
    const id = await uploadDatasetFile(
      "ds_1",
      fakeFile(250, "f.csv", "text/csv", 42),
      (f) => progress.push(f),
    );

    expect(id).toBe("dsv_resumed");
    expect(GET).toHaveBeenCalledWith(
      "/api/v1/upload-sessions/{session_id}/resume",
      expect.objectContaining({ params: { path: { session_id: "sess_1" } } }),
    );
    // Only the missing part (2) was PUT on the resumed attempt.
    expect(resumeFetch).toHaveBeenCalledTimes(1);
    const complete = POST.mock.calls.at(-1);
    expect(complete?.[1].body.parts).toEqual([
      { part_number: 1, etag: '"etag-1"' },
      { part_number: 2, etag: '"etag-2"' },
    ]);
  });

  it("falls back to a brand-new session when resume reports the old one is gone", async () => {
    vi.stubGlobal("localStorage", fakeLocalStorage());

    // Phase 1: starts a session, then every part PUT fails — a genuine
    // terminal failure (not a recoverable retry) that still leaves a
    // pending session recorded via savePending before the loop throws.
    POST.mockResolvedValueOnce({
      data: { session_id: "sess_1", part_size: 100, part_urls: ["u1"] },
    });
    vi.stubGlobal("fetch", vi.fn(() => Promise.reject(new Error("drop"))));
    vi.useFakeTimers();
    const first = uploadDatasetFile("ds_1", fakeFile(50, "g.csv", "text/csv", 7), () => {});
    const firstExpectation = expect(first).rejects.toThrow(/drop/);
    await vi.runAllTimersAsync();
    await firstExpectation;
    vi.useRealTimers();

    // Phase 2: resume reports the session is gone (expired/aborted) —
    // start fresh and succeed.
    GET.mockResolvedValueOnce({ error: { detail: "expired" } });
    POST.mockResolvedValueOnce({
      data: { session_id: "sess_2", part_size: 100, part_urls: ["u1-new"] },
    });
    POST.mockResolvedValueOnce({ data: { id: "dsv_fresh" } }); // complete
    vi.stubGlobal("fetch", vi.fn(() => Promise.resolve(putResponse('"etag-fresh"'))));

    const id = await uploadDatasetFile("ds_1", fakeFile(50, "g.csv", "text/csv", 7), () => {});
    expect(id).toBe("dsv_fresh");
    expect(GET).toHaveBeenCalledTimes(1);
    // start (phase 1) + start (phase 2 fresh) + complete (phase 2) = 3.
    expect(POST).toHaveBeenCalledTimes(3);
  });
});

describe("uploadDatasetFolder", () => {
  function fakeFileWithPath(relPath: string, contents: string): File {
    const blob = new Blob([contents]);
    const name = relPath.split("/").pop() ?? relPath;
    const file = new File([blob], name, { type: "text/plain" });
    Object.defineProperty(file, "webkitRelativePath", { value: relPath });
    return file;
  }

  it("zips folder contents stripping the root folder, matching the class-per-folder convention", async () => {
    mockSession(["u1"], 10 * 1024 * 1024); // one part is enough for this tiny zip
    vi.stubGlobal("localStorage", fakeLocalStorage());

    let capturedBody: Blob | undefined;
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init?: RequestInit) => {
        capturedBody = init?.body as Blob;
        return putResponse('"etag-zip"');
      }),
    );

    const files = [
      fakeFileWithPath("mydata/cats/a.png", "cat-a"),
      fakeFileWithPath("mydata/dogs/b.png", "dog-b"),
      fakeFileWithPath("mydata/.DS_Store", "junk"),
    ];

    const id = await uploadDatasetFolder("ds_1", files, "mydata", () => {});
    expect(id).toBe("dsv_final");

    // The session was started for a .zip file.
    const startCall = POST.mock.calls[0];
    expect(startCall[1].body.filename).toBe("mydata.zip");
    expect(startCall[1].body.content_type).toBe("application/zip");

    expect(capturedBody).toBeInstanceOf(Blob);
    const bytes = new Uint8Array(await capturedBody!.arrayBuffer());
    const unzipped = unzipSync(bytes);
    const names = Object.keys(unzipped).sort();
    // The root "mydata/" segment is stripped; the dotfile is excluded.
    expect(names).toEqual(["cats/a.png", "dogs/b.png"]);
    expect(new TextDecoder().decode(unzipped["cats/a.png"])).toBe("cat-a");
  });

  it("rejects an empty folder selection", async () => {
    await expect(uploadDatasetFolder("ds_1", [], "empty", () => {})).rejects.toThrow(
      /no files/,
    );
  });
});
