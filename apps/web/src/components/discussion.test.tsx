// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

const thread = vi.fn();
vi.mock("@/components/comments", () => ({
  CommentsThread: (props: unknown) => {
    thread(props);
    return <div data-testid="thread" />;
  },
}));

import { Discussion } from "@/components/discussion";

afterEach(() => {
  cleanup();
  thread.mockReset();
});

describe("Discussion", () => {
  it("stays collapsed, without mounting the thread, until opened", () => {
    render(<Discussion projectId="p1" targetType="run" targetId="r1" />);
    const toggle = screen.getByRole("button", { name: /discussion/i });
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByTestId("thread")).toBeNull();
    expect(thread).not.toHaveBeenCalled();
  });

  it("mounts the thread for the given target when opened, and unmounts when closed", () => {
    render(<Discussion projectId="p1" targetType="dataset" targetId="d9" />);
    const toggle = screen.getByRole("button", { name: /discussion/i });
    fireEvent.click(toggle);
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByTestId("thread")).toBeTruthy();
    expect(thread).toHaveBeenCalledWith({ projectId: "p1", targetType: "dataset", targetId: "d9" });
    fireEvent.click(toggle);
    expect(screen.queryByTestId("thread")).toBeNull();
  });
});
