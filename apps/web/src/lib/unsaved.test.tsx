// @vitest-environment jsdom
import { cleanup, createEvent, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { mayLeave, useUnsavedGuard } from "./unsaved";

const confirm = vi.fn();
const followed = vi.fn();

beforeEach(() => {
  window.confirm = confirm;
});
afterEach(() => {
  cleanup();
  confirm.mockReset();
  followed.mockReset();
});

function Page({ dirty, second = false }: { dirty: boolean; second?: boolean }) {
  useUnsavedGuard(dirty);
  useUnsavedGuard(second);
  // Stands in for Next's Link: navigates from its own click handler.
  const onClick = (e: React.MouseEvent) => {
    e.preventDefault();
    followed();
  };
  return (
    <>
      <a href="/elsewhere" onClick={onClick}>
        <span>Data</span>
      </a>
      <a href="?model=m2" onClick={onClick}>Other model</a>
      <a href="#main" onClick={onClick}>Skip</a>
      <a href="/docs" target="_blank" onClick={onClick}>New tab</a>
    </>
  );
}

it("asks before a link leaves unsaved edits, once, and stays on no", () => {
  render(<Page dirty second />);
  confirm.mockReturnValue(false);
  fireEvent.click(screen.getByText("Data"));
  fireEvent.click(screen.getByText("Other model"));
  expect(confirm).toHaveBeenCalledTimes(2);
  expect(followed).not.toHaveBeenCalled();
  confirm.mockReturnValue(true);
  fireEvent.click(screen.getByText("Data"));
  expect(confirm).toHaveBeenCalledTimes(3);
  expect(followed).toHaveBeenCalledTimes(1);
});

it("leaves alone what does not leave the page", () => {
  render(<Page dirty />);
  fireEvent.click(screen.getByText("Skip"));
  fireEvent.click(screen.getByText("New tab"));
  fireEvent.click(screen.getByText("Data"), { ctrlKey: true });
  expect(confirm).not.toHaveBeenCalled();
  expect(followed).toHaveBeenCalledTimes(3);
});

it("asks nothing once the edits are saved or their editor is gone", () => {
  const { rerender, unmount } = render(<Page dirty />);
  confirm.mockReturnValue(false);
  expect(mayLeave()).toBe(false);
  rerender(<Page dirty={false} />);
  expect(mayLeave()).toBe(true);
  fireEvent.click(screen.getByText("Data"));
  expect(followed).toHaveBeenCalledTimes(1);
  rerender(<Page dirty />);
  unmount();
  expect(mayLeave()).toBe(true);
  expect(confirm).toHaveBeenCalledTimes(1);
});

it("warns on reload only while there are edits", () => {
  const { rerender } = render(<Page dirty />);
  const reload = () => {
    const event = createEvent("beforeunload", window, { cancelable: true });
    fireEvent(window, event);
    return event.defaultPrevented;
  };
  expect(reload()).toBe(true);
  rerender(<Page dirty={false} />);
  expect(reload()).toBe(false);
});
