// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";

import { ErrorText } from "@/components/ui";

afterEach(cleanup);

describe("ErrorText", () => {
  it("announces itself as an alert so it's read without moving focus (NFR-5)", () => {
    render(<ErrorText>Name is required.</ErrorText>);
    const alert = screen.getByRole("alert");
    expect(alert.textContent).toBe("Name is required.");
  });

  it("renders nothing, and no alert role, when there is no error", () => {
    const { container } = render(<ErrorText>{null}</ErrorText>);
    expect(container.innerHTML).toBe("");
    expect(screen.queryByRole("alert")).toBeNull();
  });
});
