import { expect, test } from "@playwright/test";

/** The one flow nothing else in CI exercises end to end: a real browser
 * driving the real built app against the real API, Postgres, Redis and
 * MinIO (R1.7 — "no browser E2E" was an explicit, named gap). Every other
 * test in this repo either mocks the API (web unit tests) or skips the
 * browser (API integration tests), so this is deliberately the one place
 * that proves the two actually work together: register → land on the
 * authenticated app → create a project → see it persisted. */
test("register, create a project, and see it listed", async ({ page }) => {
  const email = `e2e-${Date.now()}-${Math.random().toString(36).slice(2, 8)}@example.com`;

  await page.goto("/register");
  await page.getByPlaceholder("Your name").fill("E2E Smoke");
  await page.getByPlaceholder("Email").fill(email);
  await page.getByPlaceholder("Password (10+ characters)").fill("s3cret-passw0rd!");
  await page.getByRole("button", { name: "Create account" }).click();

  await expect(page.getByRole("heading", { name: "Projects" })).toBeVisible();

  const projectName = `Smoke ${Date.now()}`;
  await page.getByRole("button", { name: "New project" }).click();
  await page.getByPlaceholder("Project name").fill(projectName);
  await page.getByRole("button", { name: "Create" }).click();

  await expect(page.getByRole("heading", { name: projectName })).toBeVisible();

  // Reload to prove the project is real, persisted state — not just
  // optimistic local UI — and the session survives a fresh page load.
  await page.reload();
  await expect(page.getByRole("heading", { name: projectName })).toBeVisible();
});
