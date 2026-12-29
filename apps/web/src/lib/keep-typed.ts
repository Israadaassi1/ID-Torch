/** A form `ref`: React resets a form after running its `action` (here, the
 * replay of a submit made before hydration), which would empty the fields after
 * a failed sign-in. Native listener: React ignores its own events while it
 * resets, so `onReset` never hears it. */
export function keepTyped(form: HTMLFormElement | null) {
  const stop = (e: Event) => e.preventDefault();
  form?.addEventListener("reset", stop);
  return () => form?.removeEventListener("reset", stop);
}
