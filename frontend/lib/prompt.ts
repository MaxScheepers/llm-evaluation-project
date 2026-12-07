/**
 * The tasks of a dataset can start with the same long instructions (rules, a price list).
 * Shown in every row, they hide what differs: the customer's question. These helpers
 * split that shared part off, so pages can show it once and collapsed.
 */

/** Shorter shared starts are not worth hiding. */
const MIN_PREAMBLE = 200;

/**
 * The start all prompts share, cut back to the last blank line so that no paragraph is
 * split. "" when there are fewer than two different prompts or the shared part is short.
 */
export function sharedPreamble(prompts: string[]): string {
  const distinct = Array.from(new Set(prompts));
  if (distinct.length < 2) return "";
  let end = distinct[0].length;
  for (const p of distinct.slice(1)) {
    let i = 0;
    while (i < end && i < p.length && p[i] === distinct[0][i]) i++;
    end = i;
  }
  // end - 2: the blank line itself must lie inside the shared part.
  const cut = distinct[0].lastIndexOf("\n\n", end - 2);
  return cut >= MIN_PREAMBLE ? distinct[0].slice(0, cut + 2) : "";
}

/** The part of a prompt after the shared preamble. */
export function promptQuestion(prompt: string, preamble: string): string {
  return preamble && prompt.startsWith(preamble) ? prompt.slice(preamble.length) : prompt;
}

/**
 * Shared preamble per category. A dataset's tasks share it; a category name used in two
 * datasets mixes their prompts and so gets a preamble only if both datasets share one.
 */
export function preamblesByCategory(items: { category: string; prompt: string }[]): Map<string, string> {
  const prompts = new Map<string, string[]>();
  for (const it of items) prompts.set(it.category, [...(prompts.get(it.category) ?? []), it.prompt]);
  return new Map(Array.from(prompts, ([category, ps]) => [category, sharedPreamble(ps)]));
}
