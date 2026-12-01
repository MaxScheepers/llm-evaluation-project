import { UnitTestCase } from "@/lib/api";

/**
 * "4/5 tests" for the unit test results of one or more answers. Renders nothing when
 * there are none (not a code task, no valid answer, or a result without stored test
 * details).
 */
export default function TestCount({ results }: { results: { unit_tests: UnitTestCase[] | null }[] }) {
  const cases = results.flatMap((r) => r.unit_tests ?? []);
  if (cases.length === 0) return null;
  const passed = cases.filter((c) => c.passed).length;
  return (
    <span
      className={`block whitespace-nowrap text-xs font-normal ${passed === cases.length ? "text-emerald-400" : "text-amber-400"}`}
      title="Unit tests passed"
    >
      {passed}/{cases.length} tests
    </span>
  );
}
