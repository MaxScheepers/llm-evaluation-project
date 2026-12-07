import { promptQuestion } from "@/lib/prompt";
import { Block, TEXT_BLOCK } from "@/components/ui";

/**
 * A prompt with its shared preamble (rules, price list) collapsed, so that the part that
 * differs between tasks comes first. Without a preamble the prompt is shown as it is.
 */
export default function PromptBlock({ prompt, preamble }: { prompt: string; preamble: string }) {
  const question = promptQuestion(prompt, preamble);
  if (question === prompt) {
    return (
      <Block label="Prompt">
        <pre className={TEXT_BLOCK}>{prompt}</pre>
      </Block>
    );
  }
  return (
    <Block label="Prompt">
      <details className="mb-2">
        <summary className="cursor-pointer text-xs text-gray-500">
          Instructions shared by the tasks of this category ({preamble.length.toLocaleString("en")} characters)
        </summary>
        <pre className={`${TEXT_BLOCK} mt-1`}>{preamble.trimEnd()}</pre>
      </details>
      <pre className={TEXT_BLOCK}>{question}</pre>
    </Block>
  );
}
