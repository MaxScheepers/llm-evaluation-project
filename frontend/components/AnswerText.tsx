"use client";

import { Fragment, ReactNode, useState } from "react";
import { TEXT_BLOCK } from "@/components/ui";

/** **bold** and `code` within one line; everything else stays as written. */
function inline(line: string): ReactNode[] {
  return line.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return <strong key={i} className="font-semibold text-gray-100">{part.slice(2, -2)}</strong>;
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return <code key={i} className="rounded bg-gray-800 px-1">{part.slice(1, -1)}</code>;
    }
    return <Fragment key={i}>{part}</Fragment>;
  });
}

/**
 * A model answer with light Markdown: bold, inline code and headings (shown bold, without
 * the #). Lists, line breaks and all other text stay exactly as the model wrote them. The
 * raw text is one click away, because format rules are scored on it.
 */
export default function AnswerText({ text }: { text: string }) {
  const [raw, setRaw] = useState(false);
  const hasMarkdown = /\*\*[^*]+\*\*|`[^`]+`|^#{1,6} /m.test(text);
  return (
    <div>
      {hasMarkdown && (
        <button
          type="button"
          onClick={() => setRaw((r) => !r)}
          className="mb-1 text-xs text-gray-500 hover:text-gray-300"
        >
          {raw ? "Show formatted" : "Show raw text"}
        </button>
      )}
      {raw || !hasMarkdown ? (
        <pre className={TEXT_BLOCK}>{text}</pre>
      ) : (
        <pre className={TEXT_BLOCK}>
          {text.split("\n").map((line, i) => {
            const heading = /^#{1,6} (.*)$/.exec(line);
            return (
              <Fragment key={i}>
                {i > 0 && "\n"}
                {heading ? <strong className="font-semibold text-gray-100">{inline(heading[1])}</strong> : inline(line)}
              </Fragment>
            );
          })}
        </pre>
      )}
    </div>
  );
}
