"""
The child process of the unit_tests method. unit_tests.py copies this file into a fresh
temp directory and runs it there with `python -I`. The backend never imports it, so it
must only use the standard library.

It reads the nonce from stdin before the model's code runs, so the code cannot see it in
argv, the environment or the files. The result line carries the nonce; a line the model's
code prints itself is ignored because it lacks it. Prototype-level only: code that
inspects the harness's frames or memory (sys._getframe, gc) can still find the nonce.
"""

import json
import sys


def _main():
    nonce = sys.stdin.readline().strip()
    # Bound before the model's code runs, so patching json or sys later does not
    # change how the result is written.
    real_stdout, dumps = sys.stdout, json.dumps

    class _Discard:
        """Prints of the model's code go nowhere: only the result line reaches stdout."""
        def write(self, text):
            return len(text)
        def flush(self):
            pass

    def emit(payload):
        real_stdout.write("\n" + nonce + " " + dumps(payload) + "\n")
        real_stdout.flush()

    def describe(exc):
        # Clipped, so a huge exception message cannot push the result line past the
        # parent's output limit.
        try:
            text = str(exc)[:500]
        except BaseException:  # a broken __str__ of the model's own exception class
            text = "<unprintable>"
        return type(exc).__name__ + (": " + text if text else "")

    with open("answer.py", encoding="utf-8") as f:
        source = f.read()
    with open("tests.json", encoding="utf-8") as f:
        tests = json.load(f)

    # Not "__main__": a demo under `if __name__ == "__main__":` (often with input()) must not run.
    namespace = {"__name__": "answer"}
    sys.stdout = _Discard()
    try:
        exec(compile(source, "answer.py", "exec"), namespace)
    except BaseException as exc:  # also SystemExit / KeyboardInterrupt raised by the code
        sys.stdout = real_stdout
        emit({"load_error": describe(exc)})
        return

    results = []
    for test in tests:
        try:
            exec(compile(test, "test", "exec"), namespace)
            results.append({"ok": True})
        except BaseException as exc:
            results.append({"ok": False, "error": describe(exc)})
    sys.stdout = real_stdout
    emit({"results": results})

if __name__ == "__main__":
    _main()
