# Engineering Decisions

Each entry follows the required format: "I considered [X] but chose [Y] because [Z]."

1. I considered running reflection ("am I making progress?") as a separate dedicated
   LLM call after every tool call, but chose embedding `progress_assessment` as a field
   in the same structured JSON response that proposes the next action, because under a
   hard 10-call budget a separate reflection call would consume roughly half the entire
   call budget on bookkeeping rather than task progress, leaving too few calls for
   actual tool use on anything but the simplest tasks.

2. I considered trusting the model's self-reported `progress_assessment` as the only
   safeguard against loops, but chose adding a second, deterministic, zero-LLM-cost loop
   guard that blocks an identical (tool, input) pair from executing twice in a row,
   because a model can claim "progressing" while actually repeating itself (this is
   exactly what Task 3's adversarial test is designed to probe), and a guard that costs
   no LLM call is strictly cheaper insurance than hoping the self-report is honest.

3. I considered re-prompting the LLM immediately when its JSON output fails to parse
   (to "fix" the response), but chose feeding the parse error back as a regular
   observation and letting the *next* budgeted call correct course, because an automatic
   re-prompt would silently spend an LLM call outside the budget enforcer's visibility,
   which directly conflicts with the assignment's "real enforcement" requirement -- every
   call must go through `check_before_call()` / `record_call()`, no exceptions.

4. I considered hitting the live web in the automated test suite for realism, but chose
   a deterministic fake search backend (`tasks/fakes.py`) injected only for tests, because
   live search results are non-deterministic, rate-limited, and may be unreachable in a
   sandboxed grading/CI environment, which would make `test_results.md` unreproducible
   from one run to the next; the production `WebSearchTool` used by `src/cli.py` is
   completely unmodified and untested-around.

5. I considered using a heavier HTML parser (BeautifulSoup) for the web_search tool, but
   chose a small regex-based snippet extractor against DuckDuckGo's HTML endpoint,
   because the assignment's resource-constrained theme argues against adding a non-trivial
   dependency just to parse a handful of `<a class="result__snippet">` tags, and the
   regex approach fails closed (returns "No results found.") rather than crashing on
   unexpected markup.

6. I considered making `check_budget` a free action that doesn't cost an LLM call (e.g. a
   synchronous side-channel the agent could query without "spending" a turn), but chose
   making it a normal tool that still costs one of the 10 LLM calls like any other action,
   because giving budget-introspection a budget exemption would let an agent check its
   budget unboundedly many times for free, which is itself a resource-exhaustion loophole
   in a project whose entire point is closing those loopholes.

7. I considered defaulting the shipped Docker image to require a real Gemini or Ollama
   key/endpoint to do anything useful, but chose shipping a `MockLLMClient` with
   deterministic scripted scenarios as the default `CMD`, because "runs with a single
   command" should not silently mean "runs with a single command, provided you already
   have a paid API key or a local Ollama server" -- `docker build && docker run` now
   proves the entire system end-to-end with zero external dependencies, and switching to
   a real provider is a one-line command override documented in the README.

8. I considered hardcoding Gemini's per-token price directly in the cost formula, but
   chose reading it from `GEMINI_INPUT_PRICE_PER_1K` / `GEMINI_OUTPUT_PRICE_PER_1K`
   environment variables with a documented "verify before relying on this for billing"
   warning, because published LLM API pricing changes over time and a hardcoded constant
   would silently misreport real spend the moment it goes stale, whereas an env var can be
   corrected without touching code.
