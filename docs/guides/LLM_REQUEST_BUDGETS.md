[English](LLM_REQUEST_BUDGETS.md) | [中文](LLM_REQUEST_BUDGETS_CN.md) | [日本語](LLM_REQUEST_BUDGETS_JA.md) | [Español](LLM_REQUEST_BUDGETS_ES.md)

# LLM request budgets

Turn on **Expert settings** in the Setup sidebar, then open **Limits & retries**. Each Local or Remote profile has three optional token limits:

| Setting | Blank behavior | Effect |
| --- | --- | --- |
| Total context budget (tokens) | Use detected loaded context, when available | Bounds the combined prompt, output, and safety reserve. A declaration cannot raise a smaller detected context. |
| Input ceiling (tokens) | Inherit **Global input ceiling (tokens)** from **Generation** | Bounds the estimated complete prompt, including instructions, cast, and surrounding text. |
| Output ceiling (tokens) | No profile cap: each task keeps its own retry ceiling | When set, bounds completion allowances and retry escalation, including reasoning where the provider counts it toward output. |

Values must be positive whole numbers. There is no universal upper cap or unlimited/bypass setting. Input and output ceilings are separate constraints, not evidence that their sum fits the loaded context. For example, an input ceiling and output ceiling of 4,096 each cannot both be consumed in a 4,096-token context.

If the loaded context is 8,192 and your declaration is 4,096, Alexandria uses 4,096. If the loaded context is 4,096 and your declaration is 8,192, Alexandria still uses 4,096. When the endpoint cannot expose its context, the declaration supplies the missing budget. Declare the context actually supported by your loaded model, rather than its advertised maximum.

Larger three-pass source/context targets require a detected or declared context. Without one, the start request explains which Setup field to set before reserving a background job. A managed LM Studio model that is not loaded yet counts as known, because the run loads it at its planned context first. Planning and actual HTTP/manual requests use the same limit resolver. Oversized prompts are refused; output budgets may be reduced to fit the remaining context. Existing source-fidelity checks, bounded retries and GPU admission remain active.

Token counts use the existing conservative character estimate, not a provider-specific tokenizer. Server-side context enforcement remains necessary. Declaring a smaller budget restricts requests; it does not release VRAM already allocated by the server or reload the model.

## Existing configurations

Nothing changes for an existing configuration until a profile limit is set. Baseline Response Tokens stays a starting budget, not a cap: truncation retries still escalate above it to each task's own ceiling (16384, or the baseline if higher, for three-pass; 32768 for review), so a reasoning model is not cut off at the baseline. Set a profile Output ceiling to cap a model; the combined context check still applies.

No new global input ceiling is imposed on existing configurations: its absent/blank value retains context-based checking. A blank profile input ceiling inherits the global one at run time without changing saved profile settings. Manual transport enforces the same declared limits before presenting a request for copying. Failover uses the secondary profile's limits rather than enlarging them to the primary model's budget.

## Truncation evidence

When a server cuts a prompt to fit a smaller real context, it answers from the rest and reports the smaller count in `usage.prompt_tokens`. Alexandria compares that report with a packed character estimate and prints a warning; call paths that persist attempt or cast provenance record the fact. The warning is advisory: it never retries, rejects or changes a budget.

A report triggers a warning below half the packed estimate. When packing leaves the character count unchanged, the cutoff is about one token per six characters sent. A Latin prompt can lose roughly a quarter of its text without warning. At 2.3 characters per token the cutoff is about 38% kept before packing. For dense scripts at 0.95–2.1 characters per token, it is about 16–36%. Actual cutoffs depend on the packed count and the provider's tokenizer. For example, the synthetic 12,000-character alternating rule and 30,000-character cast window warn below roughly 18% and 9% of their respective full reports. A faithful report can also warn when the text has more than about six packed characters per reported token.

The check needs `prompt_tokens`. A provider or gateway that reports only Anthropic `input_tokens`, or omits usage, gives no evidence. Cached tokens are added back only from the separate Anthropic `cache_read_input_tokens`; a gateway that includes that field inside `prompt_tokens` would double-count it, which can only hide a truncation.
