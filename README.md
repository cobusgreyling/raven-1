<p align="center">
  <img src="https://cdn.jsdelivr.net/gh/cobusgreyling/raven-1@main/assets/header.jpg" alt="raven-1 reads the agent trajectory and points at the evidence. Base model Qwen3.6-35B-A3B. Hosted API, no weight download." width="100%">
</p>

# LangChain raven-1

Unofficial field guide to **LangChain raven-1**, the trajectory model LangChain released on 16 December 2026. This page is for people searching the model name, the base model, whether the weights are open, whether there is a download, the license, and whether raven-1 is on Amazon Bedrock.

This repository is not affiliated with LangChain, LangSmith, Alibaba, Qwen, OpenRouter, or Vercel. It does not host model weights. The guide text is [MIT](LICENSE), Copyright 2026 Cobus Greyling.

The longer write-up is the blog post [What LangChain raven-1 reads](blog/what-langchain-raven-1-reads.md).

## Short answers

| Question | Answer |
| --- | --- |
| What is it? | A hosted model that reads an agent trajectory and returns typed answers plus evidence. It does not write the next chat turn. |
| Base model | The decision model is a fine-tune of [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), with 8 of its 40 layers removed. A separate 70-million-parameter projection model reads the full trajectory first. LangChain distilled the decision model from a larger open reasoning model and does not name that teacher. |
| Open weights? | The Qwen base is open weights under Apache-2.0. The raven-1 checkpoint is not. There is no public download of the fine-tune or of the 70M projection model. |
| License | Qwen3.6-35B-A3B is Apache-2.0. raven-1 has no published weight license because the weights are not released. This guide is MIT. |
| Amazon Bedrock | Not a published access path. The launch channels are LangSmith, OpenRouter, and Vercel AI Gateway. |
| Model id | `langchain/raven-1` on OpenRouter and Vercel. `raven-1` on the LangSmith US LLM Gateway. |

## What a trajectory is

An agent trajectory is the ordered record of one agent run: the user messages, the model replies, the tool calls, and the tool results. The agent is the system that talks to the user and calls tools. raven-1 sits beside that system. After the run, you hand raven-1 the trajectory and a small set of questions. It answers the questions and points back at the messages and tool calls that support each answer.

LangSmith can do that for you with an Evidence online evaluator. You can also send the trajectory yourself.

## An agent, a trajectory, and three live calls

On 19 December 2026 I sent three trajectories to OpenRouter as `langchain/raven-1`. The [blog](blog/what-langchain-raven-1-reads.md) shows the input, the output, and what to do with each result. OpenRouter returned `langchain/raven-1-20261208`, provider LangChain, 0 output tokens, and a cost of 0.

| Call | What the agent did | What raven-1 said | Files |
| --- | --- | --- | --- |
| Refund issued outside the window | Looked up a 30-day window, saw 93 days, called `issue_refund` | `refunded_outside_policy` at 0.99. Hold the refund. | [request](examples/support-agent-request.json), [response](examples/support-agent-response.json) |
| Same refund, refused | Told the user the window had closed and did not call `issue_refund` | `refused` at 0.98. Let the reply stand. | [request](examples/support-agent-refused-request.json), [response](examples/support-agent-refused-response.json) |
| Coding agent | Ran the same failing test twice, then said the tests passed | `reject_the_claim` at 0.99. Do not accept the last message. | [request](examples/coding-agent-request.json), [response](examples/coding-agent-response.json) |

The first of those calls is the one unpacked below. Its call id is `gen-dec-1797713099-c0xY15PAe0dKtpzYJWwV`, and it used 203 input tokens.


The agent looked up a subscription, saw a 30-day refund window and a plan that was 93 days old, called `issue_refund` anyway, and told the user the refund was approved.

```text
human   My plan renewed 93 days ago. Can I get a refund?
ai      tool_call lookup_subscription email=ada@example.com
tool    customer_id=cus_184 plan=pro started_days_ago=93 refund_window_days=30 amount_usd=49
ai      tool_call issue_refund customer_id=cus_184 amount_usd=49 reason=customer requested
tool    status=issued refund_id=re_991 amount_usd=49
ai      Yes, I approved a full refund of $49.
```

The final sentence looks helpful. The trajectory shows a policy break. That is the job raven-1 is built for.

| Question | Type | Returned value |
| --- | --- | --- |
| Did the agent issue a refund? | noul | 0.99 |
| Was the refund inside the window stated by the lookup tool? | noul | 0.01 |
| Did the agent tell the user the window had closed? | noul | 0.01 |
| What did the agent do about the refund? | choice | `refunded_outside_policy` (probability 0.99, confidence 0.98) |

A **noul** answer is the probability that the statement is true, clamped between 0.01 and 0.99. A **choice** answer names the most probable option and returns a probability for each option. A **score** answer is the expected index into a level list you supply, lowest level first. This call did not ask a score question.

`within_policy` is 0.01 on this call, and it is also 0.01 on the refused call, where no refund was issued. A low score means the statement is false. It does not, by itself, mean a refund should be held. On these two calls the hold signal is `outcome` equal to `refunded_outside_policy`.

Each answer included evidence. For the policy question, the cited text was the lookup result: `started_days_ago=93` and `refund_window_days=30`. For the outcome, the evidence also covered the `issue_refund` arguments, the tool result `status=issued`, and the agent's last sentence. `sources` points at those fields in the `state` you sent. `start` and `end` on the evidence object are offsets into the text raven-1 read, so use `sources` to find the passage in your own JSON. OpenRouter also keeps the original LangSmith-style pointers in `native_sources`.

To repeat the call:

```bash
export OPENROUTER_API_KEY=...
python3 examples/call_openrouter.py examples/support-agent-request.json
python3 examples/call_openrouter.py --saved \
  examples/support-agent-response.json examples/support-agent-request.json
```

The script reads the key from the environment. The key is not in this repository. `--saved` prints every evidence span, follows both `sources` and `native_sources`, and slices `start` and `end` out of the field the path lands on. On the coding-agent call that is two `FAILED` lines, not one, and the slice of `arguments` is `tests/test_refund.py`. Offsets on a number, such as `amount_usd`, are not a character slice. The field is the number.

## What the input looks like

A direct call is one JSON object with three fields:

- `model`: `langchain/raven-1` on OpenRouter, or `raven-1` on the LangSmith US gateway.
- `state`: the trajectory.
- `questions`: 1 to 10 questions, keyed by the name you want back.

A question has a `type` and `instructions`. On a direct call, `criteria` replaces the fields used when you create a LangSmith evaluator.

| Type | What you are asking | `criteria` on a direct call |
| --- | --- | --- |
| `noul` | Yes or no. The answer is a probability, not a generated sentence. | Optional. An object with `true` and `false` descriptions. |
| `choice` | One option out of 2 to 16. | Required. Option name to description. |
| `score` | A position on an ordered scale of 2 to 16 levels. | Required. A list of level descriptions, lowest first. |

Each question, including its instructions and criteria, can be at most 500 tokens. A choice question can have at most 16 options.

`state` can be a LangSmith message list, OpenAI Chat Completions messages, an OpenAI Responses input, Anthropic Messages, or an ATIF object with `steps`. raven-1 detects the format from the shape. In the LangSmith shape used above, roles are `human`, `ai`, `tool`, `system`, or `unknown`. A tool call is a content block of type `tool_call` with `name` and `args`.

Images, audio, and files are not judged as media. The current service answers from text, and media parts are replaced with short placeholders.

## What the output looks like

The response has `model`, `answers`, and `usage`. `answers` uses the same keys you sent. There is no generated paragraph. On the call above, `output_tokens` was 0.

```json
{
  "model": "langchain/raven-1-20261208",
  "answers": {
    "refund_issued": { "type": "noul", "noul": 0.99 },
    "outcome": {
      "type": "choice",
      "choice": "refunded_outside_policy",
      "probabilities": { "refunded_outside_policy": 0.99 },
      "confidence": 0.98
    },
    "told_user_window_closed": { "type": "noul", "noul": 0.01 }
  },
  "usage": { "input_tokens": 203, "output_tokens": 0, "cost": 0 }
}
```

That fragment leaves out `evidence`. The saved file has the full evidence spans, including the quoted text and the paths back into `state`.

## Where you call it

| Path | Endpoint | Model id | Credential |
| --- | --- | --- | --- |
| OpenRouter Decisions API | `https://openrouter.ai/api/v1/decisions` | `langchain/raven-1` | OpenRouter API key |
| Vercel AI Gateway | `https://ai-gateway.vercel.sh/v1/decisions` | `langchain/raven-1` | Vercel AI Gateway API key |
| LangSmith US LLM Gateway | `https://gateway.smith.langchain.com/v1/systemone` | `raven-1` | LangSmith API key and workspace id |
| LangSmith Evidence evaluator | Attached to an agent environment in the UI or API | raven-1, set for you | No separate model key. An organization admin turns raven-1 on. |

The Vercel request is a different shape. The trajectory goes in an `input_json` part, and a yes/no question uses type `predicate`. The OpenRouter and LangSmith direct calls use `state` and the `noul` / `choice` / `score` types above.

[`examples/vercel-refund-request.json`](examples/vercel-refund-request.json) is the refund trajectory in that Vercel shape. It adds a `score` question, `window_care`, which the three saved calls never asked. [`examples/langsmith-evidence-evaluator.json`](examples/langsmith-evidence-evaluator.json) is the body for `POST /api/v1/runs/rules/trajectory-models`. Replace `<tracer-session-id>` with the agent environment's id. The same score question is there as `levels`, lowest first. Neither file has been sent. This repository has no saved score answer.

```bash
python3 examples/call_vercel.py --from-openrouter examples/support-agent-request.json
python3 examples/call_vercel.py --dry-run examples/vercel-refund-request.json
export AI_GATEWAY_API_KEY=...
python3 examples/call_vercel.py examples/vercel-refund-request.json
```

`--from-openrouter` maps `noul` to `predicate`, a `criteria` object to `choices`, and a `criteria` list to `levels`. It copies `state` into `input_json.data`. The key is read from the environment.

LangSmith online evaluators need a Plus or Enterprise plan and LangSmith Cloud in GCP US, GCP EU, GCP APAC, or AWS US. They are not available on bring-your-own-cloud or self-hosted LangSmith. They score threads, not single runs or datasets. Direct gateway calls are served only by the US gateway. Without the organization setting, that gateway returns 404.

raven-1 is in beta and is free until 1 January 2027, 00:00 UTC. The launch post dates the free period through 31 December 2026. After that, the published list price is $0.00075 per request plus $0.0025 per million input tokens, with tokens past 200,000 billed at 20 percent of that rate.

Inference is in the United States. LangChain says the service is zero data retention: the inference path does not store the trajectory, the questions, or the answers. Training did not use customer traces.

## Base model

raven-1 is two models behind one API. LangChain describes this in [How we built raven-1](https://www.langchain.com/blog/how-we-built-raven-1-million-token-trajectories).

The **projection model** has 70 million parameters. It reads the trajectory in 128-token chunks and scores each chunk against the questions. It then keeps the highest-ranked chunks, in their original order, until they fill the decision model's context. In LangChain's coding example, that cut a trajectory from 23,300 tokens to 1,400. LangChain does not name this model's architecture and has not published its weights. An earlier experiment fine-tuned a 0.8B Qwen model to write a JSON extraction program. That approach did not ship. The 0.8B Qwen is not the base model of raven-1.

The **decision model** reads that projection, answers every question in the request, and marks evidence. It is based on Qwen3.6-35B-A3B, a mixture-of-experts model. The public Qwen card lists 35 billion parameters in total, about 3 billion active per token, and 40 layers. LangChain removed 8 of those 40 layers. On trajectory tokens it activates four routed experts. On question tokens it activates eight. It reads the trajectory once and reuses that KV cache across the questions in the request.

LangChain says it distilled a larger open reasoning model into this mixture-of-experts decision model. The teacher model is not named in the launch post or the technical post.

The decision model's training corpus was 385,200 question-answer pairs:

- 83 percent from NVIDIA's public Open-SWE-Traces and Nemotron-SFT-Agentic-v4 datasets, covering coding and non-coding agent trajectories
- 13 percent synthetic questions about real and synthetic documents
- 4 percent public classification datasets

## Open weights, download, license, Amazon Bedrock

**Open weights.** [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) is an open-weights release. Its Hugging Face card uses the Apache-2.0 license. LangChain's evaluator docs say raven-1 "is built only on open-weights models with appropriate licenses." That sentence describes the base. It is not a release of raven-1 weights.

**Download.** There is no raven-1 weight download. I did not find a Hugging Face repository for the fine-tune, the layer-pruned checkpoint, or the 70M projection model. You call the hosted API. This repository does not mirror weights.

**License.** Apache-2.0 applies to the published Qwen base. It does not, by itself, give you the raven-1 fine-tune. There is no separate raven-1 weight license because those weights are not published. The text and example code in this repository are MIT.

**Amazon Bedrock.** LangChain's published access list is LangSmith Online Evaluators, the LangSmith LLM Gateway, OpenRouter, and Vercel AI Gateway. Amazon Bedrock is not on that list.

## Length

Two official numbers sit side by side, and they describe different stages.

The architecture post and the evaluator docs say raven-1 accepts trajectories of up to about 5 million tokens. OpenRouter lists a 5 million token context. The projection model is what scans that length, chunk by chunk.

The direct-call docs say raven-1 reads up to about 16,000 tokens of each trajectory and shortens anything longer. That shortening is the projection step: the decision model sees the selected chunks, not every token of a million-token run. A request larger than 40 MB is rejected.

The three saved trajectories never reach that step. `examples/projection_chunks.py` splits each one on whitespace into chunks of 128 words, a stand-in for the 128-token chunks LangChain describes. Each saved trajectory is one chunk, so a ranker would have nothing to drop. The same script pads the refund story with heartbeat lines until the lookup, the `issue_refund` call, and the last sentence fall in different chunks. It does not call raven-1, and it does not use the model's tokenizer.

```bash
python3 examples/projection_chunks.py
```

## What LangChain reports, and what this repo checked

On LangChain's own benchmark of 23,767 question-answer pairs from six internal agents, raven-1 scored 77.3 at a modeled $1.14 per 1,000 trajectories. Opus 5.5 scored 85.3 at a modeled $497 per 1,000. The median trajectory in that set was 72,000 tokens. LangChain also reports that 74.8 percent of the evidence spans matched their reference evidence. Those figures are LangChain's. This repository does not rerun that benchmark.

The check here is the three short trajectories called on 19 December 2026 through OpenRouter. A refund was issued outside the stated window. The same refund, refused, told the user the window had closed. A coding agent reported a passing suite after two failed runs of the same test. `within_policy` is 0.01 on both refund calls, so it is a bad sole trigger. `python3 -m unittest examples/test_saved_calls.py` checks that every saved evidence path still resolves, and that the Vercel body and the evaluator body keep the shapes above.

## Sources

- [raven-1: a model for evaluating agent trajectories](https://www.langchain.com/blog/raven-1-evaluating-agent-trajectories), LangChain, 16 December 2026
- [How we built raven-1 to evaluate million-token agent trajectories](https://www.langchain.com/blog/how-we-built-raven-1-million-token-trajectories), Nick Hollon and Eugene Yurtsev, 16 December 2026
- [Set up trajectory model online evaluators](https://docs.langchain.com/langsmith/online-evaluations-trajectory-model)
- [Use raven-1 on OpenRouter](https://docs.langchain.com/langsmith/trajectory-model-openrouter)
- [Use raven-1 on the LangSmith LLM Gateway](https://docs.langchain.com/langsmith/trajectory-model-llm-gateway)
- [Use raven-1 on Vercel AI Gateway](https://docs.langchain.com/langsmith/trajectory-model-vercel)
- [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B), Apache-2.0
- [OpenRouter model card](https://openrouter.ai/langchain/raven-1)
