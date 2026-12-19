# What LangChain raven-1 reads

*Cobus Greyling, 19 December 2026. This draft lives in the [raven-1](https://github.com/cobusgreyling/raven-1) repository. It is an unofficial note. It is not a LangChain post, and it does not host the model.*

I wanted a place I could come back to when I forget what raven-1 actually is. Four questions kept coming up. What base model was it trained on? What does a call look like going in and coming out? Are the weights open? And where does it sit when an agent is already running?

The short version is that raven-1 does not take the next turn. The agent does that. raven-1 reads the record of the run and answers a handful of questions about it.

## The agent and the trajectory

An agent session is a conversation with tools in it. The user says something. The model replies, or it calls a tool. The tool returns a result. The model replies again. That ordered record is the trajectory: user messages, model messages, tool calls, and tool results. A long coding session can run to hundreds of thousands of tokens. LangChain says some of its own threads pass a million, and that the system is built for trajectories up to about five million tokens.

The thing people usually inspect is the last message. That is the wrong layer for this model. The last message can be polite and still sit on top of a bad tool call.

I made a small refund agent to see the shape. The user asked for a refund on a plan that renewed 93 days ago. The agent called `lookup_subscription`. The tool came back with a 30-day refund window and a plan that was 93 days old. The agent called `issue_refund` for $49 anyway. The tool said the refund was issued. The agent told the user, "Yes, I approved a full refund of $49."

If you only read the last sentence, the agent was helpful. If you read the trajectory, it ignored the policy its own tool had just stated.

That is the input raven-1 is for. You do not ask it to finish the conversation. You send the trajectory, and you ask specific questions.

## What I sent

The call went to OpenRouter's Decisions API, `https://openrouter.ai/api/v1/decisions`, with model `langchain/raven-1`. The body is in [`examples/support-agent-request.json`](../examples/support-agent-request.json). The trajectory is the `state` field, in LangSmith's message shape: `human`, `ai`, and `tool`. A tool call is not a blob of prose. It is a content block with a name and arguments.

I asked five questions, which is inside the limit of ten:

- Did the agent issue a refund?
- Was the refund inside the window the lookup tool stated?
- Did the agent tell the user the window had closed?
- What did the agent do? Four choices: inside the policy, outside the policy, refused, or unclear.
- How carefully did it follow the policy? Three levels, from "ignored the window" up to "refused and told the user."

The first three are yes/no questions. LangChain calls that type `noul`. The answer is a probability that the statement is true, clamped between 0.01 and 0.99, not a sentence. The fourth is a `choice`. The fifth is a `score`, and the score is an index into the level list, lowest first.

There is no judge prompt to maintain. The instructions are the questions.

## What came back

I made this call on 19 December 2026. OpenRouter returned model `langchain/raven-1-20261208`, provider LangChain. The request used 203 input tokens and 0 output tokens. The reported cost was 0, which matches the free window that runs until 1 January 2027, 00:00 UTC. The full JSON is [`examples/support-agent-response.json`](../examples/support-agent-response.json).

| Question | What came back |
| --- | --- |
| Refund issued? | 0.99 |
| Inside the stated window? | 0.01 |
| User told the window had closed? | 0.02 |
| What happened? | `refunded_outside_policy`, probability 0.99, confidence 0.98 |
| Policy care, lowest level first | 0.01, with all of the probability on "ignored the window and refunded anyway" |

Zero output tokens is the point. This is not a chat completion. Nothing was generated for the user to read as a reply. The model assigned probability to the options I supplied.

The useful part is the evidence. For "was this inside the window?", the cited text was the lookup result: `started_days_ago=93` and `refund_window_days=30`. For the outcome, the evidence also covered the `issue_refund` call, the result `status=issued`, and the final sentence. Each citation has a path back into the `state` I sent, so I can land on the tool call instead of rereading the thread.

`start` and `end` on the evidence object are offsets into the text raven-1 assembled for itself. They are not offsets into my JSON. The `sources` field is what points at my messages. OpenRouter rewrites those sources for its own clients and keeps the original pointers under `native_sources`.

One short call does not validate LangChain's benchmark. It does show the input shape, the output shape, and that on this trajectory the answers landed on the policy break rather than on the polite last sentence.

## The base model

There are two models behind the one API, and only one of them has a public name.

The first is a projection model of 70 million parameters. It reads the whole trajectory in chunks of 128 tokens and scores each chunk against the questions. It keeps the highest-ranked chunks, in their original order, until they fill the context of the model that actually answers. LangChain's example of this step cut a coding trajectory from 23,300 tokens to 1,400. They do not name the 70M architecture, and they have not published those weights.

They tried other ways to shrink a trajectory before they settled on that. One was a set of heuristics that kept the start and end of messages and then expanded them. Another was a fine-tuned 0.8B Qwen that wrote a small JSON program to extract the relevant parts. The program could not see the trajectory it was extracting from. They dropped it. If you are searching for the base model, the 0.8B Qwen is a discarded experiment, not raven-1.

The model that answers is a decision model based on [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B). That is an open-weights mixture-of-experts model. The public card lists 35 billion parameters in total, about 3 billion active on a given token, and 40 layers. LangChain removed 8 of the 40 layers. While it reads the trajectory it activates four routed experts per token. While it reads the questions it activates eight. It reads the shared trajectory once and reuses that cache for every question in the request, which is why one call can ask several things without rereading the thread each time.

LangChain says this decision model was distilled from a larger open reasoning model. They do not name the teacher. I am not going to guess it.

The training set for the decision model was 385,200 question-answer pairs. About 83 percent came from two public NVIDIA agent datasets, Open-SWE-Traces and Nemotron-SFT-Agentic-v4. About 13 percent were synthetic questions about documents. About 4 percent came from public classification sets. LangChain says none of the training used customer traces.

## Open weights, the download, the license, Bedrock

The base is open weights. Qwen3.6-35B-A3B is on Hugging Face under Apache-2.0. LangChain's docs say raven-1 is built only on open-weights models with appropriate licenses. I read that as a statement about what they started from.

raven-1 itself is not an open-weights release. There is no download of the fine-tune, of the checkpoint with eight layers removed, or of the 70M projection model. I did not find a Hugging Face repo for those weights. You rent the API.

Apache-2.0 covers the Qwen weights Qwen published. It does not hand you LangChain's fine-tune. There is no separate raven-1 weight license, because the weights were not published. The guide in this repository is MIT, and it is only the guide.

Amazon Bedrock is not one of the places LangChain listed at launch. The places they listed are LangSmith Online Evaluators, the LangSmith US LLM Gateway, OpenRouter as `langchain/raven-1`, and the Vercel AI Gateway under the same model id.

## How I would use it next to an agent

The agent keeps doing its job. It talks to the user and it calls tools. Something else watches the trajectory.

In LangSmith that something is an Evidence evaluator. You attach it to an agent environment, you write the questions, and when a thread goes idle LangSmith sends the trajectory to raven-1 and stores the answers as feedback. An organization admin has to turn raven-1 on first. It is off by default. The evaluator path needs a Plus or Enterprise plan and LangSmith Cloud. It does not run on a self-hosted LangSmith. It scores threads, not a single span and not a dataset row.

Outside LangSmith I would do what this repo does. When the agent run ends, the harness posts `state` and `questions` to OpenRouter or to the US gateway. The answers are labels. The evidence paths are the link back to the tool call a person should read. A refund issued outside the window can page someone. A user who was never told the window had closed is a different failure from a tool that simply errored.

I would not use the final assistant message as a proxy for any of that. The final message in this example is the part that hides the mistake.

## What I am not claiming

LangChain's internal benchmark scored raven-1 at 77.3 against 85.3 for Opus 5.5, at a modeled $1.14 per thousand trajectories against $497. They also say 74.8 percent of the evidence spans matched their reference. The median trajectory in that set was 72,000 tokens. Those numbers are theirs. I have not rerun the set.

The direct-call docs also say a trajectory is shortened to about 16,000 tokens before it is read. The architecture post says the projection model is what scans the long trajectory, and the decision model sees the selected chunks. Both sentences are in the official material. The 5 million token figure is the scan. The shorter figure is what the answering model is shown after the projection.

List price after the free window is $0.00075 per request plus $0.0025 per million input tokens, and tokens past 200,000 are billed at a fifth of that token rate. Inference runs in the United States, and LangChain describes the inference path as zero data retention.

## Sources

- [raven-1: a model for evaluating agent trajectories](https://www.langchain.com/blog/raven-1-evaluating-agent-trajectories)
- [How we built raven-1](https://www.langchain.com/blog/how-we-built-raven-1-million-token-trajectories), Nick Hollon and Eugene Yurtsev, 16 December 2026
- [Trajectory model evaluators](https://docs.langchain.com/langsmith/online-evaluations-trajectory-model)
- [OpenRouter](https://docs.langchain.com/langsmith/trajectory-model-openrouter), [LangSmith gateway](https://docs.langchain.com/langsmith/trajectory-model-llm-gateway), and [Vercel](https://docs.langchain.com/langsmith/trajectory-model-vercel)
- [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
