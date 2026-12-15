<p align="center">
  <img src="assets/banner.svg" alt="unprefix" width="100%">
</p>

unprefix runs a local vLLM that caches the KV of the parts of a local Git
repository an agent reads, and reuses them at any position in later prompts
(position-independent caching, PIC). Conventional prefix caching stops at the
first token that differs, so a file read after a different task message is
prefilled again. With unprefix, a file slice that shows up again in a different
order or after a different prefix is not prefilled again; only a small set of
blocks per span is recomputed to repair cross-span attention.

Nothing is cached ahead of time, and there is no proxy: the vLLM API server marks
the spans itself. A tool output becomes a span the second time a session reads
it, so content that only one agent ever sees costs nothing extra.

<p align="center">
  <img src="assets/span-reuse.svg" alt="Conventional prefix caching reuses only the shared prefix; unprefix also reuses spans that appear later in the prompt" width="85%">
</p>

## Multi-agent workloads

A swarm of agents working on the same repository keeps reading the same files,
but each agent has its own system prompt and task. Prefix caching reuses each
agent's system prompt from its own earlier turns and nothing across agents.
unprefix keeps one span cache for the whole swarm: once a second agent reads a
file, its KV is stored as a span, and every later agent reuses it, in whatever
order it reads it.

<p align="center">
  <img src="assets/multi-agent.svg" alt="Six agents share one span KV cache of repository files. The first agent to read a file computes it, and the others reuse it" width="100%">
</p>

## How it works

The changes live in `patches/vllm-pic.patch`. They touch the API server, the scheduler, the
KV-cache manager, the Triton attention backend, RoPE handling and the model runner,
so they cannot be shipped as a vLLM plugin.

## Pinned versions

| | |
|---|---|
| Upstream vLLM | [`a7fdfeef72323eb3db6f0620e4ea200290d0ca5a`](https://github.com/vllm-project/vllm/commit/a7fdfeef72323eb3db6f0620e4ea200290d0ca5a) (between v0.23.0 and v0.24.0rc1) |
| Patch source | development fork, branch `feature/spans-api-server` at `6823938832` |

The patch only applies to that commit. Other vLLM versions are untested.

## Install

Needs a CUDA machine, `git` and [`uv`](https://docs.astral.sh/uv/), inside an
activated virtualenv.

```bash
git clone https://github.com/unprefix-project/unprefix.git
cd unprefix
./scripts/install-vllm.sh
```

This clones vLLM into `build/vllm`, applies the patch, installs it in editable
mode with the prebuilt upstream kernels.

## Run

Start the patched vLLM and point the agent's OpenAI base URL at it:

```bash
VLLM_V1_SPANS_ENABLED=True \
VLLM_V1_SPANS_SPANFUSE_ENABLE=True \
VLLM_V1_SPANS_QCFUSE_CRITICAL_LAYERS=<layers> \
VLLM_V1_SPANS_CHAT=recurring \
VLLM_V1_SPANS_PAD_TOKEN=<pad token id> \
VLLM_USE_V2_MODEL_RUNNER=0 \
vllm serve <model> --attention-backend TRITON_ATTN --block-size 16 \
  --enable-prefix-caching --no-async-scheduling \
  --enable-auto-tool-choice --tool-call-parser <parser>
```

`<layers>` is a comma-separated list of layer indices that the SpanFuse importance
probe runs on, for example a middle layer (`18` for a 36-layer model). vLLM does
not start without it.

`<pad token id>` is the token that fills the gap up to the next block boundary.
The id of a newline works, and vLLM does not start in this mode without it:

```bash
python -c "from transformers import AutoTokenizer as T; print(T.from_pretrained('<model>')('\n', add_special_tokens=False).input_ids[-1])"
```

For each `/v1/chat/completions` request the API server renders the chat template
as usual, pads every span to block boundaries and tells the engine where the spans
start. Streaming, tool calls and reasoning work as in plain vLLM.

`VLLM_V1_SPANS_CHAT` picks which tool outputs are spans:

| Value | Rule |
|---|---|
| `recurring` | a tool output is a span from the second session that reads it; the session that read it first keeps its layout and its prefix cache |
| `tool_outputs` | every tool output is a span from its first read |

`VLLM_V1_SPANS_CHAT_FIELDS=text,body` treats the listed JSON string fields of a
tool output as separate documents instead of the whole output, for tools that
return a list of retrieved documents. `VLLM_V1_SPANS_CHAT_MIN_TOKENS` skips short
documents.

## More than one engine

With data parallel engines in one server, or several servers behind a load
balancer, a span that is warm on one engine is copied to the others, so an agent
reuses it on whichever engine it reaches. For separate servers, list the others
in `VLLM_V1_SPANS_PEERS=http://host-b:8000,http://host-c:8000` on each one; they
also share the list of documents that were already read once. Set `VLLM_API_KEY`
on servers that others can reach, because a peer request makes the engine fetch
KV from the host it names. `VLLM_V1_SPANS_SHARE_KV=0` turns the copy off. The copy
does not run for models that need the hybrid KV cache manager.

The PIC path lives in the V1 GPU model runner and the Triton attention backend,
so both are required. Other repair policies are selected with
`--gap-policy-name` (`span_aware`, `qcfuse`, `neighbor_aware`, `spanfuse`).

Under KV memory pressure vLLM evicts the least recently used blocks, and a span
that was evicted is prefilled again by its next reader. Set
`VLLM_V1_SPANS_PIN_FRACTION=0.5` to keep
shared span blocks out of the eviction queue until they fill that share of the
KV pool (default `0`, off). Pins are not released; past the cap span blocks are
evictable again.

Models that mix full and sliding-window attention (for example Gemma 4) run with
vLLM's hybrid KV cache manager on, so `--disable-hybrid-kv-cache-manager` is not
needed. With spans on, every group keeps block size 16, and smaller pages are padded
to the largest page size, so full-attention pages may use up to twice their real
size. Sliding-window layers keep only the blocks inside the window of a block that
is recomputed.

All knobs are `VLLM_V1_SPANS_*` environment variables, documented in
`build/vllm/vllm/envs.py`. The PIC tests run with
`build/vllm/scripts/run_spans_tests.sh`.

## Regenerating the patch

From a clone of the development fork:

```bash
git diff --binary a7fdfeef72323eb3db6f0620e4ea200290d0ca5a <branch> > patches/vllm-pic.patch
```

## License

Apache-2.0, same as vLLM. The patch modifies code from the
[vLLM project](https://github.com/vllm-project/vllm).
