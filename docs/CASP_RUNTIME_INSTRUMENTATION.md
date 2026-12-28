# CASP runtime instrumentation

This document describes opt-in runtime tracing, deterministic mock execution, and controlled native request deferral in this AIOS fork. `FIFOScheduler` can hold a selected eligible request before adapter handoff when explicitly enabled; this is a fixed experiment gate, not semantic flexibility prediction or carbon-aware scheduling. The current native pilot supplies semantic IDs and dependency metadata through the agent submission path, and AIOS correlates those declarations with observed runtime IDs. AIOS does not independently discover semantic task boundaries or workflow structure.

## Inputs and scope

The design was checked against these files in the adjacent Capstone repository:

* [CASP_LITERATURE_SURVEY.md](https://github.com/itsdharani/Capstone_Dataset/blob/master/CASP_LITERATURE_SURVEY.md) defines the corrected research
  question, prior-work overlap, and hypotheses that remain unverified.
* [CASP_IMPLEMENTATION_PLAN.md](https://github.com/itsdharani/Capstone_Dataset/blob/master/CASP_IMPLEMENTATION_PLAN.md) documents implementation boundaries,
  proposed semantic mapping, evaluation protocol, and current status.
* [DATASET_SCHEMA.md](https://github.com/itsdharani/Capstone_Dataset/blob/master/casp-agent-lab/docs/DATASET_SCHEMA.md) defines run-relative
  monotonic millisecond timings and separates operational attempts from
  semantic task records.
* [ARCHITECTURE.md](https://github.com/itsdharani/Capstone_Dataset/blob/master/casp-agent-lab/docs/ARCHITECTURE.md),
  [AIOS_COMPATIBILITY.md](https://github.com/itsdharani/Capstone_Dataset/blob/master/casp-agent-lab/docs/AIOS_COMPATIBILITY.md),
  and [AIOS_AGENT_EXECUTION.md](https://github.com/itsdharani/Capstone_Dataset/blob/master/casp-agent-lab/docs/AIOS_AGENT_EXECUTION.md)
  document the target runtime path and known source/SDK behavior.

AIOS exposes request and syscall lifecycle. The CASP submission adapter can
also carry caller-declared workflow IDs, semantic subtask IDs, and known
dependency IDs into the matching request trace. These declarations are not
automatically inferred or validated as a complete workflow graph. Task
deadlines, flexibility labels, future workflow state, and carbon intensity
remain unavailable unless another explicit source supplies them. A
`request_id` is not a semantic `task_id`; `observation` distinguishes runtime
observations, inferred values, and unavailable fields.

## Current native pilot and CI status

Capstone's canonical pilot contains 100 native immediate/deferred AssistantAgent
pairs plus 23 historical CASP Engine records. The native cases preserve explicit
semantic-to-execution/request/syscall mappings and independent acceptance
evidence. They are all isolated one-subtask workflows with empty dependency
lists; they do not demonstrate executed multi-step semantic workflows or
dynamic dependency revelation. See the canonical release and its limitations
in the linked Capstone documentation. The AIOS CASP Runtime Checks workflow
passed on `main` at `73fd4f497ab055c544a759eff01100e778924ece` (29 focused
instrumentation/deferral tests and syntax checks). Ollama and Qdrant integration
workflows are manual-only and were not rerun after their trigger change; the
existing workflow cancellation mechanism was left unchanged.

## Source changes and rationale

| Change | Why it is needed | Alternatives considered | Verification |
|---|---|---|---|
| Added `aios/casp_instrumentation.py` with opt-in `CASPInstrumentation`, lock-protected `TraceContext`, context variables, JSONL serialization and credential redaction. | Capture request/syscall lifecycle and provider usage without changing the scheduling decision. | Logging by `agent_id` alone loses concurrent same-type correlation. A global mutable “current request” would mix thread requests. | Six targeted pytest tests pass; both native-agent mock runs contain unique request/syscall IDs and their exact agent execution IDs. |
| Added `agent_execution_id` to `runtime.launch.QueryRequest`; in `aios/hooks/modules/agent.py::useFactory`, reserve the existing random execution ID before submitting the worker, then bind it around `agent.run()`. `install_agent_execution_transport()` adds the context-local ID in Cerebrum `communication.post()` for `/query`. | The factory previously reserved an ID after submitting the worker. Two runs of `example/assistant_agent` can overlap, so the agent name cannot identify which execution sent a request. | Matching by agent name or thread scheduling order is ambiguous under concurrency. A new SDK dependency/API was unnecessary; the existing in-process transport is the boundary. | Concurrent tests submit the same agent name under two execution IDs and verify two distinct request and syscall IDs. End-to-end runs correlate every trace with a `/agents/submit` execution ID. |
| Added optional CASP context to `runtime.launch::AgentSubmit` and `QueryRequest`; the local Cerebrum transport carries caller-declared workflow, semantic subtask, dependency, and feature-cutoff metadata into `TraceContext`. `RequestDeferralPolicy` can match the explicit semantic subtask ID after FIFO eligibility. | Runtime syscall and request IDs do not reveal semantic meaning; the pilot needs explicit metadata to attribute a controlled hold without conflating ID namespaces. | Guessing semantics from prompt text, agent identity, request order, or syscall IDs would create unsupported labels and ambiguous joins. | Capstone's semantic runner/trace tests and the 100-pair raw release verify explicit semantic-to-execution/request/syscall joins; all 200 pair-linked AIOS bundles validate. The pilot uses one semantic subtask per AssistantAgent run and does not establish general multi-step boundaries. |
| Added hooks in `runtime/launch.py::handle_query`, `aios/syscall/syscall.py::SyscallExecutor._execute_syscall`, `aios/hooks/stores/queue.py::addMessage`, and `aios/scheduler/fifo_scheduler.py::FIFOScheduler._execute_syscall` / `_execute_batch_syscalls`. | These are the actual arrival, syscall creation, queue insertion and FIFO dispatch boundaries. | Instrumenting agent code alone misses queue and scheduler delay. Changing scheduler selection or batch timing would confound measurements. | Trace timestamp ordering and queue-duration unit tests; native kernel runs used the normal queue and FIFO scheduler. |
| Expose `current_provider_request_context()` from `aios/casp_instrumentation.py` for provider workers. | The provider `ContextVar` is explicitly bound in `LLMAdapter.execute_llm_syscall`; the inbound HTTP request `ContextVar` may not propagate into a worker thread. External attempt logs need the trace request ID at the exact provider boundary. | Matching concurrent calls by order or agent name is ambiguous. Reading private context variables from an external runner couples it to implementation details. | New targeted test verifies the accessor is populated only inside `bind_provider_context`; the Capstone run validator joins provider-attempt IDs to request IDs. |
| Added provider timing around `aios/llm_core/adapter.py::LLMAdapter.execute_llm_syscall` and `_get_model_response`; `call_provider()` hooks LiteLLM and direct OpenAI completion paths (including `aios/context/simple_context.py`). | The adapter has the selected backend/model and the call boundary; response usage is available there when returned. | Timing just the whole `/query` path cannot separate queue wait from provider duration. A scheduler-side provider estimate would be inferred. | Mock success traces include provider/model, provider timestamps/duration and mock usage. Failure traces include provider completion and sanitized error. |
| Added `aios/casp_mock_provider.py`, patched only at `litellm.completion`, and `scripts/casp_experiment_runner.py`. | Exercise the genuine agent, SDK, kernel, syscall, FIFO and adapter paths offline without inference or API cost. | A fake scheduler or direct agent call would skip the boundaries this work instruments. | Runner completed individual and concurrent assistant/tutor runs in success and provider-error scenarios; it reports zero external inference requests. |
| Added `AIOS_CONFIG_PATH` support to `aios/config/config_manager.py` and disabled-by-default `casp_instrumentation` config in `aios/config/config.yaml.example`. | The runner needs an isolated configuration without rewriting the developer's ignored runtime configuration. | Mutating the normal config risks credentials and unrelated settings. | Runner starts from its generated, mode-0600 config; default instrumentation remains disabled. |
| Made `LLMAdapter._handle_completion_error()` tolerate LiteLLM releases without `litellm.exceptions.NotFound`; `TraceContext.finish()` preserves a provider-boundary error already recorded. | The installed LiteLLM has no `NotFound` attribute. Its absence raised a second `AttributeError`, masking the mock's actual provider failure. | A mock-only exception subclass would hide this installed-version compatibility defect. | Re-run failure traces retain the deterministic mock provider error; targeted tests assert wrapper errors do not replace it. |
| Move the queue insertion mark to immediately before `Queue.put()` in `addMessage()`. | Marking after `put()` allowed the awakened FIFO thread to mark dispatch first, creating a negative or reversed queue interval. | Marking after `put()` is closer to physical insertion but has a consumer race. Reimplementing `Queue.put()` using private queue internals would be brittle. | Deterministic timestamp-order test and end-to-end positive queue waits. The timestamp is at the enqueue call boundary, immediately before insertion. |
| Add a terminal-state check at the final FIFO batch handoff. `FIFOScheduler._execute_batch_syscalls()` prepares every batch member, resolves terminal requests, and rechecks any requests made terminal during cancellation cleanup before dispatch commit. | A request could time out/cancel during batch preparation, or cancellation cleanup could wake an agent and terminalize another prepared request, before adapter handoff. | Checking only when dequeued leaves a batch-preparation race. Resolving cleanup before the final commit and rechecking the remaining batch excludes terminal requests without holding the scheduler lock during provider execution. | Regressions terminalize a request in its own preparation, while a later batch member is prepared, at the last status update, and while a prior terminal request is cleaned up; terminal requests are excluded and retain timeout status 504. |

Instrumentation disabled is a pass-through. `begin_request()` returns no
context, queue and scheduler hooks see no context, and the agent transport does
not add an execution ID. The provider wrapper calls the original completion
function directly when no enabled provider context exists. No queue choice,
batch interval, worker count, model routing or scheduling policy is changed by
instrumentation.

## Architecture

```mermaid
flowchart LR
    Submit[POST /agents/submit] --> Factory[aios.hooks.modules.agent.useFactory]
    Factory --> Run[AgentManager.load_agent and agent.run]
    Run --> SDK[Cerebrum communication.send_request]
    SDK --> Transport[context-local execution ID in communication.post]
    Transport --> Query[runtime.launch.handle_query]
    Query --> Executor[SyscallExecutor._execute_syscall]
    Executor --> Queue[global LLM Queue / addMessage]
    Queue --> FIFO[FIFOScheduler.process_llm_requests]
    FIFO --> Select{RequestDeferralPolicy enabled and selected?}
    Select -->|no| Batch[Prepare ordinary FIFO batch]
    Select -->|yes| Heap[Monotonic deferral heap / timer worker]
    Heap -->|release| Batch
    Batch --> Handoff[Terminal recheck and dispatch commit]
    Handoff --> Adapter[LLMAdapter.execute_llm_syscalls]
    Adapter --> Single[LLMAdapter.execute_llm_syscall]
    Single --> Provider[LiteLLM or OpenAI provider boundary]
    Query -. request context .-> Trace[CASP TraceContext]
    Executor -. syscall UUID .-> Trace
    Queue -. queue time .-> Trace
    Dispatch -. dispatch time .-> Trace
    Provider -. provider times, model, tokens/error .-> Trace
    Trace --> JSONL[thread-safe JSONL writer]
```

`runtime/launch.py::initialize_components()` configures tracing at kernel
startup. It may install the deterministic mock when `CASP_MOCK_PROVIDER=1`.
`handle_query()` starts a context for each inbound SDK request. The agent
execution ID is sent in the request body, while the request ID is generated by
CASP and the syscall UUID is generated in `SyscallExecutor._execute_syscall`.
The context object is attached to the concrete syscall object, so the FIFO
thread can update the same context even though the request handler is waiting
on a different thread.

## Agent execution sequence

```mermaid
sequenceDiagram
    participant R as Experiment runner
    participant K as runtime.launch FastAPI
    participant F as useFactory / ThreadPoolExecutor
    participant A as AssistantAgent or LanguageTutor
    participant C as Cerebrum communication
    participant S as SyscallExecutor
    participant Q as LLM request Queue
    participant X as FIFOScheduler
    participant D as Deferral timer worker
    participant L as LLMAdapter
    participant P as LiteLLM completion boundary
    participant T as TraceContext / JSONL
    R->>K: POST /agents/submit(agent_id, task)
    K->>F: reserve execution_id and submit agent
    F->>A: bind_agent_execution(execution_id); run(task)
    A->>C: llm_chat(...)
    C->>K: POST /query(agent_execution_id, query)
    K->>T: begin_request(request_id, arrival)
    K->>S: execute_request(...)
    S->>T: attach syscall_id and aios_pid
    S->>Q: addMessage(syscall)
    Q->>T: queue insertion boundary
    X->>Q: dequeue in existing FIFO batch loop
    opt request selected for bounded pre-dispatch hold
        X->>D: retain eligible syscall until monotonic deadline
        D-->>X: release into next FIFO batch
    end
    X->>X: prepare batch and recheck terminal contexts
    X->>T: commit dispatch at final pre-adapter boundary
    X->>L: execute_llm_syscalls(batch)
    L->>L: bind provider/model context
    L->>P: completion(...)
    P->>T: provider start, completion, usage or sanitized error
    P-->>L: response or exception
    L-->>S: LLM response
    S->>T: finish request and append one JSONL record
    S-->>C: SDK response
    C-->>A: response
    A-->>F: agent result
    F-->>K: future result
    R->>K: GET /agents/{execution_id}/status
```

`LanguageTutor.run()` makes three sequential LLM requests in the pinned agent
package; `AssistantAgent.run()` makes one. This is why the runner's full set of
individual plus concurrent groups produces eight trace records per scenario.

## Scheduler architecture and preserved behavior

`runtime/launch.py::initialize_scheduler()` selects the existing Round Robin
wrapper only when `llms.use_context_manager` is true; otherwise it starts the
FIFO wrapper. The experiment config sets context management false, so
`aios/hooks/modules/scheduler.py::fifo_scheduler()` starts
`aios/scheduler/fifo_scheduler.py::FIFOScheduler`.

```mermaid
flowchart TD
    QL[LLM Queue] --> Poll[process_llm_requests]
    Poll --> Sleep[existing batch_interval: 1.0 s default]
    Sleep --> Drain[drain available FIFO messages]
    Drain --> Select{opt-in selector matches?}
    Select -->|no| Batch[prepare FIFO batch]
    Select -->|yes| Hold[monotonic timer heap]
    Hold -->|release| Batch
    Batch --> Commit[terminal check and dispatch commit]
    Commit --> Adapter[LLMAdapter.execute_llm_syscalls]
    QM[Memory Queue] --> M[process_memory_requests -> _execute_syscall]
    QS[Storage Queue] --> S[process_storage_requests -> _execute_syscall]
    QT[Tool Queue] --> T[process_tool_requests -> _execute_syscall]
```

For ordinary non-LLM syscalls, dispatch is recorded as `_execute_syscall()`
begins. For LLM batches, `FIFOScheduler._execute_batch_syscalls()` prepares
every member, then checks terminal state and commits dispatch at the final
pre-adapter boundary. The opt-in timer uses a monotonic deadline and does not
sleep in the FIFO thread. With the feature disabled, requests retain FIFO order
and existing batch composition. Worker parallelism and model routing do not
change. Queue wait is `dispatch - queue_insertion`; the existing one-second LLM
poll interval appears as roughly one second of wait in local mock runs. Other
durations are `request_completion - dispatch`,
`provider_request_completion - provider_request_start`, and
`dispatch - request_arrival`, all computed from monotonic nanoseconds. UTC
timestamps are included for human inspection, not duration arithmetic.

## Trace format and dataset compatibility

Each JSONL line records one terminal AIOS `/query` request. Initial instrumentation artifacts use trace schema `1.0`; the request-deferral lifecycle extends the schema to `1.1` with eligibility, deferral, release/cancel, and dispatch fields. Timestamps are UTC ISO 8601 and also monotonic
millisecond offsets from the instrumentation instance's run origin. Duration
fields are fractional milliseconds. The trace writer uses a process-wide lock,
appends one compact JSON object per line, and flushes after each write.

| Runtime field | Meaning | Relationship to dataset schema |
|---|---|---|
| `run_id` | configured run label | Similar run grouping key; not a schema manifest. |
| `request_id` | CASP UUID for one `/query` request | Operational correlation ID; never a `task_id`. |
| `syscall_id` | CASP UUID for the AIOS syscall | Operational identity. |
| `aios_pid` | numeric ID assigned by `SyscallExecutor` | AIOS syscall identity; not an agent execution ID. |
| `agent_execution_id` | ID returned by `/agents/submit` | Agent run correlation, not a semantic subtask ID. |
| `agent_id`, `request_type` | Cerebrum agent name and `llm`/`memory`/`storage`/`tool` query type | Runtime identity and request kind. |
| `timestamps` | observed lifecycle instants | Can be converted to run-relative timing fields after selecting a reference origin. |
| duration fields | queue, arrival-to-dispatch, execution, request and provider durations | Milliseconds, computed with monotonic time; not automatically a dataset task attempt. |
| `provider`, `model`, token fields | selected AIOS backend/model and response usage if present | Provider usage only when available. Mock usage is synthetic and labeled `mock_provider`. |
| `execution_status`, `error` | completed/failed request and sanitized diagnostic | Request outcome. The outer AIOS agent future may still say `completed` when an inner LLM response contains an error. |
| `observation` | observed field names, empty inference list and unavailable runtime fields | Prevents interpreting missing workflow semantics as data. |

The Capstone schema's `attempts.jsonl` represents semantic task attempts and
includes fields such as `ready`, `dispatch`, `start`, `end`, `worker_wait_ms`
and `llm_request_ms`. Base request/syscall observations do not by themselves
contain a semantic task ID, dependency graph, deadline, flexibility label, or
task-level readiness. For the native pilot, the explicit CASP context is
carried alongside those runtime observations and links a declared semantic
task to its execution/request/syscall IDs. It does not establish unprovided
dependencies or deadlines.

## Reproducing the offline experiment

Environment and dependency setup remain in the separate Capstone repository at
[AIOS_RUNTIME_SETUP.md](https://github.com/itsdharani/Capstone_Dataset/blob/master/casp-agent-lab/docs/AIOS_RUNTIME_SETUP.md)
and [AIOS_RUNTIME_REQUIREMENTS.lock](https://github.com/itsdharani/Capstone_Dataset/blob/master/casp-agent-lab/docs/AIOS_RUNTIME_REQUIREMENTS.lock).
The AIOS checkout's test-only addition is
`requirements-casp-test.txt` (`pytest==9.2.0`). The runtime uses the previously
prepared Python 3.11 environment outside Git. No venv or provider key is stored
in either repository.

The pinned environment is CPython 3.11.14. The runtime instrumentation and
request-deferral implementation is merged to AIOS `main`; current verified
head is `73fd4f497ab055c544a759eff01100e778924ece`. The feature history is
based on `292d98f78c835499df18cdb6de6325bba1895862`, and
`casp/runtime-instrumentation` is an ancestor. No working-tree changes are
needed to reproduce the offline tests. Cerebrum `aios-agent-sdk==0.0.3`
from commit `ab7e434aa9cf3109ffd819779c06c08569218c71`, LiteLLM 1.114.2,
FastAPI 0.168.4, OpenAI Python SDK 3.74.1, and pytest 9.2.0. The Cerebrum
revision and dependency pins are recorded in
[AIOS_RUNTIME_REQUIREMENTS.lock](https://github.com/itsdharani/Capstone_Dataset/blob/master/casp-agent-lab/docs/AIOS_RUNTIME_REQUIREMENTS.lock). No dependency
was added to the runtime beyond those pins; pytest is the only new test
requirement.

From the AIOS repository root:

```bash
AIOS_PYTHON="${CASP_AIOS_PYTHON:-$HOME/.cache/casp/aios-py311/bin/python}"
"$AIOS_PYTHON" -m pip check
AIOS_CONFIG_PATH=tests/casp_test_config.yaml "$AIOS_PYTHON" -m pytest -q \
  tests/test_casp_request_deferral.py tests/test_casp_instrumentation.py
AIOS_CONFIG_PATH=tests/casp_test_config.yaml "$AIOS_PYTHON" -m pytest --collect-only -q
"$AIOS_PYTHON" scripts/casp_experiment_runner.py --scenario all --mode all
```

The runner uses only the locally cached `example/assistant_agent` 0.0.1 and
`example/language_tutor` 0.0.2 packages. It fails closed if either package is
missing, creates an isolated AIOS config, clears known provider credential
variables in the kernel child process, and patches `litellm.completion` to the
deterministic mock. It drives the normal `/agents/submit`, status, `/query`,
syscall, queue, FIFO and adapter paths. It makes no external inference request.
By default it refuses to replace prior files; `--overwrite` replaces the
standard artifact names. `--scenario success|provider_error` and
`--mode individual|concurrent|all` can be used for narrower runs.

## Verification and preserved artifacts

The source changes are on AIOS `main`. The focused AIOS
deferral/instrumentation suite passes 27 tests; an additional offline set of
29 existing memory, write-barrier and mock-registration tests passes, and full
collection reports 340 tests with zero collection errors. The complete AIOS
suite was not run because several existing cases require live provider or
external service processes. Focused regressions cover trace completeness,
timestamp ordering, queue calculation, concurrent same-name request
correlation, terminal-before-handoff behavior including cancellation cleanup,
provider failure, disabled
behavior, shutdown and credential redaction. The end-to-end mock runner
exercises both existing agents individually and concurrently in successful
and provider-error scenarios.

Generated artifacts are stored in `artifacts/casp/`, outside temporary
directories:

* `mock-success.jsonl` and `mock-success-summary.json`
* `mock-provider-error.jsonl` and `mock-provider-error-summary.json`
* their generated `mock-*-config.yaml` files (blank provider key fields)

The final successful scenario produced 8 completed request traces across four
agent submissions: one AssistantAgent run, one LanguageTutor run and one
concurrent submission of each. Results were `437` for both assistant runs and
`Good morning.` for both tutor runs (one LLM request per assistant, three per
tutor). The provider/model was `mock` / `mock/casp-deterministic-v1`; 8/8 traces
had unique request IDs and syscall IDs, and the four submitted execution IDs
were represented. Queue wait was 994.090310–1095.346764 ms (mean 1061.712510
ms), dispatch-to-request completion was 3.491611–8.565406 ms (mean 5.988063
ms), and mock-boundary duration was 0.102264–0.346425 ms (mean 0.203065 ms).
The mock returned synthetic usage totaling 1,678 input and 20 output tokens.
All six lifecycle timestamps were ordered in every record; no errors were
recorded.

The provider-error scenario produced 8 failed request traces across the same
four submissions. Queue wait was 1015.218978–1096.912680 ms (mean
1073.048776 ms), dispatch-to-request completion was 5.678096–13.600947 ms
(mean 10.455136 ms), and mock-boundary duration was 0.052303–0.107123 ms
(mean 0.075443 ms). All records contained the sanitized error
`deterministic mock provider failure`; no token usage was returned. The outer
agent futures reported `completed`, but their agent results were `null` and
each request trace was `failed`. This is the observed distinction between
agent-future completion and inner LLM request outcome in the current AIOS API.
Both scenarios report `inference_requests_sent: 0`.

An example record is the first line of `artifacts/casp/mock-success.jsonl`:
it is an `example/assistant_agent` `llm` request with provider `mock`, model
`mock/casp-deterministic-v1`, input/output token counts 143/1 from the mock,
`execution_status: "completed"`, a 994.090310 ms queue wait, and
`observation.unavailable` listing semantic fields not supplied in that
generic mock-run scenario. The later native-pilot adapter supplies explicit
semantic context for its selected cases.
The exact generated IDs and timestamps are retained in that JSONL file.

The JSONL trace has no prompt text or generated response text. Token counts
from the mock are deterministic synthetic estimates, and its response strings
are fixed. Provider latency and queue timings are measurements of this local
mock run, not empirical LLM performance. They are not training ground truth.
The mock error scenario tests failure handling only; it is not a provider
availability or rate-limit experiment.

## Provider and scheduler integration points

Provider configuration stays in the existing `llms.models`/`LLMConfig`
contract. `LLMAdapter` routes string model identifiers through LiteLLM; the
CASP wrapper records backend and model at that boundary. Native AIOS previously
completed an approved Groq experiment with `openai/gpt-oss-120b`; current
account entitlement and quota are not implied by that historical run. Gemini
configuration remains compatible but was not live-validated in this work.
Ollama was not exercised. A local Hugging Face `HfLocalBackend.generate()`
call is not a LiteLLM completion and does not currently get provider-boundary
timestamps.

The experimental `FIFOScheduler._execute_batch_syscalls()` gate is implemented
and tested. The native pilot provides explicit semantic task mappings for its
single-call AssistantAgent cases. Broader integration still needs verified
semantic boundaries for multi-call agents and independently supplied workflow
and deadline state; none may be inferred from request IDs. A later scheduling
policy should consume only signals observed at its decision point. No
classifier, semantic flexibility predictor, carbon-aware policy, or energy
measurement is implemented; the pilot's independent labels are dataset
evidence, not a runtime predictor.

## Troubleshooting and known limitations

* If the runner says the pinned agent packages are absent from the Cerebrum
  cache, it exits before starting a kernel; it does not contact AgentHub.
* If a port is occupied, pass `--port` with an available local port. The
  runner checks `/status` before submission and attempts `/core/cleanup` at
  shutdown.
* The first provider-error experiment on this installed LiteLLM release
  exposed missing `litellm.exceptions.NotFound`; the adapter compatibility
  guard now handles releases where that class is absent. Re-run the focused
  tests after changing LiteLLM.
* `agent_execution_id` is present for requests sent through the instrumented
  local Cerebrum factory transport. Direct `/query` callers that omit it are
  recorded with `null`; names alone are not used to infer correlation.
* `queue_insertion` is stamped immediately before `Queue.put()` to preserve
  causal timestamp ordering against the awakened FIFO consumer. It is an
  enqueue-boundary timestamp, not a timestamp taken from inside Python's
  queue mutex.
* The trace is request scoped. An agent with several sequential LLM requests
  creates several trace rows under the same `agent_execution_id`; no semantic
  subtask relationship is asserted.
* The runner's outer `/agents/{id}/status` can report `completed` even when
  one or more LLM syscalls returned errors and the agent result is `null`.
  Inspect each trace's `execution_status` and `error` for provider outcome.
* Traces are flushed locally, but abrupt process termination before the
  request finishes may leave no terminal JSONL record for that request.
* The historical approved Groq experiment is documented in the Capstone
  research record; account quota and current access remain unverified. Gemini
  compatibility is preserved but has not been live-validated here. Ollama has
  not been exercised, and no energy/carbon behavior is measured.
