# Perception scheduling

Admit multi-rate stages within a predicted GPU budget and retain source-frame provenance.

Import the public API from `@luma-contributors/analysis/analysis-core`.

## `PerceptionScheduler`

Declare one entry per named stage. Set `targetRate` to a positive number in Hertz, `'every-frame'`,
or `'on-demand'`. Supply one or more prepared input sizes with positive GPU milliseconds for each.
Keep resolutions ordered from smallest to largest. Each dimension must be a positive safe integer,
and the supplied graphs determine which sizes the device can actually run. Stage IDs and output
slots are unique. The GPU-time budget is a finite non-negative allowance after display work. Budget
and costs use whole nanoseconds internally, with positive costs charged at least one nanosecond. The
accepted maximum for a single budget or cost is 9,007,199,254 milliseconds so integer accounting
stays exact. Each stage writes its caller-owned slot when it publishes.

Call `scheduler.runFrame(frame, submitStage)` with a non-negative safe integer frame ID and
`timestampMicroseconds` from the source. The time uses the shared camera frame-stamp type, with a
safe integer number or signed 64-bit bigint. Negative source timestamps are valid. The millisecond
input and output aliases are retained for existing integrations. The input alias rounds to safe
integer microseconds. GPU cost measurements still use milliseconds.

Within an epoch, frame IDs strictly increase and time may stay equal. A repeated or lower ID, or a
backward timestamp, clears cached outputs, queued requests, and timing estimates, advances
`clockEpoch`, and publishes `clockStatus: 'reset'`. The scheduler can immediately admit this frame
from the new epoch. An invalid clock clears the same state, reports `invalidInput`, and suppresses
submission until the next valid frame. A valid call after invalid input starts with no prior cache.
A stage with caller-owned temporal GPU state can compare `run.clockEpoch` to its last applied run
before encoding. The scheduler owns provenance metadata.

Return `true` from the callback after queueing the slot writer, or `false` if no work ran. The
callback receives the selected input size and the actual dependency slots and ages. All submissions
and downstream GPU consumers share a queue. A cached dependency accepts its latest successful
publication. A current-frame dependency requires publication on this frame. Either dependency can
pull a prerequisite in outside its own cadence when required. Demands persist until published. A
failure before enqueue preserves the previous slot metadata and its age. Return `{enqueued: true}`
to charge work that ran without publishing a fresh slot, or `{invalidateOutput: true, error}` if a
failure may have enqueued writes. The graph runner observes the device submit boundary to
distinguish these failures from setup and encoding failures. The stage owner supplies usable
bindings and retains responsibility for GPU validity.

By default a stage cites the frame passed to the scheduler. Set `sourceFrameDependency` to a
declared dependency when the stage's answer describes that dependency's scene, such as a query over
cached depth. Age is the difference from the cited source frame, even on a fresh submission that
used older data. `ageFrames` subtracts the original source frame index, and `ageMicroseconds`
subtracts the source timestamp. Both are independent of submission count. Cadence and timing samples
use the submission frame. Pass the index difference from the last applied source frame into a
propagation stage's `frameGap` port when advancing that state. Use the dependency metadata when an
output depends on multiple inputs with different source frames.

Periodic eligibility uses the declared `targetRate` in all motion states. It compares elapsed
microseconds since the last successful submission with `ceil(1_000_000 / targetRate)`. Motion and
interaction favor smaller inputs. Achieved throughput depends on the frame sampling and the actual
budget admissions. Every-frame stages take priority, followed by held demands and overdue periodic
stages. Ties use the oldest submission and then declaration order. The policy admits complete
prerequisite bundles by minimum predicted cost and uses remaining time for preferred resolution
upgrades. If a stage skips or fails before enqueue, deferred stages can use its released allowance
on the same frame. The scheduler attempts each stage at most once per frame. Once a consumer
submits, replanning cannot schedule one of its dependencies later on that frame. Fresh dependency
bundles above budget remain deferred. The policy is greedy and does not guarantee frequency or
optimal throughput.

Set `fallbackFor` to the stage ID of a cached dependency to run a fallback on frames without a
fresh primary publication. The fallback needs a prior primary output and follows its own cadence
and budget checks. A due primary can replace a reserved fallback on the same frame if the primary
and its prerequisites fit in the available budget with that reservation released. If the primary
skips, fails before enqueue, or enqueues without publishing, the scheduler can reconsider the
fallback using the remaining budget. Once the fallback publishes, the primary cannot publish
later on the same frame. A primary can have only one
fallback, and the fallback cannot have dependents or name another fallback as its primary.

## `PerceptionGraphRunner`

Bind a runner to one scheduler and one WebGPU device. After queueing display work, call
`runner.runFrame(frame)`. Its `prepareStage(run, reportOutputWrite)` callback supplies a compiled graph and encode
options for the chosen size. Prepare compiled graphs ahead of the frame and bind caller-owned
resident inputs and outputs. For a multi-node graph with conditions or indirect work, provide
`outputNodeId`. The writer's execution must be certifiable at encode time, so the writer cannot
use a GPU condition or indirect work. A single-node graph uses its sole node as writer. An
unconditional multi-node graph can omit the ID when its successful encoding publishes the slot. The
skipped-writer route must preserve the previous slot contents. A graph with no encoded nodes skips
publication. Call `reportOutputWrite()` before any preparation-time queue operation that may
modify the output slot. If preparation reports a write and the writer then skips or submission
fails, the runner invalidates the cached output and tracks the queue work.

The runner enqueues synchronously and uses the public graph pacer and a device fence to keep one
perception batch outstanding. It returns cache metadata immediately. `queueCompletion` gives the
caller the fence outcome without waiting for diagnostic reads. `completion` also collects timing
results. A single batch of timestamp reads can be pending while subsequent batches run without
profiling. Shared-queue contention still depends on actual work and other queue users.

GPU costs use `submitGPUCommandGraphWithTimings` when the writer published and every encoded node
has a valid duration. Mixed copy and compute graphs usually need a caller measurement for their full
cost. Timestamp profiling can change compute-pass coalescing. Set `timestamps: false` to preserve
ordinary encode behavior. Pass caller measurements through `frame.timings` with their stage,
resolution index, submission frame, and originating `clockEpoch`. Omit the epoch only for legacy
timing streams that discard pending feedback on resets. The newest valid positive sample replaces
the estimate. The runner discards delayed GPU evidence from previous epochs. Complete GPU timing
wins when both sources describe the same submission. For replay, record the frame inputs, result
`timings` and `queueBusy`, and reproduce the same submission outcomes. Use a new runner if queue
tracking fails.

The scheduler has no per-camera validity view and does not serialize frame stamps. Camera and GPU
consumers continue to use the shared availability and stamp ports. Camera rig, Walkaround, and the
perception benchmark can pass their integer source timestamps directly in `timestampMicroseconds`.

### Fixed-replay benchmark

The perception budget benchmark compares isolated and competing queue runs and records stage
admissions, cached source IDs and timing coverage. The resident memory estimate covers declared
buffers, textures and graph scratch. Each capture is written as JSON under
`.typecheck/perception-budget/`. The benchmark lives outside the ordinary test projects.
[Benchmark source](https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/perception-budget/perception-budget-bench.spec.ts)
