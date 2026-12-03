# Dataflow & Resilience Combinators Guide

Mostra v2 ships a rich library of composable dataflow and fault-tolerance combinators in both **Mojo** (`mostra.pipeline.combinators`, `mostra.pipeline.resilience`, and `mostra.pipeline.compt`) and **Python** (`mostra`). Every combinator conforms to `ComposableStage` / `ComposableFallibleStage` (Mojo) or `Combinable` (Python), so it plugs seamlessly into `|` and `&`.

---

## Quick Reference

| Combinator | Signature / Behavior | Mojo | Python |
| :--- | :--- | :--- | :--- |
| Identity | `T -> T` pass-through | `identity[T]()` / `Id[T]` | `identity()` / `IdTask` |
| Projection | `Tuple[*Ts] -> Ts[Idx]` | `select[Idx, *Ts]()` / `Select` | `select(index)` / `SelectTask` |
| Tuple Unpack | `Tuple[A, B, ...] -> O` | `spread(fn)` / `Spread` | `@spread` / `SpreadTask` |
| Parallel Product | `(I1, I2, ...) -> (O1, O2, ...)` | `zip_stages(s1, s2, ...)` / `Zip` | `zip_tasks(s1, s2, ...)` / `ZipTask` |
| Dynamic Parallel Map | `List[I] -> List[O]` | `map_stage(s, max_concurrency=0)` / `Map` | `map_task(s, max_concurrency=0)` / `MapTask` |
| Bounded Stream Map | Windowed `O(max_in_flight)` sink | `stream_map(s, items, max_in_flight, sink)` | `pipe.stream(...)` / `pipe.astream(...)` |
| Conditional Branch | Route `I -> O` by predicate | `branch(pred, on_true, on_false)` | `branch(pred, on_true, on_false)` |
| Retry | Retry with exponential backoff | `retry(stage, max_attempts, backoff_secs, backoff_multiplier)` | `retry(stage, max_attempts, backoff, backoff_multiplier, retry_on)` |
| Fallback | Run secondary if primary fails | `fallback(primary, secondary)` | `fallback(primary, secondary, catch)` |
| Timeout | Wall-clock deadline guard | `timeout(stage, timeout_secs)` *(cooperative `CancelToken`)* | `timeout(stage, seconds)` *(preemptive thread / asyncio)* |
| Recover | Bridge `FallibleStage` → `ComposableStage` | `recover(stage, handler)` | *(use `fallback`)* |

---

## 1. Dataflow Combinators

### Identity (`identity` / `Id`)

Passes its input through unchanged. Especially useful inside `&` fan-outs when you want to preserve the original value alongside derived results (`(identity & transform)`).

**Mojo:**
```mojo
from mostra.pipeline import Fn
from mostra.pipeline.combinators import identity

def double_val(x: Int) -> Int: return x * 2

def main():
    var keep = identity[Int]()
    var dbl = Fn(double_val)
    var pipe = keep & dbl
    var out = pipe(7)  # (7, 14)
```

**Python:**
```python
from mostra import identity, task

@task
def double(x: int) -> int:
    return x * 2

pipe = identity() & double
assert pipe(7) == (7, 14)
```

---

### Select (`select` / `Select`)

Extracts element `index` from a tuple produced by `&` or `zip_tasks`/`zip_stages`.

**Mojo:**
```mojo
from mostra.pipeline import Fn
from mostra.pipeline.combinators import select

def inc(x: Int) -> Int: return x + 1
def to_str(x: Int) -> String: return String("v=", x)

def main():
    var s1 = Fn(inc)
    var s2 = Fn(to_str)
    var pick_str = select[1, Int, String]()
    var pipe = (s1 & s2) | pick_str
    print(pipe(9))  # "v=9"
```

**Python:**
```python
from mostra import select, task

@task
def inc(x: int) -> int:
    return x + 1

@task
def label(x: int) -> str:
    return f"v={x}"

pipe = (inc & label) | select(1)
assert pipe(9) == "v=9"
```

---

### Spread (`spread` / `Spread` / `SpreadTask`)

Unpacks a tuple emitted by `&` or `zip_*` into positional arguments of a multi-argument function, eliminating boilerplate tuple-indexing glue.

**Mojo (runtime & compile-time):**
```mojo
from mostra.pipeline import Fn
from mostra.pipeline.combinators import spread

def a(x: Int) -> Int: return x + 1
def b(x: Int) -> Int: return x * 2
def c(x: Int) -> Int: return x * 3
def combine3(x: Int, y: Int, z: Int) -> Int: return x + y + z

def main():
    var f1 = Fn(a)
    var f2 = Fn(b)
    var f3 = Fn(c)
    var merge = spread(combine3)  # Spread: Tuple[Int, Int, Int] -> Int
    var pipe = (f1 & f2 & f3) | merge
    print(pipe(4))  # 5 + 8 + 12 = 25
```

> **Compile-time variant:** `mostra.pipeline.compt` provides zero-sized variadic `Spread[fn]` compatible with `comptime_run` (arities 1–8) and `to_mermaid()`.

**Python:**
```python
from mostra import spread, task

@task
def double(x: int) -> int:
    return x * 2

@task
def add_ten(x: int) -> int:
    return x + 10

@spread
def format_sum(a: int, b: int) -> str:
    return f"{a} + {b} = {a + b}"

pipe = (double & add_ten) | format_sum
assert pipe(5) == "10 + 15 = 25"
```

---

### Parallel Product (`zip_stages` / `zip_tasks`)

Whereas `&` broadcasts the **same** input `I` to all branches (`I -> (O1, O2)`), `zip_*` applies each stage concurrently to its **corresponding element** of an input tuple (`(I1, I2, ...) -> (O1, O2, ...)`).

**Mojo:**
```mojo
from mostra.pipeline import Fn
from mostra.pipeline.combinators import zip_stages

def square(x: Int) -> Int: return x * x
def shout(s: String) -> String: return s + "!"

def main():
    var s1 = Fn(square)
    var s2 = Fn(shout)
    var zipped = zip_stages(s1, s2)
    var out = zipped((6, String("go")))  # (36, "go!")
```

**Python:**
```python
from mostra import task, zip_tasks

@task
def square(x: int) -> int:
    return x * x

@task
def shout(s: str) -> str:
    return f"{s}!"

zipped = zip_tasks(square, shout)
assert zipped((6, "go")) == (36, "go!")
```

---

### Dynamic Parallel Map (`map_stage` / `map_task`)

Lifts a stage `I -> O` into a composable `List[I] -> List[O]` (`Sequence[I] -> list[O]`) stage with optional `max_concurrency` (`0` = unbounded).

**Mojo:**
```mojo
from mostra.pipeline import Fn
from mostra.pipeline.combinators import map_stage

def triple(x: Int) -> Int: return x * 3

def main():
    var s = Fn(triple)
    var mapped = map_stage(s, max_concurrency=4)
    var items: List[Int] = [1, 2, 3, 4, 5, 6]
    var out = mapped(items)  # [3, 6, 9, 12, 15, 18]
```

**Python:**
```python
from mostra import map_task, task

@task
def triple(x: int) -> int:
    return x * 3

mapped = map_task(triple, max_concurrency=4)
assert mapped([1, 2, 3, 4, 5, 6]) == [3, 6, 9, 12, 15, 18]
```

### Bounded-Memory Streaming Map in Mojo (`stream_map` & `OutputSink`)

When processing large batches in Mojo where buffering all outputs in one `List[O]` is undesirable, `stream_map` executes windows of at most `max_in_flight` concurrent tasks and delivers completed outputs in input order to an `OutputSink`:

```mojo
from mostra.pipeline import Fn
from mostra.pipeline.combinators import OutputSink, stream_map

def double_val(x: Int) -> Int: return x * 2

struct SumSink(OutputSink):
    comptime Item = Int
    var total: Int

    def __init__(out self):
        self.total = 0

    def on_item(mut self, var item: Int):
        self.total += item

def main():
    var stage = Fn(double_val)
    var items: List[Int] = [1, 2, 3, 4, 5]
    var sink = SumSink()
    stream_map(stage, items, max_in_flight=2, sink=sink)
    print(sink.total)  # 30
```

> For Python's sliding-window `pipeline.stream(...)`, `pipeline.map(...)`, and `pipeline.astream(...)`, see [Python Hybrid, Async & Streaming](python-hybrid-async-streaming.md).

---

### Conditional Branching (`branch` / `Branch` / `BranchTask`)

Evaluates a predicate on the input and routes execution to `on_true` or `on_false` (both must share input type `I` and output type `O`).

**Mojo:**
```mojo
from mostra.pipeline import Fn
from mostra.pipeline.combinators import branch

def is_even(x: Int) -> Bool: return x % 2 == 0
def halve(x: Int) -> Int: return x // 2
def triple_plus_one(x: Int) -> Int: return 3 * x + 1

def main():
    var even_s = Fn(halve)
    var odd_s = Fn(triple_plus_one)
    var collatz = branch(is_even, even_s, odd_s)
    print(collatz(10), collatz(7))  # 5 22
```

**Python:**
```python
from mostra import branch, task

@task
def halve(x: int) -> int:
    return x // 2

@task
def triple_plus_one(x: int) -> int:
    return 3 * x + 1

collatz = branch(lambda x: x % 2 == 0, halve, triple_plus_one)
assert collatz(10) == 5
assert collatz(7) == 22
```

---

## 2. Resilience Combinators

### Retry (`retry` / `Retry` / `RetryTask`)

Retries a failing stage up to `max_attempts` with optional exponential backoff.

**Mojo (`mostra.pipeline.resilience`):**
```mojo
from mostra.pipeline.fallible import RaisingFn
from mostra.pipeline.resilience import retry

def flaky_parse(s: String) raises -> Int:
    return Int(s)

def main() raises:
    var stage = RaisingFn(flaky_parse)
    var safe = retry(stage, max_attempts=3, backoff_secs=0.01, backoff_multiplier=2.0)
    print(safe("42"))
```

**Python (`mostra`):**
```python
from mostra import retry, task

@task
def call_api(url: str) -> str:
    ...

resilient = retry(
    call_api,
    max_attempts=4,
    backoff=0.05,
    backoff_multiplier=2.0,
    retry_on=(ConnectionError, TimeoutError),
)
```

---

### Fallback (`fallback` / `Fallback` / `FallbackTask`)

Attempts `primary`; if it raises (a matching exception in Python, or any `Error` in Mojo), executes `secondary` on the same input.

**Mojo:**
```mojo
from mostra.pipeline.fallible import RaisingFn
from mostra.pipeline.resilience import fallback

def primary_parse(s: String) raises -> Int: return Int(s)
def default_zero(s: String) raises -> Int: return 0

def main() raises:
    var p = RaisingFn(primary_parse)
    var s = RaisingFn(default_zero)
    var fb = fallback(p, s)
    print(fb("not-a-number"))  # 0
```

**Python:**
```python
from mostra import fallback, task

@task
def parse_strict(s: str) -> int:
    return int(s)

@task
def default_zero(_s: str) -> int:
    return 0

safe_parse = fallback(parse_strict, default_zero, catch=(ValueError,))
assert safe_parse("abc") == 0
```

---

### Timeout (`timeout` / `Timeout` / `TimeoutTask`)

Guards a stage against exceeding a wall-clock deadline.

- **Mojo (`mostra.pipeline.resilience.timeout`)**: Cooperative TLS deadline & `CancelToken` propagation — constructs a `CancelToken.with_deadline_ns(...)` (or honors a tighter enclosing token) and installs it into thread-local storage via `push_cancel_token` / `pop_cancel_token` around `inner`. Nested `Retry` (checked before each attempt and during sliced `<= 5 ms` backoff sleeps), `Fallback` (refusing to mask cancellation or timeout errors), `WorkStealingPool.parallel_for` (default `abort_on_cancel=True`), and raising stages polling `current_cancel_token()` observe the active token cooperatively and abort early; `WorkStealingExecutor.parallel_for` and `BoundedExecutor.parallel_for` propagate the TLS `CancelToken` to worker threads without skipping chunks (`abort_on_cancel=False`) so infallible `Map` / `ParSpanStage` output slots are always initialized, and elapsed nanoseconds are also checked on completion.
- **Python (`mostra.timeout`)**: Enforces a wall-clock `TimeoutError` using a lazily-initialized isolated daemon `ThreadPoolExecutor` in sync mode (avoiding per-call thread creation and preventing deadlocks with `stream`/`map` pools), or `asyncio.wait_for` inside `arun(...)`.

**Mojo:**
```mojo
from mostra.pipeline.fallible import RaisingFn
from mostra.pipeline.resilience import timeout

def work(x: Int) raises -> Int: return x * 2

def main() raises:
    var s = RaisingFn(work)
    var guarded = timeout(s, timeout_secs=0.5)
    print(guarded(21))  # 42
```

**Python:**
```python
from mostra import task, timeout

@task
def slow_query(key: str) -> str:
    ...

guarded = timeout(slow_query, seconds=1.5)
```

---

### Recover (`recover` / `Recover` — Mojo Only)

Bridges any `FallibleStage` (`mostra.pipeline.fallible` / `mostra.pipeline.resilience`) into an infallible `ComposableStage` (`mostra.pipeline`), allowing fallible sub-pipelines to compose directly with non-raising stages via `|` and `&`.

```mojo
from mostra.pipeline import Fn
from mostra.pipeline.fallible import RaisingFn
from mostra.pipeline.resilience import recover, retry

def parse_int(s: String) raises -> Int:
    return Int(s)

def on_error(raw: String, err_msg: String) -> Int:
    return -1

def double_val(x: Int) -> Int:
    return x * 2

def main():
    var parser = RaisingFn(parse_int)
    var retried = retry(parser, max_attempts=2)
    var safe = recover(retried, on_error)
    var dbl = Fn(double_val)

    # `safe` is now a standard infallible ComposableStage!
    var pipe = safe | dbl
    print(pipe("21"))   # 42
    print(pipe("bad"))  # -2
```

---

## Behavioral Notes

- **`map_stage` / `map_task` & `stream_map`**: Empty inputs return `[]` (or invoke zero sink callbacks); `max_concurrency = 1` / `max_in_flight <= 1` runs sequentially; all modes preserve input order.
- **`zip_tasks` (Python)**: Requires at least 1 stage and validates `len(input) == len(stages)` up front, raising `ValueError` on mismatch.
- **`retry`**: `max_attempts <= 0` clamps to `1` (no retries); exponential backoff caps at 24 hours (`86_400.0`s). Python rejects non-finite `backoff` / `backoff_multiplier` with `ValueError` and immediately re-raises exceptions not matching `retry_on`.
- **`fallback`**: `secondary` is called only if `primary` raises (and matches `catch` in Python).
- **`timeout`**: Mojo installs a cooperative TLS `CancelToken` deadline propagated into nested `Retry`, `Fallback`, `WorkStealingPool.parallel_for` (`abort_on_cancel=True`), and worker threads (`WorkStealingExecutor` / `BoundedExecutor` propagate the TLS token with `abort_on_cancel=False` so infallible `List(unsafe_uninit_length=n)` buffers stay fully initialized while raising stages can poll `current_cancel_token()`; `timeout_secs <= 0` clamps to `0`); Python enforces preemptive deadlines via an isolated daemon thread pool in sync mode or `asyncio.wait_for` in `arun` (raising `ValueError` if `seconds <= 0` or non-finite).
- **`recover` (Mojo)**: Invokes `handler(input, error_message)` only when the wrapped `FallibleStage` raises.

For internal work-stealing, executor pool isolation, and numeric clamping details, see [DESIGN.md](../DESIGN.md).

