"""Run the measurements' pairs across processes instead of one at a time.

V0's 3000 pairs took 112 minutes, of which 81 were kernel time: every run maps
the binary's image into a fresh emulator, and there are tens of thousands of
runs. The runs are entirely independent - each one builds its own emulator,
its own arena and its own stack, and nothing is carried between them - so in
principle the cost divides by the cores given to it. Measured, it stopped at
two (F36) until F42 and F46 removed what the processes were waiting on; see
MAX_WORKERS below.

Two properties this must hold, because the measurements are worthless without
them:

*Identical results.* A pair's verdict cannot depend on how many workers ran.
Results come back in the order the tasks were given, not the order they
finished, and each task carries everything its pair needs; the seeds and fills
are constants in `compare`, so two processes judging one pair reach the same
verdict as one process would. `workers=1` takes the serial path, which is what
the tests compare against.

*No leak carried across.* F19 and F20 were two memory leaks that killed a
3000-pair run at 9 GB, and the lesson there - every run releases the
emulator's handle in a `finally` - is untouched here: a worker runs exactly
the same `run()`. What a worker does accumulate is its own cache of parsed
binaries, and that is bounded where it lives - v0 and r0 keep the last few
loaders - rather than by recycling processes, which was tried first and
undone (see the comment below). The worker count is measured, not chosen
against memory (F36).
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

# Workers take the platform's own start method, and are not recycled.
#
# Neither of those is the first thing that was tried. The first version asked
# for max_tasks_per_child, to bound a worker's cache of parsed binaries, and
# that silently changed the start method - Python refuses fork with
# max_tasks_per_child and falls back to spawn, where a worker starts a fresh
# interpreter and imports everything again, pyghidra included. That looked
# like the reason eight workers measured slower than two, so the next version
# forced fork. Measured, it was not: 1.45 / 2.37 / 2.40 / 1.97 pairs a second
# at 1, 2, 4 and 8 workers, against 1.50 / 2.47 / 2.43 / 2.16 with spawn. No
# difference, and forcing fork costs something real - from Python 3.14 forking
# a process that has threads is deprecated and can deadlock the child.
#
# So the start method goes back to the default. What the recycling was for is
# done where it belongs instead: v0 and r0 keep the last few loaders, so a
# worker's footprint does not depend on how long it lives.

# Measured, not chosen. F36 scanned 100 R0 pairs on a twenty-core machine and
# found a flat ceiling at two:
#
#   workers   1      2      4      8
#   pairs/s   1.50   2.47   2.43   2.16
#
# The processes were waiting on something they shared, and it was memory -
# though not the bytes each run maps, which F36 rightly ruled out. A rare
# decode built a four-gigabyte buffer (F42); fixed, the same scan gave
#
#   workers   1      2      4      8
#   pairs/s   5.24   8.55   13.69  14.92
#
# and every emulator outlived its run, because closing it had failed in
# silence since Unicorn 2.1, which crashed runs past two workers (F46). Fixed,
# 3,000 pairs took V0 10.1 minutes at four workers and 5.7 at eight, R0 150
# and 98 seconds, with verdicts identical at both and 5 GB of a 10 GB machine
# free at eight. Eight is the most that was measured, so it is the cap;
# default_workers still takes half the cores below it.
MAX_WORKERS = 8


def default_workers() -> int:
    """Half the cores, capped, and never more than one per core.

    Half rather than all: the measurements are run on the machine someone is
    using, and a run that takes the whole machine for twenty minutes is a run
    they will not start.
    """
    cores = os.cpu_count() or 1
    return max(1, min(MAX_WORKERS, cores // 2))


# The verdicts were identical at 1, 2, 4 and 8 workers in that scan, which is
# the property this module exists to keep and the first thing it checked.


CRASHED = "the worker process died while running this task"


def _run_chunk(work, chunk):
    return [work(task) for task in chunk]


def _alone(work, chunk):
    """Run a chunk in a process of its own; None if that process died."""
    with ProcessPoolExecutor(max_workers=1) as pool:
        try:
            return pool.submit(_run_chunk, work, chunk).result()
        except BrokenProcessPool:
            return None


def _isolated(work, chunk, on_crash):
    """The results of a chunk whose pool died, with the culprit found.

    A dead worker takes its pool down, and every chunk in flight fails with
    it, so which task killed it is not known. Each such chunk is run again
    alone: one that completes was a bystander; one that dies again is run a
    task at a time, each in a fresh process, and a task that dies there is
    the one, given to on_crash for its result.
    """
    again = _alone(work, chunk)
    if again is not None:
        return again
    results = []
    for task in chunk:
        one = _alone(work, [task])
        results.append(one[0] if one is not None else on_crash(task, CRASHED))
    return results


def mapped(work, tasks, workers: int = 1, order_by=None, on_result=None,
           on_crash=None):
    """Apply `work` to every task, returning results in the tasks' order.

    `work` must be a module-level function and every task picklable, since
    they cross a process boundary. With `workers` at 1, or a single task, the
    serial path runs instead - same results, no processes, and it is what the
    parallel path is tested against.

    `order_by`, if given, is a key the tasks are run in rather than the order
    they arrive. The sample is shuffled, so consecutive pairs come from
    different binaries and a cache of parsed ones has to hold the whole
    sample; grouping by binary leaves two live at a time. The results are put
    back in the caller's order before returning, so this changes how long it
    takes and nothing about what it says.

    `on_result`, if given, is called with (done, total) as each result
    arrives. This exists because the function returns a list: a caller that
    counted while iterating the returned value would count a finished run all
    at once, which is how the first version managed to report no progress at
    all for the whole of a half-hour measurement.

    `on_crash`, if given, is how a task that killed its worker process - a
    native crash in the emulator, which no try/except can catch - becomes a
    result: called as on_crash(task, reason), its return value takes the
    task's place, and the run goes on. Left None, a dead worker ends the run
    as it always did. The serial path runs in this process and has nothing
    to isolate.
    """
    tasks = list(tasks)
    if not tasks:
        return []

    order = range(len(tasks))
    if order_by is not None:
        order = sorted(order, key=lambda i: order_by(tasks[i]))
        tasks = [tasks[i] for i in order]

    total = len(tasks)
    results = []
    if workers <= 1 or total <= 1:
        for task in tasks:
            results.append(work(task))
            if on_result is not None:
                on_result(len(results), total)
    else:
        # Hand each worker a contiguous block rather than every Nth task.
        # With one task at a time, four workers walking a list grouped by
        # binary all reach the same binary at the same moment and all four
        # parse it, which undoes the grouping entirely - 16 ms a parse on a
        # small library and more on a real one, over a hundred of them.
        chunk = max(1, min(32, total // (workers * 4)))
        chunks = [tasks[i:i + chunk] for i in range(0, total, chunk)]
        # At most two chunks per worker in flight, so a dead worker leaves a
        # bounded number of chunks to run again; they are collected in order,
        # so the results are in the tasks' order whatever finishes first, and
        # the caller is told about each as it lands.
        window = workers * 2
        position = 0
        while position < len(chunks):
            broken_at = None
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = {}

                def submit(index):
                    # A pool that has already died refuses new work at once;
                    # the chunk is then run again with the others in flight.
                    try:
                        futures[index] = pool.submit(_run_chunk, work,
                                                     chunks[index])
                    except BrokenProcessPool:
                        futures[index] = None

                for index in range(position, min(position + window,
                                                  len(chunks))):
                    submit(index)
                while position < len(chunks):
                    try:
                        future = futures.pop(position)
                        if future is None:
                            raise BrokenProcessPool(CRASHED)
                        done = future.result()
                    except BrokenProcessPool:
                        if on_crash is None:
                            raise
                        broken_at = position
                        break
                    for result in done:
                        results.append(result)
                        if on_result is not None:
                            on_result(len(results), total)
                    position += 1
                    upcoming = position + window - 1
                    if upcoming < len(chunks) and upcoming not in futures:
                        submit(upcoming)
            if broken_at is not None:
                # Everything in flight went down with the pool: the chunk we
                # were waiting on and those submitted after it. Each is sorted
                # out alone, then a fresh pool carries on after them.
                in_flight = [broken_at] + sorted(futures)
                for index in in_flight:
                    for result in _isolated(work, chunks[index], on_crash):
                        results.append(result)
                        if on_result is not None:
                            on_result(len(results), total)
                position = max(in_flight) + 1

    if order_by is None:
        return results
    restored = [None] * len(results)
    for position, original in enumerate(order):
        restored[original] = results[position]
    return restored
