# -------------------------------------------------------------
#
# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
#
# -------------------------------------------------------------

from typing import Callable, Iterable, Optional


def rank_by_tradeoff(
    entries: Iterable,
    *,
    weights=(0.7, 0.3),
    performance_metric_name: str = "accuracy",
    runtime_accessor: Optional[Callable[[object], float]] = None,
    cache_scores: bool = True,
    score_attr: str = "tradeoff_score",
):
    all_entries = list(entries)
    if not all_entries:
        return [], []

    # Candidates that could not be evaluated (see ResultStatus) carry
    # placeholder scores or none at all. Ranking them would put a
    # non-measurement on the leaderboard -- at the bottom, where it reads as
    # "this representation is bad for this task" rather than "this was never
    # measured" -- and would drag the min/max normalisation range with it.
    # Drop them before anything reads a score. The returned indices stay
    # relative to the caller's list, so a parallel cache still lines up.
    scorable = [
        (index, entry)
        for index, entry in enumerate(all_entries)
        if getattr(entry, "status", "scored") == "scored"
    ]
    if not scorable:
        return [], []
    original_indices = [index for index, _ in scorable]
    entries = [entry for _, entry in scorable]

    performance_score_accessor = lambda entry: getattr(entry, "val_score")[
        performance_metric_name
    ]

    if runtime_accessor is None:

        def runtime_accessor(entry):
            if hasattr(entry, "runtime"):
                return getattr(entry, "runtime")
            rep = getattr(entry, "representation_time", 0.0)
            task = getattr(entry, "task_time", 0.0)
            return rep + task

    performance = [float(performance_score_accessor(e)) for e in entries]
    runtimes = [float(runtime_accessor(e)) for e in entries]

    perf_min, perf_max = min(performance), max(performance)
    run_min, run_max = min(runtimes), max(runtimes)

    def safe_normalize(values, vmin, vmax):
        if vmax - vmin == 0.0:
            return [1.0] * len(values)
        return [(v - vmin) / (vmax - vmin) for v in values]

    norm_perf = safe_normalize(performance, perf_min, perf_max)
    norm_run = safe_normalize(runtimes, run_min, run_max)
    norm_run = [1.0 - r for r in norm_run]

    acc_w, run_w = weights
    total_w = (acc_w or 0.0) + (run_w or 0.0)
    if total_w == 0.0:
        acc_w = 1.0
        run_w = 0.0
    else:
        acc_w /= total_w
        run_w /= total_w

    scores = [acc_w * a + run_w * r for a, r in zip(norm_perf, norm_run)]

    if cache_scores:
        for entry, score in zip(entries, scores):
            if hasattr(entry, score_attr):
                setattr(entry, score_attr, score)
            else:
                setattr(entry, score_attr, score)

    order = sorted(
        range(len(entries)),
        key=lambda i: entries[i].tradeoff_score,
        reverse=True,
    )
    sorted_entries = [entries[i] for i in order]
    sorted_indices = [original_indices[i] for i in order]

    return sorted_entries, sorted_indices
