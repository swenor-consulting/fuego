"""Extend synthetic legacy-shaped test fixtures with a complete sampled run."""


def add_sampled_evidence(speed):
    def recorded(row, seed):
        return {
            "seed": seed,
            "cut": row["finish_reason"] == "length",
            "generated_tokens": row["completion_tokens"] + row["reasoning_tokens"],
            "start_utc_ms": 1_800_000 + seed,
            "end_utc_ms": 1_810_000 + seed,
        }

    def timings(visible, ttft, total):
        return {"total_ms": total, "decode_tps": round(1000 * (visible - 1) / (total - ttft), 2)}

    for root in (speed, speed["context_sweep"]):
        root.update(speed_protocol_version=3, decoding={"temperature": 1.0, "top_p": 0.95},
                    cache_salt_check={"rounds": [{"prompt_tokens": 256, "first": 0, "same_salt": 120,
                                                  "different_salt": 0} for _ in range(3)]},
                    avoid="59:52-02:00", longest_unit_s=60, held_seconds=0.0)
    # These synthetic v3 controls can borrow timings, but not warm v2 cache counts.
    for i, key in enumerate(("code_python", "code_rust", "chat_tech", "json_struct", "agentic_edit"), 101):
        row = speed["workloads"][key]
        row["timings"]["cached_prefix_tokens"] = 0
        row.update(recorded(row, i))
    for i, size in enumerate(("512", "1024", "2048", "4096"), 201):
        row = speed["prefill"][size]
        if row["cached_prefix_tokens"]:
            row.update(cached_prefix_tokens=0, prefill_tps=round(1000 * row["prompt_tokens"] / row["prefill_ms"], 1))
        row.update(reasoning_tokens=30, finish_reason="stop")
        row.update(timings(row["completion_tokens"], row["ttft_ms"], row["ttft_ms"] + 80))
        row.update(recorded(row, i))
    pc = speed["prefix_cache"]
    pc["turn1_cached_tokens"] = 0
    for i, turn in enumerate(("turn1", "turn2"), 301):
        fields = ("completion_tokens", "reasoning_tokens", "finish_reason", "ttft_ms")
        row = {key: pc[f"{turn}_{key}"] for key in fields}
        row.update(timings(row["completion_tokens"], row["ttft_ms"], row["ttft_ms"] + 480))
        row.update(recorded(row, i))
        pc.update({f"{turn}_{k}": v for k, v in row.items()})
    for level in speed["concurrency"].values():
        users = level["users"]
        visible, remainder = divmod(level["total_tokens"], users)
        ttft = level["avg_ttft_ms"]
        total = level["wall_s"] * 1000
        level["trials"] = []
        for slot in range(users):
            ct = visible + (slot < remainder)
            row = {"prompt_tokens": 30, "cached_prefix_tokens": 0, "completion_tokens": ct, "reasoning_tokens": 40,
                   "finish_reason": "stop", "ttft_ms": ttft, **timings(ct, ttft, total)}
            row.update(recorded(row, 10000 + 1000 * users + slot))
            level["trials"].append(row)
        level["per_user_tps"] = round(sum(row["decode_tps"] for row in level["trials"]) / users, 2)
    for i, size in enumerate(("1024", "8192", "32768")):
        for turn, key in enumerate(("fresh", "followup")):
            for rep, row in enumerate(speed["context_sweep"]["sizes"][size][key], 1):
                if turn == 0:
                    row["cached_prefix_tokens"] = 0
                row.update(recorded(row, 1000 + 100 * i + 10 * turn + rep))
