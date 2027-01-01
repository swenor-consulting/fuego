#!/usr/bin/env python3
"""Checks a running `fuego-drama3 serve` on the real weights. Standard library only.

  check_server.py --url http://127.0.0.1:8080 --revision COMMIT --scene scene.json --clips DIR --program DIR

scene.json: {"characters": {"0": {"wav": NAME, "text": TRANSCRIPT}, ...}, "lines": [["0", TEXT], ...]}, at least two characters. The first
12 lines are used. The longest of them needs 4 frames or more, and two frames before its end it still has to speak when the
server sees that its client left after the first piece.
--revision is the commit under test, all 40 characters; a server of any other commit is a failure, and nothing else is checked.
--program holds NN.json, the records `drama3` wrote for these lines alone, with seed 100 + NN and codes from `drama3-encode`; the
server must make the same codes. two.json there is line 00 with the clips of the first two characters, in their order, as one voice.

The last line is ALL PASS only if everything was checked. Without --program the server is compared only with itself. Then, and if a record or
one of the 12 lines is missing, the last line is INCOMPLETE and names what was left out, and the exit status is 1, as for FAILED. An
error that ends the checks early is a failure too, and the last line names it.
Nobody else may use the server meanwhile: some checks count its lines in /health.

Only a scene with "return": "lines" or "stream" gives the codes of its lines. For the answers of /v1/audio/speech this script compares the
sound instead: byte for byte for whole lines, up to rounding for streamed ones, and for those that are cut as far as they go. Not
checked here, because no answer shows it:
- the codes of lines streamed by /v1/audio/speech, and of whole ones that speak together outside a scene: `drama3-batch-check` compares the codes of
  lines alone and together
- the prompt rows and the settings that the server used: with --program, equal codes stand for them
- whether the place of a client that left is free again: the tests in src/server/tests.rs show that
- whether a voice was read or was saved, and so whether a deletion removed it: the tests in src/server/tests.rs count that with a
  stand-in for the engine
- whether a scene as a stream can be played without a gap: scene_gaps.py beside this script measures that
- the sound of a stream whose client leaves after the first piece: only the length of that piece counts
- the sound of a line with two clips, and of one that heard an earlier take: only their codes are compared
- which take a redo heard: its answer does not name it, so this script sees only that the line changed
- the sound against anything outside the server: with --program the codes are compared, not the sound made of them
"""
import argparse, array, base64, concurrent.futures as cf, http.client, io, json, math, pathlib, re, sys, threading, time, traceback, urllib.parse, wave


def revision(text):
    if not re.fullmatch("[0-9a-f]{40}", text):
        raise argparse.ArgumentTypeError("not a commit of 40 characters")
    return text


a = argparse.ArgumentParser()
for name in ("--url", "--scene", "--clips"):
    a.add_argument(name, required=True)
a.add_argument("--revision", required=True, type=revision)
a.add_argument("--program")
a = a.parse_args()
LINES = 12
n = 0
bad, left_out, same = 0, [], {}


def check(name, ok, note=""):
    global bad
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}{'  ' + str(note) if note != '' else ''}", flush=True)


def summary():
    result = f"FAILED {bad}" if bad else "INCOMPLETE" if left_out else "ALL PASS"
    print("; ".join([f"{result}  {n} lines, {len(same)} of them against the program", *(f"left out: {x}" for x in left_out)]), flush=True)


def broke_off(kind, error, trace):
    """Python calls this for an error that nothing caught, and then exits with 1."""
    traceback.print_exception(kind, error, trace)
    check("the checks came to their end", False, f"{kind.__name__}: {error}")
    left_out.append(f"what comes after {kind.__name__}: {error}")
    summary()


sys.excepthook = broke_off
where = urllib.parse.urlparse(a.url).netloc
scene = json.loads(pathlib.Path(a.scene).read_text())
n = min(LINES, len(scene["lines"]))


def reference(who):
    c = scene["characters"][str(who)]
    return {"data": base64.b64encode((pathlib.Path(a.clips) / c["wav"]).read_bytes()).decode(), "text": c["text"]}


def body(i, **more):
    who, text = scene["lines"][i]
    return {"input": text, "references": [reference(who)], "seed": 100 + i, **more}


def call(method, path, sent=None):
    c = http.client.HTTPConnection(where, timeout=300)
    c.request(method, path, json.dumps(sent) if sent is not None else None, {"Content-Type": "application/json"})
    return c, c.getresponse()


def speak(sent):
    """status, headers, body, whether the body came to its end"""
    c, r = call("POST", "/v1/audio/speech", sent)
    try:
        out = r.status, r.headers, r.read(), True
    except http.client.IncompleteRead as e:
        out = r.status, r.headers, e.partial, False
    c.close()
    return out


def health():
    c, r = call("GET", "/health")
    out = json.loads(r.read())
    c.close()
    return out


def single(i, seed=None, **more):
    """One line as a scene of its own: status, sound, codes, text"""
    line = {"character": "x", "input": scene["lines"][i][1], "seed": 100 + i if seed is None else seed}
    references = more.pop("references", None) or body(i)["references"]
    c, r = call("POST", "/v1/experimental/drama3/scenes", {"characters": [{"name": "x", "references": references}], "lines": [{**line, **more}], "return": "lines"})
    status, got = r.status, json.loads(r.read())
    c.close()
    got = got["lines"][0] if status == 200 else {}
    return (status, base64.b64decode(got["audio"]), got["take"]["codes"], got["take"]["input"]) if "take" in got else (status, b"", None, None)


def most_at_once(work, *states):
    """What `work` returns, and the most lines that /health showed in these states together meanwhile"""
    most, over = 0, threading.Event()

    def look():
        nonlocal most
        while not over.is_set():
            h = health()
            most = max(most, sum(h[s] for s in states))
            time.sleep(0.02)

    looks = threading.Thread(target=look)
    looks.start()
    try:
        done = work()
    finally:
        over.set()
        looks.join()
    return done, most  # after the last look, which may have been the one that saw the most


def pcm(wav):
    with wave.open(io.BytesIO(wav)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (44100, 1, 2)
        return w.readframes(w.getnframes())


def distance(x, y):
    """Relative RMS difference of two PCM16 sounds of the same length."""
    x, y = array.array("h", x), array.array("h", y)
    return math.sqrt(sum((p - q) ** 2 for p, q in zip(x, y)) / max(1, sum(p * p for p in x)))


def distance_of_cut(sound, streamed, frames):
    """From the beginning of a streamed line to the same line cut after so many frames; 9 if one of them is shorter. The codec never looks
    ahead, so both have the same sound up to there. The whole line serves less well: its sound is rounded in another way, which counts
    for more in a short and quiet beginning. The streamed line is compared with it over its full length.
    A beginning quieter than 200 (RMS) counts as 200, or rounding alone could reach the limit."""
    start = streamed[:frames * 4096]
    if len(sound) != len(start) or len(start) != frames * 4096:
        return 9
    x, y = array.array("h", start), array.array("h", sound)
    return math.sqrt(sum((p - q) ** 2 for p, q in zip(x, y)) / max(len(x) * 200 ** 2, sum(p * p for p in x)))


def idle_with_left(limit=20):
    """Seconds until no line speaks or waits, endless after `limit`, and the number `left` of the same answer; None if it has none"""
    t = time.monotonic()
    while (h := health())["speaking"] or h["waiting"]:
        if time.monotonic() - t > limit:
            break
        time.sleep(0.05)
    left = h.get("left")
    return math.inf if h["speaking"] or h["waiting"] else time.monotonic() - t, left if type(left) is int else None


def until_idle():
    return idle_with_left()[0]


def start_stream(i, **more):
    """A stream of line i that is left open, and its first frame, empty if the line does not speak"""
    c, r = call("POST", "/v1/audio/speech", body(i, stream=True, response_format="pcm", **more))
    first = r.read(4096) if r.status == 200 else b""
    return c, r, first if len(first) == 4096 else b""


if n < LINES:
    left_out.append(f"{LINES - n} of {LINES} lines, as the scene has only {n} lines")
if not n:
    summary()
    sys.exit(1)
silent = [k for k in scene["characters"] if all(str(who) != k for who, _ in scene["lines"][:n])]
if silent:
    left_out.append(f"the voices of characters {silent}, which have no line")
served = health()["engine"]["commit"]
if served != a.revision:
    other = f"the server is of commit {served}, not {a.revision}"
    check("the server is of the commit under test", False, other)
    left_out.append(f"every other check, as {other}")
    summary()
    sys.exit(1)
check("health", health()["status"] == "ok", health())
alone = [speak(body(i)) for i in range(n)]
check("lines alone", all(x[0] == 200 and x[3] for x in alone), [x[0] for x in alone])
longest = sorted(range(n), key=lambda i: -len(alone[i][2]))
records = [single(i) for i in range(n)]
codes = [r[2] for r in records]
check("the same lines with their codes: the same sound", all(r[0] == 200 and r[1] == x[2] and r[3] == scene["lines"][i][1] for i, (r, x) in enumerate(zip(records, alone))))
check("the sound has the length of the codes", all(c and c[0] and len(pcm(x[2])) == len(c[0]) * 4096 for x, c in zip(alone, codes)))
if not a.program:
    left_out.append("--program, so nothing was compared with codes made outside the server")
else:
    made = {int(p.stem): json.loads(p.read_text()) for p in pathlib.Path(a.program).glob("[0-9]*.json") if p.stem.isdigit()}
    same = {i: (m["text"], m["seed"], m["codes"]) == (scene["lines"][i][1], 100 + i, codes[i]) for i, m in sorted(made.items()) if i < n}
    check(f"same codes as the program, {len(same)} of {n} lines", bool(same) and all(same.values()), same)
    if len(same) < n:
        left_out.append(f"the program's codes of lines {[i for i in range(n) if i not in same]}")
    # Two different clips and transcripts make one voice, so both have to count, each with its own words.
    two = pathlib.Path(a.program) / "two.json"
    voices = [reference(k) for k in list(scene["characters"])[:2]]
    absent = [what for what, there in (("a second character", len(voices) == 2), ("two.json in --program", two.exists())) if not there]
    if absent:
        left_out.append(f"a voice of two different clips, without {' and '.join(absent)}")
    by_program = None if absent else json.loads(two.read_text())
    for name, references, equal in (("as the program", voices, True), ("in the other order: not that", voices[::-1], False)) if not absent else ():
        x = single(0, references=references)
        check(f"a voice of two different clips, {name}", x[0] == 200 and x[2] is not None and equal == (x[2] == by_program["codes"]), x[0])
# A line may still count for a moment after its answer, so the server has to be idle before lines are counted that speak at once.
with cf.ThreadPoolExecutor(n) as pool:
    idle = until_idle()
    together, most = most_at_once(lambda: list(pool.map(lambda i: speak(body(i)), range(n))), "speaking")
    idle_again = until_idle()
    streams, most_streams = most_at_once(lambda: list(pool.map(lambda i: speak(body(i, stream=True, response_format="pcm")), range(n))), "speaking")
for name, before, takes, k in (("together", idle, together, most), ("streamed together", idle_again, streams, most_streams)):
    check(f"{name}: every line is complete, and more than one spoke at once", before < math.inf and all(x[0] == 200 and x[3] for x in takes) and k > 1,
          f"up to {k} seen at once{'' if before < math.inf else ', but the server was not idle before'}")
check("together: the sound of each line alone, byte for byte", all(x[2] == y[2] for x, y in zip(together, alone)))
far = [distance(pcm(x[2]), y[2]) if len(pcm(x[2])) == len(y[2]) else 9 for x, y in zip(alone, streams)]
check("streamed: the sound of the whole line", max(far) < 0.01, f"largest difference {max(far):.1e}")
status, _, text, _ = speak(body(0, max_new_tokens=5))
check("a cut line is an error", status == 422 and json.loads(text)["error"]["code"] == "cut", status)
status, _, sound, whole = speak(body(0, max_new_tokens=5, stream=True, response_format="pcm"))
check("a cut stream breaks off", (status, whole, len(sound)) == (200, False, 5 * 4096), (status, whole, len(sound)))
far = distance_of_cut(sound, streams[0][2], 5)
check("  and has the sound of the same stream uncut until there", far < 0.01, f"difference {far:.1e}")


def rest_of(r):
    """The sound that still comes, and whether the body came to its end"""
    try:
        return r.read(), True
    except http.client.IncompleteRead as e:
        return e.partial, False


# The same stream twice, first for a client that stays and then for one that leaves after the first piece. No time counts here: the server
# says how many lines it dropped because nobody waited for them. A line that ends by itself gives its last frame one step before its end,
# and could be dropped between the two, with every frame made. One that reaches its limit gives both in one step. So both streams have a
# limit below the length of the line, and `left` goes up only if at least one frame was not made.
frames = len(pcm(alone[longest[0]][2])) // 4096
limit = frames - 2
if limit < 2:
    check("a client that leaves ends its line early", False, f"the longest line has {frames} frames, too short for a limit below its length")
else:
    idle, before = idle_with_left()
    c, r, stayed = start_stream(longest[0], max_new_tokens=limit)
    rest, whole = rest_of(r)
    cut = (len(rest), whole) == ((limit - 1) * 4096, False)
    far = distance_of_cut(stayed + rest, streams[longest[0]][2], limit)
    c.close()
    idle_again, between = idle_with_left()
    c, r, left = start_stream(longest[0], max_new_tokens=limit)
    r.close(); c.close()
    # A line that speaks on may take this long to its limit.
    ended, after = idle_with_left(300)
    counted = None not in (before, between, after)
    wrong = [what for what, so in (
        ("refused", not (stayed and left)), (f"the client that stays did not get {limit} frames and then a stream that breaks off", stayed and not cut),
        (f"its sound is not that of the same stream uncut, difference {far:.1e}", stayed and cut and far >= 0.01),
        ("the server did not become idle", math.inf in (idle, idle_again, ended)), ("/health has no number `left`", not counted),
        (f"`left` went from {before} to {between} with a client that stays", counted and between != before),
        (f"`left` went from {between} to {after} with a client that leaves, not up by one", counted and after != between + 1)) if so]
    check("a client that leaves ends its line early", not wrong, "; ".join(wrong) or f"limit {limit} of {frames} frames; `left` {before}, {between}, {after}; difference {far:.1e}")
people = [{"name": str(k), "references": [reference(k)]} for k in scene["characters"]]
lines = [{"character": str(who), "input": text, "seed": 100 + i} for i, (who, text) in enumerate(scene["lines"][:n])]


def scene_answer(**more):
    return call("POST", "/v1/experimental/drama3/scenes", {"characters": people, "lines": lines, **more})


def speak_scene(**more):
    c, r = scene_answer(**more)
    out = r.status, r.read()
    c.close()
    return out


status, got = speak_scene(**{"return": "lines"})
made = json.loads(got)["lines"]
check("scene, single lines: each line as alone", status == 200 and len(made) == n and all(base64.b64decode(x["audio"]) == y[2] and x["take"]["codes"] == z for x, y, z in zip(made, alone, codes)))
status, got = speak_scene(pause_ms=250)
gap = bytes(44100 // 4 * 2)
check("scene, one file: the lines with the pause between them", status == 200 and pcm(got) == gap.join(pcm(x[2]) for x in alone))


def streamed_scene(**more):
    """What the answer said about each line, its sound and its end, if the lines came in order, each with its end, and the last word was `done`;
    its content type; and the seconds from the request to its first sound, to the end of line 0 and to its last word, endless if they did not come"""
    began = time.monotonic()
    c, r = scene_answer(**{"return": "stream", **more})
    # Each piece gets its time as soon as it is read, and is looked at when the answer has ended.
    came = [(x, time.monotonic() - began) for x in iter(r.readline, b"")]
    c.close()
    said = [json.loads(x) for x, _ in came] if r.status == 200 else []
    first = next((at for x, (_, at) in zip(said, came) if x.get("audio")), math.inf)
    whole = next((at for x, (_, at) in zip(said, came) if x.get("line") == 0 and "take" in x), math.inf)
    return in_order(said), r.headers["Content-Type"], (first, whole, came[-1][1] if came else math.inf)


def in_order(said):
    sound, ends = [b""], []
    for x in said[:-1]:
        if x["line"] != len(ends):
            return None
        if "audio" in x:
            sound[-1] += base64.b64decode(x["audio"])
        else:
            ends.append(x)
            sound.append(b"")
    return list(zip(sound, ends)) if said and said[-1] == {"done": True} and len(ends) == n and not sound[-1] else None


said, kind, (first, whole, ended) = streamed_scene()
check("scene, streamed: the answer is application/x-ndjson", kind == "application/x-ndjson", kind)
# Shares of a time, as a busy machine makes both longer. A server that sends each line only when it is whole passes the second check, not the first.
short = f"; line 0 has only {len(codes[0][0])} frames, which may be too short to tell" if codes[0] and len(codes[0][0]) < 20 else ""
check("  and its first sound comes while line 0 is made", first < whole / 2 < math.inf, f"after {first:.2f} s, line 0 is whole after {whole:.2f} s{short}")
check("  and clearly before the answer ends", first < ended / 2 < math.inf, f"which is after {ended:.2f} s")
check("scene, streamed: every line in its place, with the codes of the line alone", said is not None and all(
    x.get("take") == {"input": scene["lines"][i][1], "codes": codes[i]} and x["seed"] == 100 + i for i, (_, x) in enumerate(said)))
far = [distance(pcm(x[2]), y) if len(pcm(x[2])) == len(y) else 9 for x, (y, _) in zip(alone, said or [])]
check("  and the sound of the whole line", len(far) == n and max(far) < 0.01, f"largest difference {max(far, default=9):.1e}")
cuts, *_ = streamed_scene(max_new_tokens=3)
check("  and lines that are cut say so after their sound", cuts is not None and all(
    (len(y), x.get("error", {}).get("code")) == (3 * 4096, "cut") for (y, x), whole in zip(cuts, codes) if whole and len(whole[0]) > 3))
far = [distance_of_cut(y, x, 3) for (x, _), (y, _), whole in zip(said or [], cuts or [], codes) if whole and len(whole[0]) > 3]
check("  and have the sound of the same line uncut until there", bool(far) and max(far) < 0.01, f"largest difference {max(far, default=9):.1e} in {len(far)} lines")
other, fresh, redone = single(0, 999), single(0, 999, previous_take=made[0]["take"], fresh=True), single(0, 999, previous_take=made[0]["take"])
check("a fresh redo hears no earlier take: the line as without one", other[0] == fresh[0] == 200 and other[2] is not None and other[1:3] == fresh[1:3])
check("a redo hears the earlier take: another line than without it", redone[0] == 200 and redone[2] is not None and redone[2] != other[2])


def forget(references):
    c, r = call("POST", "/v1/experimental/drama3/voices/delete", {"references": references})
    r.read(); c.close()
    return r.status


deleted = forget(body(0)["references"])
again = speak(body(0))
check("after a deletion of its voice was answered with 200, a line sounds the same", (deleted, again[0]) == (200, 200) and again[2] == alone[0][2], deleted)
for streams_beside in (0, 2):
    # Lines that share a voice which has to be read start together.
    deleted = [forget(one["references"]) for one in people]
    # The longest lines, which still speak when the scene comes.
    beside = [start_stream(i) for i in longest[:streams_beside]]
    if beside:
        deleted += [forget(one["references"]) for one in people]
    (status, got), most = most_at_once(lambda: speak_scene(**{"return": "lines"}), "speaking", "waiting")
    check(f"before a scene beside {streams_beside} streams every deletion was answered with 200", all(s == 200 for s in deleted), deleted)
    if beside:
        # All of them in the server at one moment: no stream had ended when the last line of the scene came. No earlier line
        # can be among them: the engine takes the deletions above, and by then it no longer counts what it has finished.
        check("  and the streams spoke when the scene came", all(speaks for *_, speaks in beside) and most >= n + len(beside),
              f"status {[r.status for _, r, _ in beside]}, up to {most} lines of {n + len(beside)} seen at once")
    made = json.loads(got)["lines"]
    check(f"scene with new voices beside {streams_beside} streams: each line as alone",
          status == 200 and len(made) == n and all(base64.b64decode(x["audio"]) == y[2] and x["take"]["codes"] == z for x, y, z in zip(made, alone, codes)))
    for c, r, _ in beside:
        r.close(); c.close()
places = 60
with cf.ThreadPoolExecutor(places) as pool:
    many = list(pool.map(lambda k: speak(body(k % n)), range(places)))
full = [x for x in many if x[0] == 503]
check("more requests than places: 503 with Retry-After, the others speak to their end", 0 < len(full) < places and all(x[1]["Retry-After"] for x in full) and all(x[0] == 503 or (x[0], x[3]) == (200, True) for x in many), f"{len(full)} of {places} refused")
check("  and those have the right sound", all(x[2] == alone[k % n][2] for k, x in enumerate(many) if x[0] == 200))
ended = until_idle()
check("the server is idle again", ended < math.inf, f"{ended:.2f} s")
summary()
sys.exit(bool(bad or left_out))
