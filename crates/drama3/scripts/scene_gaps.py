#!/usr/bin/env python3
"""Measures whether a scene with "return": "stream" can be played while it is made. Standard library only.

  scene_gaps.py --url http://127.0.0.1:8080 --revision COMMIT --scene scene.json --clips DIR --log SERVER_LOG --out FILE

scene.json and DIR are those of check_server.py: two characters and 12 lines. --log is what the server writes to stderr; it shows which voices
were read. The server has to run alone on the machine, with its default options for lines at once.

A scene is 12 lines, a different one first each time. A voice is new because its clip is the usual one with other noise in the last bits.
  saved  both voices were used just before
  four   lines 0 to 3 have four new voices, and so do the lines after them
  late   both voices are saved, but line 8 or line 11 has a new one
  early  a saved voice says one short sentence, and line 1 has a new one
  first  line 0 has a new voice, all others are saved
A line that is cut, a request that fails or an answer that is not complete ends the run.
`buffer` is how long after the first piece a player has to start so that it never waits for sound: the lines follow each other without a pause.
`silence` is the longest wait of a player that starts 0.25 s after the first piece, and where it was: inside a line or before its first piece.
Both count from the first piece, so an answer that comes in one go has neither. FIRST SOUND LATE marks a scene whose first piece came only in the
second half of the time that the answer took.
"""
import argparse, array, base64, http.client, io, json, pathlib, random, re, socket, sys, time, urllib.parse, wave

a = argparse.ArgumentParser()
for name in ("--url", "--revision", "--scene", "--clips", "--log", "--out"):
    a.add_argument(name, required=True)
a = a.parse_args()
KINDS, ROUNDS, START = ("saved", "four", "late", "early", "first"), 4, 0.25
where = urllib.parse.urlparse(a.url).netloc
scene = json.loads(pathlib.Path(a.scene).read_text())
people, lines = list(scene["characters"].values()), scene["lines"][:12]
assert len(people) == 2 and len(lines) == 12


def reference(person, noise=None):
    """The clip of a character, or with a number for `noise` one that the server has never seen"""
    data = (pathlib.Path(a.clips) / person["wav"]).read_bytes()
    if noise is not None:
        with wave.open(io.BytesIO(data)) as w:
            form, pcm, r = w.getparams(), array.array("h", w.readframes(w.getnframes())), random.Random(noise)
        out = io.BytesIO()
        with wave.open(out, "wb") as w:
            w.setparams(form)
            w.writeframes(array.array("h", (max(-32768, min(32767, s + r.randint(-2, 2))) for s in pcm)).tobytes())
        data = out.getvalue()
    return {"data": base64.b64encode(data).decode(), "text": person["text"]}


def ask(method, path, sent=None, timeout=300):
    c = http.client.HTTPConnection(where, timeout=timeout)
    c.request(method, path, sent, {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        sys.exit(f"STOPPED: a request failed: {r.status} {r.read()[:300]}")
    return c, r


def health(timeout=300):
    c, r = ask("GET", "/health", timeout=timeout)
    out = json.loads(r.read())
    c.close()
    return out


def until_idle(longest=120):
    end, h = time.monotonic() + longest, None
    while (left := end - time.monotonic()) > 0:
        try:
            h = health(left)
        except socket.timeout:  # before Python 3.10 this is no TimeoutError
            sys.exit(f"STOPPED: /health did not answer before the {longest} s were over in which the server has to be idle")
        if not h["speaking"] and not h["waiting"]:
            return
        time.sleep(0.05)
    sys.exit(f"STOPPED: the server is not idle after {longest} s, {h['speaking']} lines speak and {h['waiting']} wait; does somebody else use it?")


def play(sent):
    """When every piece of sound came, its line and its seconds; and when the answer ended"""
    began = time.perf_counter()
    c, r = ask("POST", "/v1/experimental/drama3/scenes", sent)
    came = [(time.perf_counter() - began, said) for said in iter(r.readline, b"")]
    c.close()
    came = [(at, json.loads(said)) for at, said in came]  # after the scene, so that it costs no time
    if failed := [x for _, x in came if "error" in x]:
        sys.exit(f"STOPPED: a line failed or was cut: {failed}")
    pieces = [(at, x["line"], len(base64.b64decode(x["audio"])) // 2) for at, x in came if "audio" in x]
    ends = [(x["line"], len(x["take"]["codes"][0]) * 2048) for _, x in came if "take" in x]
    in_order = [x["line"] for _, x in came[:-1]] == sorted(x["line"] for _, x in came[:-1]) and all("take" in x for (_, x), (_, then) in zip(came, came[1:]) if x.get("line") != then.get("line"))
    if came[-1][1] != {"done": True} or not in_order or ends != [(i, sum(n for _, line, n in pieces if line == i)) for i in range(12)]:
        sys.exit("NOT PASSED: a line is not complete, not in order, or `done` is missing")
    return [(at, line, n / 44100) for at, line, n in pieces], came[-1][0]


def scene_of(kind, turn, seed):
    order = [(3 * turn + i) % 12 for i in range(12)]
    texts = [lines[i][1] for i in order]
    who = [list(scene["characters"]).index(str(lines[i][0])) for i in order]
    voices = [reference(p) for p in people]
    new = {"saved": 0, "four": 4, "late": 1, "early": 1, "first": 1}[kind]
    voices += [reference(people[k % 2], 1000 * seed + k) for k in range(new)]
    if kind == "four":
        who = [2 + i % 4 for i in range(12)]
    elif kind == "late":
        who[(8, 11)[turn % 2]] = 2
    elif kind == "first":
        who[0] = 2
    elif kind == "early":
        who[:2], texts[0] = [0, 2], ("Wait.", "Not yet.", "Who is there?", "Come in, please.")[turn]
    body = {"characters": [{"name": str(k), "references": [v]} for k, v in enumerate(voices)],
            "lines": [{"character": str(w), "input": t, "seed": seed + i} for i, (w, t) in enumerate(zip(who, texts))], "return": "stream"}
    # Both usual voices are read and saved before the clock starts.
    warm = {**body, "lines": [{"character": str(k), "input": "Good evening.", "seed": 1} for k in (0, 1)], "return": "lines"}
    return json.dumps(warm), json.dumps(body), new


served = health()
assert served["engine"]["commit"] == a.revision and (served["slots"], served["slots_while_streaming"]) == (12, 4), served
# A server before the field has only one mode.
assert not served.get("slots_while_streaming_set"), "somebody set --slots-while-streaming"
log, out = pathlib.Path(a.log), []
for turn in range(-1, ROUNDS):  # the first turn only warms up
    for number, kind in enumerate(KINDS):
        warm, body, new = scene_of(kind, max(turn, 0), 100_000 * (turn + 2) + 1000 * number)
        c, r = ask("POST", "/v1/experimental/drama3/scenes", warm)
        r.read()
        c.close()
        until_idle()
        before = len(log.read_text())
        pieces, ended = play(body)
        until_idle()
        made = re.findall(r"^serve: \d+ frames in .*?, clips (\d+), voice", log.read_text()[before:], re.M)
        read = sum(int(ms) > 0 for ms in made)
        assert len(made) == 12 and (read == 0 if new == 0 else read >= new), f"{kind}: {read} of {len(made)} lines had a clip read, {new} new voices"
        if turn < 0:
            continue
        first, sound, buffer, late, silence, place = pieces[0][0], 0, 0, 0, 0, ""
        for k, (at, line, seconds) in enumerate(pieces):
            buffer = max(buffer, at - first - sound)
            wait = at - first - START - sound - late  # what the player still waits here, after its earlier waits
            if wait > 0:
                late += wait
                if wait > silence:
                    silence, place = wait, f"{'inside' if k and pieces[k - 1][1] == line else 'before'} line {line}"
            sound += seconds
        x = {"kind": kind, "turn": turn, "first": first, "buffer": buffer, "silence": silence, "where": place, "sound": sound, "ended": ended, "late": first > ended / 2, "pieces": pieces}
        out.append(x)
        pathlib.Path(a.out).write_text(json.dumps({"server": served, "scenes": out}))
        print(f"{kind:5} {turn}: first sound {first:.3f} s, buffer {buffer * 1e3:.0f} ms, silence {silence * 1e3:.0f} ms {place}; {sound:.1f} s of sound in {ended:.1f} s{', FIRST SOUND LATE' * x['late']}", flush=True)
for x in sorted((x for x in out if x["kind"] != "early"), key=lambda x: -x["buffer"])[:3]:
    print(f"largest without early: {x['kind']} {x['turn']}, buffer {x['buffer'] * 1e3:.0f} ms")
for kind in KINDS:
    of = [x for x in out if x["kind"] == kind]
    print(f"{kind:5}: largest buffer {max(x['buffer'] for x in of) * 1e3:.0f} ms, longest silence {max(x['silence'] for x in of) * 1e3:.0f} ms, silence in {sum(x['silence'] > 0 for x in of)} of {len(of)}, first sound {min(x['first'] for x in of):.3f} to {max(x['first'] for x in of):.3f} s{', FIRST SOUND LATE' * any(x['late'] for x in of)}")
print(f"COMPLETE: {len(out)} scenes")
