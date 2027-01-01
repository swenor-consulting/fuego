#!/usr/bin/env python3
"""An example client: speaks a scene with "return": "stream" and plays or writes it while it is made. Standard library only.

  python3 crates/drama3/scripts/play_scene.py scene.json [--url http://127.0.0.1:8080] [--out scene.wav] [--takes takes.json] [--play] [--pause-ms 300]

scene.json is the body of a request to /v1/experimental/drama3/scenes, without pause_ms: use --pause-ms. A reference
may have "file", the path of a WAV on this machine, from the folder of scene.json, instead of "data". The client sends that file to the server,
so read a scene.json from somebody else before you use it. --takes writes for each line its seed and `redo`, a line for another scene.json that speaks it again.
The server may refuse a redo that has become too long for the model's context or too large for a request; the take is whole all the same.
--play needs a player that takes 16 bit PCM, mono, 44.1 kHz from a pipe: aplay, or the command given to it. afplay takes only files.
The last line on stdout is the longest silence that a listener hears beside the pauses, by the times at which the sound came here, not
measured at the loudspeaker. A pause also gives the server time, so --pause-ms 0 is the strictest check for gaps.
The exit status is 0 only if every line came whole, the answer came to its end, and, with a player, no write to it failed
and it ended with 0. What it did with the sound cannot be seen from here. A connection that breaks after `done`, inside the last,
empty chunk, is not always seen; nothing of the scene is missing then.
"""
import argparse, base64, http.client, json, os, pathlib, queue, shlex, shutil, subprocess, sys, threading, time, urllib.parse, wave

RATE, WIDTH, FRAME = 44100, 2, 2048  # FRAME: samples of sound for each frame of the codes
CODEBOOKS, CODES, MAX_FRAMES = 10, 4096, 4096
FORMS = {("audio", "line"): "sound", ("line", "seed", "take", "waited_ms"): "take", ("error", "line", "seed"): "error", ("done",): "done"}
APLAY = f"aplay -q -t raw -f S16_LE -c 1 -r {RATE}"


class BrokenOff(Exception):
    """The answer is not whole: it ended before the end of its body, or it is out of order"""


def texts(response):
    """The lines of text of the answer, to the end of its body. readline() of http.client takes a connection that breaks off
    between two chunks for the end, read1() does not. A connection that breaks after `done`, inside the last, empty chunk, is not always seen;
    nothing of the scene is missing then."""
    rest = b""
    try:
        while piece := response.read1(1 << 16):
            *whole, rest = (rest + piece).split(b"\n")
            yield from whole
    except (OSError, http.client.HTTPException) as e:
        raise BrokenOff(f"the connection broke off: {e!r}") from e
    if rest:
        raise BrokenOff("the answer ends inside a line of text")


def ask(connection, scene):
    """Sends the scene. Gives the answer, whose lines are still to come, and the seconds after which a player should start. BrokenOff if the
    connection breaks before, also inside the headers: http.client takes that for their end, so what has to be there is looked for."""
    unsent = None
    try:
        connection.request("POST", "/v1/experimental/drama3/scenes", json.dumps({**scene, "return": "stream"}), {"Content-Type": "application/json"})
    except OSError as e:
        unsent = e  # a server that refuses a scene before it has read all of it may have said why
    try:
        response = connection.getresponse()
        if response.status != 200:
            sys.exit(f"REFUSED: {response.status} {response.read().decode(errors='replace')}")
    except (OSError, http.client.HTTPException) as e:
        raise BrokenOff(f"the connection broke off before the first line: {unsent or e!r}") from e
    after = response.headers.get("x-fuego-play-after-ms", "")
    if not response.chunked or not after.isdecimal():
        raise BrokenOff("the headers of the answer are not whole, or not those of a stream")
    return response, int(after) / 1000


def once(fields):
    """An object of JSON whose fields come once each; json alone would keep the last and say nothing"""
    if len(x := dict(fields)) != len(fields):
        raise ValueError("a field comes twice")
    return x


def record(text):
    """What a line of text of the answer says: ("sound", line, PCM), ("take" or "error", line, {"seed", "waited_ms" and "take", or "error"}) or ("done", None, None).
    ValueError, TypeError or RecursionError if it is not exactly one of the four forms in the README."""
    x = json.loads(text.decode(), object_pairs_hook=once)
    kind = FORMS.get(tuple(sorted(x))) if type(x) is dict else None
    if kind == "done" and x["done"] is True:
        return kind, None, None
    if kind in ("sound", "take", "error") and all(type(x[k]) is int and 0 <= x[k] < 1 << 64 for k in ("line", "seed", "waited_ms") if k in x):
        line = x.pop("line")
        if kind == "sound" and len(pcm := base64.b64decode(x["audio"], validate=True)) % WIDTH == 0:
            return kind, line, pcm
        if kind == "take" and type(x["take"]) is dict:
            return kind, line, x
        if kind == "error" and type(x["error"]) is dict and sorted(x["error"]) == ["code", "message"] and all(type(v) is str for v in x["error"].values()):
            return kind, line, x
    raise ValueError("none of the four forms")


def said(response):
    """What the server says, see `record`, and before it the time at which it came. BrokenOff if it does not come to its end, also after "done"."""
    for text in texts(response):
        now = time.perf_counter()
        try:
            one = now, *record(text)
        except (ValueError, TypeError, RecursionError) as e:
            raise BrokenOff(f"a line of text that is no answer of the server: {e!r}") from e
        yield one


def frames(take, text):
    """The frames of a take of this text that the server accepts as previous_take, or 0"""
    codes = take["codes"] if sorted(take) == ["codes", "input"] and take["input"] == text else None
    if type(codes) is not list or len(codes) != CODEBOOKS or not all(type(c) is list and len(c) == len(codes[0]) <= MAX_FRAMES for c in codes):
        return 0
    return len(codes[0]) if all(type(v) is int and 0 <= v < CODES for c in codes for v in c) else 0


def fault(end, text, size):
    """Why a line of this text with this end and `size` bytes of sound is not whole, as an error of the server, or None if it is.
    Only this decides it: for the redo, for the error in the file and for the exit status."""
    if "error" in end:
        return end["error"]
    if not (n := frames(end["take"], text)):
        return {"code": "bad_take", "message": "the server would refuse this take as previous_take, or it is of another text"}
    if size != n * FRAME * WIDTH:
        return {"code": "bad_sound", "message": f"{size} bytes of sound came, and the take has {n * FRAME * WIDTH}"}
    return None


def create(*paths):
    """Opens a new file for each path that is not None, or none at all. A file that is there is never written over."""
    files = []
    try:
        for path in paths:
            files.append(path and open(path, "xb"))
    except OSError as e:
        for f in filter(None, files):
            f.close()
            os.unlink(f.name)
        sys.exit(f"cannot create {e.filename}: {e.strerror}")
    return files


class Listener:
    """Starts `wait` seconds after the first piece, and hears nothing whenever the next one is not there in time"""
    def __init__(self, wait):
        self.wait, self.until, self.silence, self.where = wait, None, 0, ""

    def gets(self, now, pcm, where):
        if self.until is None:
            self.until = now + self.wait
        if now - self.until > self.silence:
            self.silence, self.where = now - self.until, where
        self.until = max(self.until, now) + len(pcm) / WIDTH / RATE


def play(player, blocks, start, faults):
    """Gives the player all blocks until None, from the time `start` on. Adds to `faults` if it does not take them all"""
    time.sleep(max(0, start - time.perf_counter()))
    try:
        while (pcm := blocks.get()) is not None:
            player.stdin.write(pcm)
            player.stdin.flush()
        if player.poll() is not None:
            raise BrokenPipeError
        player.stdin.close()
    except OSError:
        faults.append("the player ended early")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("scene", type=pathlib.Path)
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--out", type=pathlib.Path)
    p.add_argument("--takes", type=pathlib.Path)
    p.add_argument("--play", nargs="?", const=APLAY, metavar="COMMAND")
    p.add_argument("--pause-ms", type=int, default=300)
    a = p.parse_args()
    if a.pause_ms < 0:
        p.error("--pause-ms must not be negative")
    if urllib.parse.urlparse(a.url).scheme != "http":
        p.error("--url must begin with http://; the server has no TLS")
    if a.play is not None and not (a.play.split() and shutil.which(shlex.split(a.play)[0])):
        p.error(f"no such player here: {a.play}; use --out, or name another after --play")
    for file in (a.out, a.takes):
        if file and file.exists():
            p.error(f"{file} is there already")
    if a.out and a.takes and a.out.resolve() == a.takes.resolve():
        p.error("--out and --takes are the same file")
    scene = json.loads(a.scene.read_text())
    for reference in (r for c in scene["characters"] for r in c["references"] if "file" in r):
        reference["data"] = base64.b64encode((a.scene.parent / reference.pop("file")).read_bytes()).decode()
    lines, pause = scene["lines"], bytes(RATE * a.pause_ms // 1000 * WIDTH)

    connection = http.client.HTTPConnection(urllib.parse.urlparse(a.url).netloc, timeout=300)
    try:
        connection.connect()
    except OSError as e:
        sys.exit(f"NO CONNECTION to {a.url}: {e}")
    try:
        response, wait = ask(connection, scene)
    except BrokenOff as e:
        sys.exit(f"INCOMPLETE: {e}; lines without an end: {list(range(len(lines)))}")

    listener, ends, size, done, broken, faults = Listener(wait), {}, [0] * len(lines), False, None, []
    sound_file, takes_file = create(a.out, a.takes)
    out = sound_file and wave.open(sound_file, "wb")
    if out:
        out.setparams((1, WIDTH, RATE, 0, "NONE", ""))
    player, blocks, playing = a.play and subprocess.Popen(shlex.split(a.play), stdin=subprocess.PIPE), queue.Queue(), None

    held = b""

    def hear(now, pcm, where):
        nonlocal playing, held
        listener.gets(now, pcm, where)
        if out and pcm is pause:
            held = pause  # the file gets it only with the sound that follows
        elif out:
            out.writeframes(held + pcm)
            held = b""
        if player:
            blocks.put(pcm)
            if not playing:
                playing = threading.Thread(target=play, args=(player, blocks, now + wait, faults), daemon=True)
                playing.start()

    try:
        for now, kind, i, what in said(response):
            # All pieces of a line come before its end, then the next line, and "done" is the last.
            if done or kind != "done" and (i != len(ends) or i >= len(lines)):
                raise BrokenOff(f"out of order: {kind} of line {i}" if kind != "done" else "out of order: done")
            if kind == "done":
                done = True
            elif kind == "sound":
                hear(now, what, f"{'inside' if size[i] else 'before'} line {i}")
                size[i] += len(what)
            else:
                ends[i], seconds = what, size[i] / WIDTH / RATE
                if kind == "take":
                    print(f"line {i}: {lines[i]['character']}, {seconds:.1f} s, seed {what['seed']}", flush=True)
                else:
                    word = "WAS CUT" if what["error"]["code"] == "cut" else "FAILED"
                    print(f"LINE {i} {word} after {seconds:.1f} s: {what['error']['message']}", file=sys.stderr)
                # A player gets the pause at once and not with the sound that follows: if that comes late, it plays the pause meanwhile.
                # Otherwise it would run dry, and the pause would come on top.
                if size[i] and pause and i + 1 < len(lines):
                    hear(now, pause, f"after line {i}")
    except BrokenOff as e:
        broken = e
    connection.close()
    if out:
        out.close()
        sound_file.close()
    why = {i: fault(x, lines[i]["input"], size[i]) for i, x in sorted(ends.items())}
    if takes_file:
        takes_file.write(json.dumps([{"line": i, "seed": ends[i]["seed"], **({"error": e} if e else {"redo": {"character": lines[i]["character"], "input": lines[i]["input"], "previous_take": ends[i]["take"]}})}
                                     for i, e in why.items()], indent=1).encode())
        takes_file.close()
    if player:
        blocks.put(None)
        if playing:
            playing.join()
        else:
            player.stdin.close()
        if status := player.wait():
            faults.append(f"the player ended with status {status}")
    print(f"longest silence: {listener.silence * 1000:.0f} ms {listener.where}".rstrip())
    missing = [i for i in range(len(lines)) if i not in ends]
    bad = [i for i, e in why.items() if e]
    if broken or not done or missing:
        what = broken or f"{'the end' if not done else 'an end'} of the answer is missing"
        print(f"INCOMPLETE: {what}; lines without an end: {missing}", file=sys.stderr)
    if bad:
        print(f"NOT ALL LINES ARE WHOLE: {bad}", file=sys.stderr)
    if faults:
        print(f"NOT PLAYED WHOLE: {', '.join(faults)}", file=sys.stderr)
    if broken or not done or missing or bad or faults:
        sys.exit(1)


if __name__ == "__main__":
    main()
