#!/usr/bin/env python3
"""check_server.py against a small stand-in for the server: a right one passes, and one that leaves out what a check needs does not.
Standard library only, no model and no GPU.

  python3 -m unittest crates/drama3/scripts/test_check_server.py
"""
import base64, hashlib, http.server, io, json, pathlib, subprocess, sys, tempfile, threading, time, unittest, wave

SCRIPT = pathlib.Path(__file__).with_name("check_server.py")
COMMIT = "a" * 40
LINES, PLACES, FRAME = 12, 14, 4096
# The stand-in goes on when /health or an answer has shown what a check looks for, however slow the machine is. This many seconds
# are the most that it waits.
LIMIT = 30
CLIPS = {"0": (b"first clip", "First words."), "1": (b"second clip", "Second words.")}
# A word is a frame. Lines 1 and 2 are long enough to still speak when the scene comes.
SCENE = {
    "characters": {k: {"wav": f"{k}.wav", "text": text} for k, (_, text) in CLIPS.items()},
    "lines": [[str(i % 2), " ".join([f"{i}"] * (24 if i in (1, 2) else 6 + i % 3))] for i in range(LINES)],
}
ONE_STREAM = "streams speak one at a time, and other lines count a little longer than they speak"

SPEAKS_ON = "a line speaks on when its client leaves"
# The line is over before the first look at /health.
SPEAKS_ON_SHORT = f"{SPEAKS_ON}, and is over at once"
# The answer to a look at /health while the line speaks comes when the line is over.
LATE_HEALTH = "answers of /health come late"
SPEAKS_ON_LATE_HEALTH = f"{SPEAKS_ON}, and {LATE_HEALTH}"
# The line has left the counts of /health, and its last piece of sound comes this many seconds later.
LATE = 1
LATE_SOUND = "the last sound of the client that stays comes late"
SPEAKS_ON_LATE_SOUND = f"{SPEAKS_ON}, and {LATE_SOUND}"
# As in the server, a line that ends by itself gives its last frame one step before its end, and one that reaches its limit gives both in one
# step. Here the server sees that the client left only when every frame is made: between the two steps, if there are two.
SEEN_AFTER_THE_LAST_FRAME = f"{SPEAKS_ON}, until its last frame"
SPEAK_ON = (SPEAKS_ON, SPEAKS_ON_SHORT, SPEAKS_ON_LATE_HEALTH, SPEAKS_ON_LATE_SOUND, SEEN_AFTER_THE_LAST_FRAME)
NOT_COUNTED, COUNTED_TWICE, COUNTED_LATE = "a line that left is not counted", "a line that left counts twice", "a line that left counts only after the server was idle"
STAYS_COUNTED = "a line whose client stays counts as left"
NO_FIELD, NO_NUMBER = "/health has no `left`", "`left` in /health is no number"
STAYS_CUT, STAYS_SILENT = "the sound of the client that stays breaks off", "the client that stays gets silence of the right length"
OTHER_COMMIT = "the server is of another commit"
ALL_AT_THE_END, HEAD_FIRST = "a streamed scene comes in one go at its end", "a streamed scene sends its head at once and the rest at its end"
LINE_BY_LINE = "a streamed scene sends each line when it is whole"
CUT_IS_SILENT, SCENE_CUT_IS_SILENT = "a cut stream is silence of the right length", "a cut line of a streamed scene is silence of the right length"
OTHER_KIND = "a streamed scene has another content type"
# Seconds from the first sound of a streamed scene to the next.
FIRST_LINE = 1
LATE_LOOK = "the look at /health that shows the scene beside the streams is answered after the scene"


def references(*who):
    return [{"data": base64.b64encode(CLIPS[k][0]).decode(), "text": CLIPS[k][1]} for k in who]


def speech(text, voice, seed, heard=None):
    """Codes and sound of a line; other words, voices, seeds or earlier takes give others."""
    frames = [hashlib.sha256(json.dumps([text, voice, seed, heard, t]).encode()).digest() for t in range(len(text.split()))]
    return [[f[book] for f in frames] for book in range(10)], [f * (FRAME // len(f)) for f in frames]


def wav(sound):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, 44100, 0, "NONE", ""))
        w.writeframes(sound)
    return out.getvalue()


class StandIn(http.server.ThreadingHTTPServer):
    request_queue_size = 128
    daemon_threads = True

    def __init__(self, fault):
        super().__init__(("127.0.0.1", 0), Answer)
        self.fault, self.lock, self.one = fault, threading.Lock(), threading.Lock()
        self.speaking = self.waiting = self.left = self.deleted = 0
        self.was_cut, self.after_cut, self.streamed = False, 0, False
        self.lines_shown, self.streams_shown, self.scene_shown, self.scene_answered, self.refused, self.line_over, self.speaking_seen, self.idle_shown = (threading.Event() for _ in range(8))

    def handle_error(self, *_):
        pass  # clients that leave are part of the check

    def count(self, speaking=0, waiting=0, left=0):
        with self.lock:
            self.speaking += speaking
            self.waiting += waiting
            self.left += left


class Answer(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def send(self, status, body, kind="application/json", missing=0, **headers):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        for name, value in {"Content-Type": kind, "Content-Length": len(body) + missing, **headers}.items():
            self.send_header(name.replace("_", "-"), str(value))
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def do_GET(self):
        s = self.server
        with s.lock:
            shown = {s.lines_shown: s.speaking > 1, s.streams_shown: s.speaking > 1 and s.streamed, s.scene_shown: s.speaking > 1 and s.waiting > 1}
            answer = {"status": "ok", "engine": {"commit": COMMIT}, "speaking": s.speaking, "waiting": s.waiting, "left": s.left}
            leaving = s.after_cut == 2 and not s.deleted
        if s.fault == OTHER_COMMIT:
            answer["engine"]["commit"] = "b" * 40
        if s.fault == NO_FIELD:
            del answer["left"]
        elif s.fault == NO_NUMBER:
            answer["left"] = str(answer["left"])
        if leaving and answer["speaking"] and s.fault in (LATE_HEALTH, SPEAKS_ON_LATE_HEALTH):
            s.speaking_seen.set()
            s.line_over.wait(LIMIT)
        late = s.fault == LATE_LOOK and shown[s.scene_shown] and not s.scene_shown.is_set()
        if not late:
            self.send(200, answer)
        for event, is_shown in shown.items():
            if is_shown:
                event.set()
        if leaving and not answer["speaking"]:
            s.idle_shown.set()
        if late:
            s.scene_answered.wait(LIMIT)
            time.sleep(0.5)  # the script has the answer of the scene long before this one
            self.send(200, answer)

    def do_POST(self):
        sent = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        s = self.server
        if s.fault == ONE_STREAM and sent.get("stream") and not (s.was_cut or s.deleted or "max_new_tokens" in sent):
            with s.one:
                return self.line(sent)
        {"/v1/audio/speech": self.line, "/v1/experimental/drama3/scenes": self.scene, "/v1/experimental/drama3/voices/delete": self.delete}[self.path](sent)

    def delete(self, _):
        s = self.server
        s.deleted += 1
        # The script looked at the answer of the first deletion already.
        failed = s.fault == "deletions fail" and s.deleted > 1
        self.send(500 if failed else 200, {})

    def over(self, later=0, left=0):
        """The line speaks no longer. This comes before the client can see so, or a check could still find it speaking."""
        if self.speaks:
            self.speaks = False
            if later:
                threading.Timer(later, self.server.count, kwargs={"speaking": -1}).start()
            else:
                self.server.count(speaking=-1, left=left)

    def line(self, sent):
        s, stream = self.server, sent.get("stream", False)
        beside_scene = stream and s.deleted > 0
        measured = stream and s.was_cut and not s.deleted
        s.after_cut += measured
        # The same stream comes twice, and its client stays the first time.
        leaves = stream and not s.deleted and s.after_cut == 2
        self.stays, self.leaves = measured and s.after_cut == 1, leaves
        s.streamed |= stream
        s.was_cut |= stream and "max_new_tokens" in sent
        with s.lock:
            full = s.speaking >= PLACES
            s.speaking += not full
            crowded, together = s.speaking > LINES, s.speaking > 1
        if full:
            s.refused.set()
            return self.send(503, {}, Retry_After=2)
        self.speaks = True
        try:
            if (s.fault, True) in (("streams beside the scene are refused", beside_scene), ("the client that leaves is refused", leaves)):
                self.over()
                return self.send(503, {}, Retry_After=2)
            if s.fault == "a line fails":
                self.over()
                return self.send(500, {})
            _, sound = speech(sent["input"], sent["references"], sent["seed"])
            most = sent.get("max_new_tokens", len(sound))
            if stream:
                ends_early = beside_scene and s.fault == "streams end before the scene"
                if ends_early:
                    self.over()  # the check goes on after the first piece, and does not wait for the end
                shown = None if ends_early else s.scene_shown if beside_scene else s.streams_shown if together else None
                if s.fault == (STAYS_SILENT if measured else CUT_IS_SILENT) and most < len(sound):
                    sound = [bytes(len(f)) for f in sound]
                self.stream(sound, most, 0 if ends_early or (leaves and s.fault == SPEAKS_ON_SHORT) else 0.025, shown)
            elif most < len(sound):
                self.over()
                self.send(422, {"error": {"code": "cut"}})
            else:
                # After the last deletion come the requests that are more than the places.
                if s.deleted > 5 or s.scene_shown.is_set():
                    s.refused.wait(LIMIT)
                elif together:
                    s.lines_shown.wait(LIMIT)
                time.sleep(0.1)
                self.over(later=0.2 if together and s.fault == ONE_STREAM else 0)
                self.send(200, wav(b"".join(sound)), "audio/wav", missing=int(crowded and s.fault == "accepted answers break off"))
        finally:
            self.over()

    def stream(self, sound, most, pause, shown):
        """Goes on after the first piece when `shown` is set."""
        self.send_response(200)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.close_connection = True
        fault, gone = self.server.fault, False
        for t, frame in enumerate(sound[:most]):
            if t == 1 and shown:
                shown.wait(LIMIT)
            if t == 1 and self.leaves:
                self.until_the_client_left()
                if fault not in SPEAK_ON:
                    return self.drop()
                gone = True
            time.sleep(pause if t else 0)
            if self.stays and t == most - 1:
                if fault in (LATE_SOUND, SPEAKS_ON_LATE_SOUND):
                    self.over()
                    time.sleep(LATE)
                elif fault == STAYS_CUT:
                    return
            try:
                gone or self.wfile.write(b"%x\r\n%s\r\n" % (len(frame), frame))
            except OSError:
                return self.over(left=1)
        dropped = self.leaves and fault == SEEN_AFTER_THE_LAST_FRAME and most == len(sound)
        self.over(left=int(dropped or (self.stays and fault == STAYS_COUNTED)))
        if self.leaves:
            self.server.line_over.set()
        if most == len(sound) and not gone:
            self.wfile.write(b"0\r\n\r\n")

    def until_the_client_left(self):
        self.connection.settimeout(LIMIT)
        try:
            self.connection.recv(1)  # it sends nothing more, so this ends when it closes the connection
        except OSError:
            pass
        if self.server.fault in (LATE_HEALTH, SPEAKS_ON_LATE_HEALTH):
            self.server.speaking_seen.wait(LIMIT)

    def drop(self):
        """The line of a client that left ends early."""
        s = self.server
        self.over(left={NOT_COUNTED: 0, COUNTED_LATE: 0, COUNTED_TWICE: 2}.get(s.fault, 1))
        s.line_over.set()
        if s.fault == COUNTED_LATE:
            s.idle_shown.wait(LIMIT)
            s.count(left=1)

    def scene(self, sent):
        voices = {c["name"]: c["references"] for c in sent["characters"]}
        if self.server.fault == "a scene fails" and len(sent["lines"]) > 1:
            return self.send(500, {})
        beside_streams = self.server.speaking > 1
        self.server.count(waiting=len(sent["lines"]))
        if beside_streams:
            self.server.scene_shown.wait(LIMIT)
        else:
            time.sleep(0.15 if len(sent["lines"]) > 1 else 0)
        self.server.count(waiting=-len(sent["lines"]))
        made = []
        for line in sent["lines"]:
            heard = None if line.get("fresh") else line.get("previous_take")
            made.append((line["input"], *speech(line["input"], voices[line["character"]], line["seed"], heard)))
        if sent.get("return") == "lines":
            self.send(200, {"lines": [{"audio": base64.b64encode(wav(b"".join(sound))).decode(), "take": {"input": text, "codes": codes}} for text, codes, sound in made]})
            if beside_streams:
                self.server.scene_answered.set()
            return
        if sent.get("return") == "stream":
            return self.stream_scene([json.dumps(x).encode() + b"\n" for x in self.said(sent, made)], 0 if "max_new_tokens" in sent else FIRST_LINE)
        self.send(200, wav(bytes(44100 * sent["pause_ms"] // 1000 * 2).join(b"".join(sound) for _, _, sound in made)), "audio/wav")

    def stream_scene(self, said, takes):
        """Each word when it is there, unless the fault says otherwise"""
        fault = self.server.fault
        if fault == ALL_AT_THE_END:
            time.sleep(takes)
            return self.send(200, b"".join(said), "application/x-ndjson")
        self.send_response(200)
        self.send_header("Content-Type", "application/json" if fault == OTHER_KIND else "application/x-ndjson")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.close_connection = True
        if fault == LINE_BY_LINE:
            ends = [t for t, word in enumerate(said) if b'"audio"' not in word]
            said = [b"".join(said[a:b]) for a, b in zip([0, *(t + 1 for t in ends)], [t + 1 for t in ends])]
        for t, word in enumerate(said):
            if fault == LINE_BY_LINE or t == (0 if fault == HEAD_FIRST else 1):
                time.sleep(takes / 4 if fault == LINE_BY_LINE else takes)
            self.wfile.write(b"%x\r\n%s\r\n" % (len(word), word))
        self.wfile.write(b"0\r\n\r\n")

    def said(self, sent, made):
        """What a scene as a stream says"""
        fault, lines = self.server.fault, []
        for i, (text, codes, sound) in enumerate(made):
            most = sent.get("max_new_tokens", len(sound))
            end = {"take": {"input": text, "codes": codes}} if most >= len(sound) or fault == "cut lines of a streamed scene look complete" else {"error": {"code": "cut"}}
            if fault == "a streamed scene has other codes" and i == 5 and "take" in end:
                end = {"take": {"input": text, "codes": codes[::-1]}}
            silent = fault == "a streamed scene has other sound" or (fault == SCENE_CUT_IS_SILENT and most < len(sound))
            sound = [bytes(len(f)) for f in sound] if silent and i == 5 else sound
            lines.append([*({"line": i, "audio": base64.b64encode(f).decode()} for f in sound[:most]), {"line": i, "seed": sent["lines"][i]["seed"], **end}])
        if fault == "a streamed scene is out of order":
            lines[4:6] = lines[5:3:-1]
        return [x for line in lines for x in line] + [{"done": True}] * (fault != "a streamed scene has no end")


class CheckServer(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = pathlib.Path(d.name)
        self.program = self.dir / "program"
        self.program.mkdir()
        self.write(SCENE)
        for k, (clip, _) in CLIPS.items():
            (self.dir / f"{k}.wav").write_bytes(clip)
        for i, (who, text) in enumerate(SCENE["lines"]):
            self.record(f"{i:02}", text, 100 + i, who)
        self.record("two", SCENE["lines"][0][1], 100, "0", "1")

    def write(self, scene):
        (self.dir / "scene.json").write_text(json.dumps(scene))

    def record(self, name, text, seed, *who):
        (self.program / f"{name}.json").write_text(json.dumps({"text": text, "seed": seed, "codes": speech(text, references(*who), seed)[0]}))

    def run_script(self, fault=None, program=True, url=None):
        """Exit status, the names of the checks that failed, and the last line"""
        server = StandIn(fault)
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            command = [sys.executable, SCRIPT, "--url", url or f"http://127.0.0.1:{server.server_port}", "--revision", COMMIT, "--scene", self.dir / "scene.json", "--clips", self.dir]
            done = subprocess.run([*command, *(["--program", self.program] if program else [])], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
        finally:
            server.shutdown()
            thread.join()
            server.server_close()
        lines = done.stdout.strip().splitlines()
        return done.returncode, [l[4:].strip() for l in lines if l.startswith("FAIL ")], lines[-1]

    def assert_fails(self, fault, check):
        status, failed, last = self.run_script(fault)
        self.assertEqual((status, len(failed), last.split()[0]), (1, 1, "FAILED"), (failed, last))
        self.assertIn(check, failed[0])

    def assert_incomplete(self, left_out, **options):
        status, failed, last = self.run_script(**options)
        self.assertEqual((status, failed, last.split()[0]), (1, [], "INCOMPLETE"), last)
        self.assertIn(left_out, last)

    def test_a_right_server_passes_and_the_last_line_counts_the_lines(self):
        status, failed, last = self.run_script()
        self.assertEqual((status, failed), (0, []), last)
        self.assertRegex(last, "^ALL PASS .*12 lines, 12 of them against the program")

    def test_without_the_program_the_proof_is_incomplete(self):
        self.assert_incomplete("--program", program=False)

    def test_a_line_without_its_record_is_named(self):
        for i in (3, 7):
            (self.program / f"{i:02}.json").unlink()
        self.assert_incomplete("the program's codes of lines [3, 7]")

    def test_a_short_scene_is_named(self):
        self.write({**SCENE, "lines": SCENE["lines"][:4]})
        self.assert_incomplete("only 4 lines")

    def test_a_scene_without_lines_is_named(self):
        self.write({**SCENE, "lines": []})
        self.assert_incomplete("12 of 12 lines")

    def test_a_missing_record_of_two_clips_is_named(self):
        (self.program / "two.json").unlink()
        self.assert_incomplete("two.json")

    def test_a_single_character_is_named(self):
        self.write({"characters": {"0": SCENE["characters"]["0"]}, "lines": [["0", text] for _, text in SCENE["lines"]]})
        for i, (_, text) in enumerate(SCENE["lines"]):
            self.record(f"{i:02}", text, 100 + i, "0")
        self.assert_incomplete("without a second character")

    def test_a_character_without_a_line_is_named(self):
        self.write({**SCENE, "characters": {**SCENE["characters"], "2": SCENE["characters"]["0"]}})
        self.assert_incomplete("characters ['2'], which have no line")

    def test_answers_that_end_the_checks_early_are_a_failure_with_a_last_line(self):
        for fault, error in (("a line fails", "Error"), ("a scene fails", "KeyError: 'lines'")):
            status, failed, last = self.run_script(fault)
            self.assertEqual((status, last.split()[0]), (1, "FAILED"), (failed, last))
            self.assertIn("the checks came to their end", failed[-1])
            self.assertIn(error, last.split("left out: what comes after ")[1])

    def test_a_server_of_another_commit_is_a_failure_with_a_last_line(self):
        status, failed, last = self.run_script(OTHER_COMMIT)
        both = f"the server is of commit {'b' * 40}, not {COMMIT}"
        self.assertEqual((status, failed), (1, [f"the server is of the commit under test  {both}"]), last)
        self.assertRegex(last, f"^FAILED 1 .*{both}$")

    def test_what_is_missing_before_the_first_check_is_a_failure_with_a_last_line(self):
        def fails(error, **options):
            status, failed, last = self.run_script(**options)
            self.assertEqual((status, len(failed), last.split()[0]), (1, 1, "FAILED"), (failed, last))
            self.assertIn(error, last.split("left out: what comes after ")[1])
        # An address that cannot be read, and one where nobody answers.
        fails("ValueError", url="http://[")
        fails("Error", url="http://127.0.0.1:0")
        for file in ("1.wav", "scene.json"):
            (self.dir / file).unlink()
            fails(f"FileNotFoundError: [Errno 2] No such file or directory: '{self.dir / file}'")

    def test_inputs_that_are_there_but_empty_are_a_failure(self):
        for file, content, error in (("program/two.json", "{}", "KeyError: 'codes'"), ("program/two.json", "null", "TypeError"),
                                     ("program/03.json", "{}", "KeyError: 'text'"), ("scene.json", "{}", "KeyError: 'lines'")):
            with self.subTest(file=file, content=content):
                before = (self.dir / file).read_text()
                (self.dir / file).write_text(content)
                status, failed, last = self.run_script()
                (self.dir / file).write_text(before)
                self.assertEqual((status, len(failed), last.split()[0]), (1, 1, "FAILED"), (failed, last))
                self.assertIn(error, last)

    def test_a_line_without_codes_and_sound_is_a_failure(self):
        self.write({**SCENE, "lines": [["1", " "] if i == 3 else line for i, line in enumerate(SCENE["lines"])]})
        self.record("03", " ", 103, "1")
        self.assert_fails(None, "the sound has the length of the codes")

    def test_the_last_look_at_the_lines_counts_too(self):
        status, failed, last = self.run_script(LATE_LOOK)
        self.assertEqual((status, failed), (0, []), last)

    def test_lines_that_have_ended_are_not_counted_with_the_next(self):
        self.assert_fails(ONE_STREAM, "streamed together")

    def test_streams_beside_a_scene_have_to_speak(self):
        self.assert_fails("streams beside the scene are refused", "the streams spoke")

    def test_streams_beside_a_scene_must_not_end_before_it(self):
        self.assert_fails("streams end before the scene", "the streams spoke")

    def test_a_streamed_scene_has_the_right_lines_in_their_order(self):
        self.assert_fails("a streamed scene has other codes", "the codes of the line alone")
        self.assert_fails("a streamed scene has other sound", "the sound of the whole line")
        self.assert_fails("cut lines of a streamed scene look complete", "lines that are cut say so")
        self.assert_fails(SCENE_CUT_IS_SILENT, "have the sound of the same line uncut until there")
        for fault in ("a streamed scene is out of order", "a streamed scene has no end"):
            with self.subTest(fault=fault):
                status, failed, last = self.run_script(fault)
                self.assertEqual((status, len(failed), last.split()[0]), (1, 4, "FAILED"), (failed, last))

    def test_a_cut_stream_has_the_sound_of_its_line(self):
        self.assert_fails(CUT_IS_SILENT, "has the sound of the same stream uncut until there")

    def test_a_streamed_scene_has_to_come_while_it_is_made(self):
        for fault in (ALL_AT_THE_END, HEAD_FIRST):
            with self.subTest(fault=fault):
                status, failed, last = self.run_script(fault)
                self.assertEqual((status, len(failed), last.split()[0]), (1, 2, "FAILED"), (failed, last))
                self.assertIn("its first sound comes while line 0 is made", failed[0])
                self.assertIn("clearly before the answer ends", failed[1])
        self.assert_fails(LINE_BY_LINE, "its first sound comes while line 0 is made")

    def test_a_streamed_scene_has_its_content_type(self):
        self.assert_fails(OTHER_KIND, "the answer is application/x-ndjson  application/json")

    def test_every_deletion_has_to_succeed(self):
        status, failed, last = self.run_script("deletions fail")
        self.assertEqual((status, len(failed)), (1, 2), (failed, last))
        self.assertTrue(all("deletion" in f for f in failed), failed)

    def assert_leaving_fails(self, fault, reason):
        """For this reason and no other"""
        with self.subTest(fault=fault):
            status, failed, last = self.run_script(fault)
            self.assertEqual((status, last.split()[0]), (1, "FAILED"), (failed, last))
            self.assertEqual(len(failed), 1, failed)
            self.assertRegex(failed[0], f"^a client that leaves ends its line early  {reason}$")

    def test_a_client_that_leaves_must_have_been_served(self):
        self.assert_leaving_fails("the client that leaves is refused", "refused; `left` went from 0 to 0 with a client that leaves, not up by one")

    def test_a_line_must_not_speak_on_when_its_client_leaves(self):
        self.assert_leaving_fails(SPEAKS_ON, "`left` went from 0 to 0 with a client that leaves, not up by one")

    def test_early_or_late_answers_do_not_hide_a_line_that_speaks_on(self):
        for fault in (SPEAKS_ON_SHORT, SPEAKS_ON_LATE_HEALTH, SPEAKS_ON_LATE_SOUND):
            self.assert_leaving_fails(fault, "`left` went from 0 to 0 with a client that leaves, not up by one")

    def test_a_line_that_made_every_frame_is_not_one_that_ended_early(self):
        self.assert_leaving_fails(SEEN_AFTER_THE_LAST_FRAME, "`left` went from 0 to 0 with a client that leaves, not up by one")

    def test_a_line_too_short_for_a_limit_is_a_failure_with_a_reason(self):
        self.write({**SCENE, "lines": [[who, " ".join([f"{i}"] * 3)] for i, (who, _) in enumerate(SCENE["lines"])]})
        status, failed, last = self.run_script()
        self.assertEqual((status, last.split()[0]), (1, "FAILED"), (failed, last))
        self.assertIn("a client that leaves ends its line early  the longest line has 3 frames, too short for a limit below its length", failed)

    def test_a_right_server_may_answer_late(self):
        for fault in (LATE_HEALTH, LATE_SOUND):
            with self.subTest(fault=fault):
                status, failed, last = self.run_script(fault)
                self.assertEqual((status, failed, last.split("  ")[0]), (0, [], "ALL PASS"), last)

    def test_a_line_that_left_counts_once_and_before_the_server_is_idle(self):
        for fault, after in ((NOT_COUNTED, 0), (COUNTED_LATE, 0), (COUNTED_TWICE, 2)):
            self.assert_leaving_fails(fault, f"`left` went from 0 to {after} with a client that leaves, not up by one")

    def test_a_line_whose_client_stays_does_not_count_as_left(self):
        self.assert_leaving_fails(STAYS_COUNTED, "`left` went from 0 to 1 with a client that stays")

    def test_a_server_without_the_number_is_a_failure_with_a_reason(self):
        for fault in (NO_FIELD, NO_NUMBER):
            self.assert_leaving_fails(fault, "/health has no number `left`")

    def test_the_client_that_stays_has_to_get_every_frame_up_to_the_limit(self):
        self.assert_leaving_fails(STAYS_CUT, "the client that stays did not get 22 frames and then a stream that breaks off")

    def test_the_client_that_stays_has_to_get_the_sound_of_its_line(self):
        self.assert_leaving_fails(STAYS_SILENT, r"its sound is not that of the same stream uncut, difference 1\.0e\+00")

    def test_accepted_answers_have_to_come_to_their_end(self):
        self.assert_fails("accepted answers break off", "more requests than places")


if __name__ == "__main__":
    unittest.main()
