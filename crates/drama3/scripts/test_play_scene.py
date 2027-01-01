#!/usr/bin/env python3
"""play_scene.py against a small stand-in for the server. Standard library only, no model and no GPU.

  python3 -m unittest crates/drama3/scripts/test_play_scene.py
"""
import base64, http.server, json, os, pathlib, shlex, signal, socket, subprocess, sys, tempfile, threading, time, unittest, unittest.mock, wave

SCRIPT = pathlib.Path(__file__).with_name("play_scene.py")
sys.path.insert(0, str(SCRIPT.parent))
import play_scene

TENTH = 4410 * 2  # bytes of 0.1 s
ONE, TWO = b"\1\0" * 4096, b"\2\0" * 4096  # two frames each


def take(frames, text="One"):
    return {"input": text, "codes": [[1] * frames] * 10}


def sound(i, pcm):
    return {"line": i, "audio": base64.b64encode(pcm).decode()}


def end(i, frames=2, **more):
    return {"line": i, "seed": 2**64 - 1 - i, **({"waited_ms": 0, "take": take(frames, ("One", "Two")[i])} if not more else more)}


WHOLE = [sound(0, ONE), sound(0, TWO), end(0, 4), sound(1, TWO), end(1), {"done": True}]


class Answer(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass

    def do_POST(self):
        s = self.server
        s.asked = self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if s.head is not None:
            self.close_connection = True
            return self.wfile.write(s.head)
        self.send_response(s.status)
        if s.status != 200:
            body = json.dumps({"error": {"code": "busy", "message": "too few places"}}).encode()
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        self.send_header("x-fuego-play-after-ms", "250")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for x in s.says:
            if isinstance(x, float):
                time.sleep(x)
                continue
            data = x if isinstance(x, bytes) else json.dumps(x).encode() + b"\n"
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        if s.says[-1] == {"done": True}:
            self.wfile.write(s.ends)
        self.close_connection = True


class PlayScene(unittest.TestCase):
    def setUp(self):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answer)
        self.server.status, self.server.says, self.server.ends, self.server.head = 200, WHOLE, b"0\r\n\r\n", None
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = pathlib.Path(folder.name)
        (self.dir / "a.wav").write_bytes(b"a clip")
        (self.dir / "scene.json").write_text(json.dumps({"characters": [{"name": "A", "references": [{"file": "a.wav", "text": "Words."}]}],
                                                         "lines": [{"character": "A", "input": "One"}, {"character": "A", "input": "Two"}]}))

    def run_script(self, says=WHOLE, *more):
        self.server.says = says
        return subprocess.run([sys.executable, SCRIPT, self.dir / "scene.json", "--url", f"http://127.0.0.1:{self.server.server_port}", *more],
                              capture_output=True, text=True, timeout=60)

    def written(self):
        with wave.open(str(self.dir / "out.wav")) as w:
            self.assertEqual(w.getparams()[:3], (1, 2, 44100))
            return w.readframes(w.getnframes())

    def test_a_whole_scene_is_written_played_and_can_be_redone(self):
        copy = shlex.join([sys.executable, "-c", "import sys; open(sys.argv[1], 'wb').write(sys.stdin.buffer.read())", str(self.dir / "played")])
        r = self.run_script(WHOLE, "--out", self.dir / "out.wav", "--takes", self.dir / "takes.json", "--play", copy, "--pause-ms", "100")
        self.assertEqual((r.returncode, r.stderr), (0, ""))
        self.assertEqual(self.written(), ONE + TWO + bytes(TENTH) + TWO)
        self.assertEqual((self.dir / "played").read_bytes(), self.written())
        path, body = self.server.asked
        self.assertEqual((path, body["return"]), ("/v1/experimental/drama3/scenes", "stream"))
        self.assertEqual(body["characters"][0]["references"], [{"text": "Words.", "data": base64.b64encode(b"a clip").decode()}])
        takes = json.loads((self.dir / "takes.json").read_text())
        self.assertEqual(takes[0], {"line": 0, "seed": 2**64 - 1, "redo": {"character": "A", "input": "One", "previous_take": take(4)}})
        self.assertIn("is there already", self.run_script(WHOLE, "--takes", self.dir / "takes.json").stderr)

    def test_a_cut_and_a_failed_line_are_named(self):
        says = [sound(0, ONE), end(0, error={"code": "cut", "message": "at its limit"}), end(1, error={"code": "engine_error", "message": "no luck"}), {"done": True}]
        r = self.run_script(says, "--takes", self.dir / "takes.json")
        self.assertEqual(r.returncode, 1)
        for words in ("LINE 0 WAS CUT after 0.1 s: at its limit", "LINE 1 FAILED after 0.0 s: no luck", "NOT ALL LINES ARE WHOLE: [0, 1]"):
            self.assertIn(words, r.stderr)
        self.assertEqual([sorted(x) for x in json.loads((self.dir / "takes.json").read_text())], [["error", "line", "seed"]] * 2)

    def test_an_answer_that_breaks_off_is_incomplete(self):
        half = json.dumps(WHOLE[3]).encode()[:50]
        for says, missing in ((WHOLE[:-1], "[]"), (WHOLE[:3], "[1]"), (WHOLE[:3] + [half], "[1]"), ([WHOLE[0], WHOLE[2], WHOLE[-1]], "[1]")):
            with self.subTest(says=len(says)):
                r = self.run_script(says, "--out", self.dir / "out.wav")
                self.assertEqual(r.returncode, 1)
                self.assertIn("INCOMPLETE", r.stderr)
                self.assertIn(f"lines without an end: {missing}", r.stderr)
                self.assertTrue(self.written().startswith(ONE), "what came is kept")
                (self.dir / "out.wav").unlink()

    def test_an_answer_without_the_end_of_its_body_is_incomplete(self):
        self.server.ends = b""
        r = self.run_script(WHOLE, "--out", self.dir / "out.wav", "--takes", self.dir / "takes.json", "--pause-ms", "0")
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn("INCOMPLETE", r.stderr)
        self.assertEqual(self.written(), ONE + TWO + TWO, "what came is kept")
        self.assertEqual(len(json.loads((self.dir / "takes.json").read_text())), 2)

    def test_a_break_inside_the_last_empty_chunk_loses_nothing(self):
        for ends in (b"0", b"0\r", b"0\r\n", b"0\r\n\r"):
            with self.subTest(ends):
                self.server.ends = ends
                r = self.run_script(WHOLE, "--out", self.dir / "out.wav", "--pause-ms", "0")
                self.assertEqual((r.returncode, r.stderr), (0, ""))
                self.assertEqual(self.written(), ONE + TWO + TWO)
                (self.dir / "out.wav").unlink()

    def test_a_connection_that_breaks_before_the_first_line_is_incomplete(self):
        status, after, chunked = b"HTTP/1.1 200 OK\r\n", b"x-fuego-play-after-ms: 250\r\n", b"Transfer-Encoding: chunked\r\n"
        for head in (b"", b"HTTP/1.1", status, status + after[:12], status + chunked, status + chunked + after[:22], status + chunked + after[:23], status + after, status + after + chunked[:20],
                     status + after + chunked, b"HTTP/1.1 503 Busy\r\nContent-Length: 50\r\n\r\n{",
                     # Whole, but without chunks nobody could tell.
                     status + after + b"\r\n" + b"".join(json.dumps(x).encode() + b"\n" for x in WHOLE)):
            with self.subTest(head):
                self.server.head = head
                r = self.run_script(WHOLE, "--takes", self.dir / "takes.json")
                self.assertEqual(r.returncode, 1)
                self.assertRegex(r.stderr, r"^INCOMPLETE: .*; lines without an end: \[0, 1\]\n$")
                # If only the empty line behind the headers is missing, http.client does not say so, and the files are made.
                self.assertEqual((self.dir / "takes.json").exists(), head == status + after + chunked)
                (self.dir / "takes.json").unlink(missing_ok=True)
        with socket.create_server(("127.0.0.1", 0)) as s:
            nobody = s.getsockname()[1]
        r = self.run_script(WHOLE, "--url", f"http://127.0.0.1:{nobody}", "--takes", self.dir / "takes.json")
        self.assertEqual(r.returncode, 1)
        self.assertRegex(r.stderr, rf"^NO CONNECTION to http://127.0.0.1:{nobody}: .*refused\n$")
        self.assertFalse((self.dir / "takes.json").exists())

    def test_a_scene_that_is_refused_before_all_of_it_was_sent(self):
        connection, response = unittest.mock.Mock(), unittest.mock.Mock(status=413)
        response.read.return_value = b"too large"
        connection.request.side_effect = BrokenPipeError("half of it")
        connection.getresponse.return_value = response
        with self.assertRaisesRegex(SystemExit, "^REFUSED: 413 too large$"):
            play_scene.ask(connection, {})
        connection.getresponse.side_effect = ConnectionResetError("no answer")
        with self.assertRaisesRegex(play_scene.BrokenOff, "half of it"):
            play_scene.ask(connection, {})

    def test_the_player_has_the_pause_before_the_sound_that_follows(self):
        """Here that sound never comes. If it only came late, a player without the pause would run dry."""
        copy = shlex.join([sys.executable, "-c", "import sys; open(sys.argv[1], 'wb').write(sys.stdin.buffer.read())", str(self.dir / "played")])
        r = self.run_script(WHOLE[:3], "--out", self.dir / "out.wav", "--play", copy, "--pause-ms", "100")
        self.assertEqual(r.returncode, 1)
        self.assertEqual((self.dir / "played").read_bytes(), ONE + TWO + bytes(TENTH))
        self.assertEqual(self.written(), ONE + TWO, "a file ends with sound")

    def test_only_a_whole_line_gets_a_redo(self):
        """What ends line 0 with all its sound, or with other sound than the take has: the line gets an error, and no redo"""
        good, sounds = take(4)["codes"], WHOLE[:2]
        for what, code, sent, ended in (
                ("no sound", "bad_sound", [], take(4)), ("half of it", "bad_sound", sounds[1:], take(4)), ("too much", "bad_sound", sounds[:1] + sounds, take(4)),
                ("one sample less", "bad_sound", [sounds[0], sound(0, TWO[2:])], take(4)),
                ("no frame and no sound", "bad_take", [], take(0)), ("no list of codes", "bad_take", sounds, {"input": "One", "codes": None}),
                ("a short second codebook", "bad_take", sounds, {"input": "One", "codes": [good[0], good[1][:3], *good[2:]]}),
                ("nine codebooks", "bad_take", sounds, {"input": "One", "codes": good[:9]}), ("eleven", "bad_take", sounds, {"input": "One", "codes": good + good[:1]}),
                *((f"the code {v!r}", "bad_take", sounds, {"input": "One", "codes": [*good[:9], [1, 1, 1, v]]}) for v in (4096, -1, 1.5, 1.0, True, "1", None)),
                ("a codebook that is no list", "bad_take", sounds, {"input": "One", "codes": [*good[:9], "1111"]}),
                ("the text of another line", "bad_take", sounds, take(4, "Two")), ("a changed text", "bad_take", sounds, take(4, "One ")), ("a text that is none", "bad_take", sounds, take(4, 1)),
                ("no text", "bad_take", sounds, {"codes": good}), ("no codes", "bad_take", sounds, {"input": "One"}), ("a field that the server refuses", "bad_take", sounds, {**take(4), "seed": 1})):
            with self.subTest(what):
                (self.dir / "takes.json").unlink(missing_ok=True)
                r = self.run_script([*sent, end(0, waited_ms=5, take=ended), *WHOLE[3:]], "--takes", self.dir / "takes.json")
                self.assertEqual((r.returncode, r.stderr), (1, "NOT ALL LINES ARE WHOLE: [0]\n"))
                takes = json.loads((self.dir / "takes.json").read_text())
                self.assertEqual([sorted(x) for x in takes], [["error", "line", "seed"], ["line", "redo", "seed"]])
                self.assertEqual(takes[0]["error"]["code"], code)

    def test_the_longest_take_is_whole(self):
        self.assertIsNone(play_scene.fault({"take": take(4096)}, "One", 4096 * 4096))
        self.assertEqual(play_scene.fault({"take": take(4097)}, "One", 4097 * 4096)["code"], "bad_take")

    def test_a_record_that_is_none_of_the_four_forms_is_incomplete(self):
        """Each beside the good record that it was made of, which is taken"""
        piece, ended, failed = sound(1, TWO), end(1), end(1, error={"code": "cut", "message": "at its limit"})
        table = [(text, None) for text in (b"no JSON\n", b"\xff\n", b"\n", b"[]\n", b"1\n", b"null\n", b"{}\n", b"[" * 100_000 + b"\n", b'{"other": 1}\n', b'\xef\xbb\xbf{"done": true}\n', '{"done": true}'.encode("utf-16"))]
        table += [({**x, "more": 1}, x) for x in (piece, ended, failed, {"done": True})]
        table += [({k: v for k, v in x.items() if k != gone}, x) for x in (piece, ended, failed) for gone in x]
        table += [({**x, "line": v}, x) for x in (piece, ended, failed) for v in (-1, 1 << 64, True, 1.0, "1", None)]
        table += [({**x, "seed": v}, x) for x in (ended, failed) for v in (-1, 1 << 64, True, 1.0, "1", None)]
        table += [({**ended, "waited_ms": v}, ended) for v in (-1, 1 << 64, True, 1.0, "1", None)] + [({**failed, "waited_ms": 1}, failed)]
        table += [({**piece, "audio": v}, piece) for v in (None, 1, [], "A", "AA!A=", "\u00e4AAA", base64.b64encode(TWO + b"\0").decode())]
        table += [({**ended, **failed}, ended), ({**ended, **piece}, ended), ({**ended, "done": True}, ended), ({**piece, "done": True}, piece)]
        table += [({**ended, "take": v}, ended) for v in (None, [], "no", 1)]
        table += [({**failed, "error": v}, failed) for v in (None, [], "no", {}, {"code": "cut"}, {"message": "m"}, {"code": 1, "message": "m"}, {"code": "cut", "message": None},
                                                             {"code": "cut", "message": "m", "more": "m"}, ["code", "message"])]
        table += [({"done": v}, {"done": True}) for v in (False, 1, "true", None)]
        twice = [(x, name) for x in (piece, ended, failed, {"done": True}) for name in x]
        table += [(json.dumps(x).encode()[:-1] + b", " + json.dumps({name: x[name]}).encode()[1:] + b"\n", x) for x, name in twice]
        table += [(b'{"line": 1, "seed": 1, "error": {"code": "cut", "message": "a", "message": "a"}}\n', failed)]
        play_scene.record(json.dumps({**ended, "seed": (1 << 64) - 1}).encode())
        for bad, good in table:
            with self.subTest(bad if isinstance(bad, dict) else bad[:60]):
                with self.assertRaises((ValueError, TypeError, RecursionError)):
                    play_scene.record(bad if isinstance(bad, bytes) else json.dumps(bad).encode())
                if good:
                    play_scene.record(json.dumps(good).encode())
        # And the whole client, for one of each kind: what came before is kept, and nothing that comes later is taken.
        for what in (b"no JSON\n", b"[" * 100_000 + b"\n", {**ended, **failed}, {**piece, "line": True}, {**ended, "more": 1}):
            with self.subTest(what if isinstance(what, dict) else what[:60]):
                r = self.run_script(WHOLE[:3] + [what] + WHOLE[3:], "--out", self.dir / "out.wav", "--pause-ms", "100")
                self.assertEqual(r.returncode, 1, r.stderr)
                self.assertRegex(r.stderr, r"^INCOMPLETE: .*; lines without an end: \[1\]\n$")
                self.assertEqual(self.written(), ONE + TWO, "no pause for a line that did not come")
                (self.dir / "out.wav").unlink()

    def test_an_answer_out_of_its_order_is_broken(self):
        cut, done = end(0, error={"code": "cut", "message": "at its limit"}), WHOLE[-1]
        for what, says in (("a second end", [WHOLE[0], cut, *WHOLE[1:]]), ("a second end at once", WHOLE[:3] + WHOLE[2:]), ("sound after the end", WHOLE[:3] + WHOLE[:1] + WHOLE[3:]), ("a line too early", WHOLE[3:5] + WHOLE[:3] + [done]),
                           ("sound of the next line before the end", WHOLE[:2] + [WHOLE[3], WHOLE[2], WHOLE[4], done]), ("a line that was not asked for", WHOLE[:-1] + [sound(2, ONE), done]),
                           ("sound after done", WHOLE + [WHOLE[3], done]), ("done twice", WHOLE + [done])):
            with self.subTest(what):
                r = self.run_script(says)
                self.assertEqual(r.returncode, 1, r.stderr)
                self.assertIn("INCOMPLETE: out of order", r.stderr)

    def test_no_file_is_written_over(self):
        (self.dir / "link").symlink_to(self.dir)
        for takes in (self.dir / "out.wav", self.dir / "link" / "out.wav"):
            r = self.run_script(WHOLE, "--out", self.dir / "out.wav", "--takes", takes)
            self.assertTrue(r.returncode == 2 and "the same file" in r.stderr, r.stderr)
            self.assertFalse((self.dir / "out.wav").exists())
        # A file that comes after the options were checked, here because the scene is a pipe that is filled only then.
        for option, name in (("--out", "out.wav"), ("--takes", "takes.json")):
            with self.subTest(option):
                other = "--takes" if option == "--out" else "--out"
                os.mkfifo(self.dir / "pipe")
                p = subprocess.Popen([sys.executable, SCRIPT, self.dir / "pipe", "--url", f"http://127.0.0.1:{self.server.server_port}", option, self.dir / name,
                                      other, self.dir / "other"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
                self.addCleanup(p.kill)
                with open(self.dir / "pipe", "w") as pipe:  # opens once the script reads, after its checks
                    (self.dir / name).write_text("of somebody else")
                    pipe.write((self.dir / "scene.json").read_text())
                error = p.communicate(timeout=60)[1]
                self.assertTrue(p.returncode == 1 and "cannot create" in error, error)
                self.assertEqual((self.dir / name).read_text(), "of somebody else")
                self.assertFalse((self.dir / "other").exists(), "nothing is left behind")
                (self.dir / "pipe").unlink()
                (self.dir / name).unlink()

    def test_a_player_that_fails_or_ends_early_is_an_error(self):
        long = [sound(0, bytes(4096 * 100)), end(0, 100)] + WHOLE[3:]  # more than a pipe holds
        for what, says, code in (("fails at once", WHOLE, "raise SystemExit(3)"), ("fails at the end", WHOLE, "sys.stdin.buffer.read(); raise SystemExit(3)"),
                                 ("ends at once", WHOLE[:-1] + [2.0, WHOLE[-1]], "pass"), ("ends in the middle", long, "sys.stdin.buffer.read(1000)")):
            with self.subTest(what):
                r = self.run_script(says, "--out", self.dir / "out.wav", "--play", shlex.join([sys.executable, "-c", "import sys; " + code]), "--pause-ms", "0")
                self.assertEqual(r.returncode, 1, r.stderr)
                self.assertIn("NOT PLAYED WHOLE", r.stderr)
                self.assertTrue(self.written().endswith(ONE + TWO + TWO if says is not long else TWO), "the file is whole")
                (self.dir / "out.wav").unlink()

    def test_a_refused_scene_a_missing_player_and_an_address_with_tls(self):
        self.server.status = 503
        r = self.run_script()
        self.assertTrue(r.returncode == 1 and "REFUSED: 503" in r.stderr and "too few places" in r.stderr, r.stderr)
        r = self.run_script(WHOLE, "--play", "no-such-player")
        self.assertTrue(r.returncode == 2 and "no such player here" in r.stderr, r.stderr)
        r = self.run_script(WHOLE, "--url", "https://127.0.0.1:1")
        self.assertTrue(r.returncode == 2 and "must begin with http://" in r.stderr, r.stderr)

    def test_ctrl_c_ends_it_while_it_plays(self):
        self.server.says = [sound(0, ONE), 20.0, {"done": True}]
        # A shell can start a test with SIGINT ignored, and a child would inherit that.
        p = subprocess.Popen([sys.executable, SCRIPT, self.dir / "scene.json", "--url", f"http://127.0.0.1:{self.server.server_port}", "--play", "cat"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        self.assertEqual(p.stdout.read(1), ONE[:1], "it plays")
        p.send_signal(signal.SIGINT)
        self.assertNotEqual(p.wait(10), 0)

    def test_a_late_piece_is_reported(self):
        r = self.run_script(WHOLE[:3] + [1.5] + WHOLE[3:], "--pause-ms", "0")
        self.assertRegex(r.stdout.splitlines()[-1], r"^longest silence: [1-9]\d* ms before line 1$")

    def test_the_longest_silence(self):
        heard = play_scene.Listener(0.25)
        for now, where in ((10, "a"), (10.35, "b"), (10.5, "c"), (10.6, "d"), (10.9, "e")):
            heard.gets(now, bytes(TENTH), where)
        # Played from 10.25 on: a to 10.35, b to 10.45, c late by 0.05 to 10.6, d to 10.7, e late by 0.2.
        self.assertAlmostEqual(heard.silence, 0.2)
        self.assertEqual(heard.where, "e")
        heard.gets(10.9, bytes(TENTH), "f")
        self.assertEqual(heard.where, "e")


if __name__ == "__main__":
    unittest.main()
