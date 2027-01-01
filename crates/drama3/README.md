# Drama 3 (`fuego-drama3`)

An experimental native engine for the Fish Audio Drama 3 speech model: text and voice clips in, audio codes and sound out. We use it for testing and evaluation. Where comments say "the reference", they mean the implementation we compare it with: SGLang-Omni with the published weights.

**Known limit:** the last frames of some takes differ from SGLang-Omni's, and for the lines described below the cause is not known; see [the last frame of a take](#the-last-frame-of-a-take). One known difference is the order of norm and rounding. A fault is repaired: for some weights cuBLASLt 13.1.1 rounds several times within one product when it writes BF16 and a part of the prompt has 16 to 96 rows. Such products are now rounded once (`src/once.rs`). Earlier takes and measurements can have this fault, if a part of their prompt had such a length. It is not shown that it causes the difference. No quality score has passed, and any statement about speed is provisional.

It is opt-in. A plain `cargo build` of Fuego compiles nothing of it, and no other crate depends on it.

Run it with nothing else on the GPU, no Fuego server either: separate programs cannot agree on the shared memory of a Spark. The weights alone take about 40 GB of it.

`SOURCES.md` lists what the code was made from and the licenses.

Maintainer: GitHub user [hsoerensen](https://github.com/hsoerensen).

## Weights

Weights are not included. They have their own license, the Fish Audio Community License; read it before you download or use them. The license of this repository applies to the code only. The converted codec file below stays under the Fish Audio license: whoever passes it on must include the license text and its notice.

- Model directory: `config.json`, `tokenizer.json`, `model.safetensors.index.json` and the 15 safetensors files of [`fishaudio/drama-3`](https://huggingface.co/fishaudio/drama-3) at revision `9718202c34c295af2c12a665b715f2669797a2c3`.
- Codec directory: written once from `codec.pth` of the same revision. The converter needs `torch` and `safetensors`, and gives the same bytes each time:

```bash
python3 crates/drama3/scripts/drama3_codec_to_safetensors.py codec.pth CODEC_DIR
```

The program uses local files only and never downloads any. `src/files.rs` lists name, size and SHA-256 of each. Before it loads any weights, it reads the files once and refuses a missing, cut short or changed one, and any weights file that is not in the list, with the file name, what was expected and the revision. The codec file is checked the same way. Do not change these directories while a program starts: the weights are opened again after the check. Another revision of the model needs a new list and a new comparison with the reference.

`fuego-bundle`, the loader for several models, could replace this check later. For this model it would have to take:

- many weight files, and tensors that are changed in memory before they go to the GPU;
- a `tokenizer.json` of 21 MB, handed to the program as checked: a bundle holds at most 1 MiB of configuration;
- links to the files, as the Hugging Face cache makes them: a bundle refuses links, this check follows them and hashes the content;
- a second set of weights that is not published in this form: `codec.pth` is converted first, so its list names the hash of the result and of the source.

## Build and test

On a DGX Spark with CUDA, from the repository root:

```bash
cargo build --release --locked -p fuego-drama3
cargo test --locked -p fuego-drama3
cargo test --locked -p fuego-drama3 -- --ignored --skip clips_get_the_codes_of_sglang --skip server::   # tests that need the GPU
```

Plain `cargo test`, and so CI, leaves out only the tests that need the GPU. It has all tests of the server: they wait for events, and where the server goes by the time they move its clock themselves, so a busy machine makes them slower. A test fails for its time only after seconds without progress, at the latest after 60 s for one event. Two of them run in a process of their own, which is why `--skip server::` stands above. A change to this crate needs the `--ignored` run in its proof. With another cuBLASLt than 13.1.1 `the_library_rounds_between_at_known_shapes_only` fails and names the version: the engine still rounds once, but prompts may get other bytes. These tests cover the sampler, the rounding of prompt products, kernels for several lines and parts of the codec; no test here checks the calculation of the model, or the codec as a whole. `clips_get_the_codes_of_sglang` needs clips and the codes SGLang-Omni made of them, which are not in this repository, so the command above leaves it out.

Without CUDA, for Rust types and pure logic only:

```bash
FUEGO_SKIP_CUDA=1 RUSTFLAGS="-C link-arg=-Wl,--unresolved-symbols=ignore-all" cargo test --locked -p fuego-drama3
```

## Commands

Every command takes `--model-dir DIR --request INPUT --out OUTPUT`.

| Command | From | To |
|---|---|---|
| `drama3-encode` | voice clip (WAV), codec directory | codes for a reference |
| `drama3` | request (JSON), model directory | codes |
| `drama3-wav` | codes, codec directory | WAV, and `OUTPUT.json` beside it |

```bash
target/release/fuego-drama3 drama3-encode --model-dir CODEC_DIR --request voice.wav --out voice.json
target/release/fuego-drama3 drama3 --model-dir MODEL_DIR --request request.json --out line.json
target/release/fuego-drama3 drama3-wav --model-dir CODEC_DIR --request line.json --out line.wav
```

A request, with paths relative to its own file:

```json
{
  "text": "<|speaker:0|> Good evening.",
  "references": [{"text": "<|speaker:0|> The words of the clip.", "codes": "voice.json"}],
  "seed": 7
}
```

`codes` names a file from `drama3-encode` or `drama3`. `drama3-encode` computes in float32. SGLang-Omni computes in BF16 when it serves, so most rows of its codes for the same clip differ. Optional fields: `temperature`, `top_p`, `top_k`, `greedy`, `max_new_frames`. `earlier_takes`, written like `references`, holds lines spoken before this one, oldest first: the model hears the text and the codes of each as earlier turns of the conversation, then speaks `text`. `--max-seq` sets the context of `drama3` (default 16384).

The file `drama3` writes records the request, the prompt rows the engine used, the settings and the result: frames, codes, and `finish_reason`, which is `stop` when the model chose the end token and `length` at the frame limit. It also names the version and commit of the program, the model revision its files were checked against, and the hash of every codes file it read. `made` is `redone` when `earlier_takes` holds one of exactly the same text, otherwise `alone`. The model may draw a code from 1024 to 4095 for the nine codebooks that have 1024 entries. As in the reference, the model hears that code and the codec takes the last entry; the record keeps the code as it was drawn, and `limited_codes` counts such codes if there are any. The record does not identify the program file or the clips; hash those yourself to compare takes. `drama3-wav` reads such a file, or any with the ten lists under `codes`; put the plain lists of `drama3-encode` under that name to hear them. It records the hashes of the codes, the codec and the WAV. A frame limit above 2048, or one that does not fit the context, is refused. Commands that write one output remove an earlier one at that path before they load anything, so a run that fails later leaves none behind. Commands that take requests read them first, because they name other inputs, and leave everything as it is if they cannot. An output path that is also an input, a file of the model or the codec included, is refused.

## The last frame of a take

In the last frame of a line, this engine and SGLang-Omni can give clearly different chances for a code. We looked at lines whose last frame has main code 0, the first of its ten codes; other frames were not part of this test. In such a frame the model may draw a code above 1023 for a codebook that has 1024 entries, and the codec takes it as 1023. We compared the chance of such a code in codebook 6 (counted from 0) with an exact calculation in FP64, with the same earlier frames for both engines. These are the model's chances before temperature, top-p and top-k, not the chances after them, from which a code is drawn.

**Example:** one line of 91 frames from our tests, picked because our server had refused the code drawn there. For its last frame the chance was 0.209 in FP64, 0.208 in SGLang-Omni and 0.339 in this engine.

- **How often:** in 47 other last frames of this kind, this engine was more than 0.05 from FP64 in 5 and SGLang-Omni in 1. All of these are among the 22 that were chosen because the chance in SGLang-Omni lay between 0.3% and 99.7%; in the other 25 it is practically zero. So this is no rate for speech in general.
- **With noise:** we repeated those 22 frames 16 times each, with small random changes of 0.3% inside the model. On average 3.5 of the 22 were off in this engine and 2.5 in SGLang-Omni. By the rules we had fixed before, that is undecided: it is neither shown nor ruled out that this engine is off more often. An earlier test of seven lines, three of them picked because this engine was off there, did find it off more often. Six of those seven lines are among the 22.
- **Version:** all of this was measured with `e3a1755`, an earlier, unpublished commit. These are not numbers of the published version. `f5e7cc4`, a later unpublished version without the repeated rounding, ran five of these lines once each: the example came out at 0.189 (exact 0.209), within our limit of 0.05, and another line was still off (0.433, exact 0.594). One run each does not show how often it happens. The cause in these lines is not known.
- **Sound:** a frame lasts 46 ms. We know of nobody who has listened to the difference, so it is not known whether one can hear it.
- **Exact recalculation:** `f5e7cc4` did not pass our direct test against FP64. It differs by more than the limit set before in 166 of about 298,000 places (one row in one block of the model, over five lines). By our rules none of them is explained. The test does not show whether any of this can be heard, or whether SGLang-Omni does better.

## Several lines at once

The library speaks up to 12 lines at once (`Drama3Batch`); one line at a time stays the default. A step makes one frame of every line and reads the weights once for all of them. Lines may start and leave at any step, each with its own voice, settings, seed and frame limit.

```rust
let voice = runner.voice(&prompt)?;                       // read once, shared by every line of this voice
let mut batch = Drama3Batch::new(runner, 12)?;            // 12 slots
let id = batch.admit(&voice, &prompt, params, max_frames)?;  // refuses another prompt's voice
for (id, out) in batch.step(PROMPT_TIME)? { /* StepOut::Frame, End, Cut, Fault or VoiceRead */ }
```

`admit_new_voice` speaks a prompt and keeps its voice for other lines; `take_voice` gives it after `StepOut::VoiceRead`, which comes right before what the first draw of the line gives, and not if that draw fails. `admit_voice` reads only a voice over the next steps while others speak; `StepOut::VoiceRead` says that `snapshot` can give it. `read_voices` reads several at once, equal ones once, and all lines wait for it. `admit_prompt` starts a line whose voice is not saved; it reads the whole prompt. While other lines speak, a step reads only a part of the waiting prompts, so a new line has its first frame some steps after it entered. The argument of `step` is the time for that; a caller whose streams have enough sound in advance can give more. Lines with a saved voice do not wait for voices that are being read. `BatchError` says whether the caller, a lack of room or the engine is the reason; numbers that are not finite end only their own line, with `StepOut::Fault`. A line is meant to get the same frames as alone, byte for byte, whoever speaks beside it. `drama3-batch-check` tests that with the real weights; a change to this crate names its result in the pull request. `Codec::decode_together` turns the next frames of up to 12 lines into sound in one call. There a line's bytes are not meant to depend on its neighbors either, but they are not those of the line alone: the matrix products round by the number of rows. A change to the batch or to the one-row passes needs `drama3-batch-check` in its proof:

```bash
target/release/fuego-drama3 drama3-batch-check --model-dir MODEL_DIR --request lines.json --out report.json --max-seq 4096
target/release/fuego-drama3 drama3-batch-bench --model-dir MODEL_DIR --codec-dir CODEC_DIR --request lines.json --out times.json --max-seq 4096
target/release/fuego-drama3 drama3-overlap-check --model-dir MODEL_DIR --codec-dir CODEC_DIR --request lines.json --out overlap.json --max-seq 4096
```

`lines.json` is a list of `drama3` requests. `drama3-batch-check` needs at least 12. Lines are counted from 0. The first 12 must have:

- exactly two voices, and at least four lines, line 3 not counted, with the voice of line 2;
- 2,049 to 2,560 prompt rows together, and at most 1,199 in line 0, at most 1,024 of them in its reference turn;
- a clip of at least 59 frames in each line; of several clips the first one counts.

It refuses any other list and names the limit. Some checks also need certain speech: two of the first 12 lines that draw again, a line 7 that ends by itself within 200 frames, a line 1 of at least 5 frames, a line 4 of at least 10, and one long line. If that is missing, the check fails and says at which point, although nothing may be wrong. Most checks use the first 12 lines. Each later line, however many there are, is made alone too and compared once, in a batch of 12: its frames, its end, and its states after 24 frames and before the last one, as far as it has them.

`drama3-batch-bench` needs at least one line, and a clip in each.

If nothing is wrong, `drama3-batch-check`, `drama3-overlap-check`, `drama3-parity`, `drama3-stream-check`, `drama3-codec-check` and `drama3-encode-check` end with `PASS`, what they compared and what they left out. They always leave something out. If an optional path was used, such as `--prompt-products joined`, `--bf16-encoder` or a command that ends in `-f32`, that line names it: it says nothing about the usual way.

- `drama3-batch-check`: the state after 24 frames of lines that have fewer. It cuts one line after its first frame itself.
- `drama3-overlap-check`: whether kernels of the engine and the codec ran at the same time. Equal results do not show that.
- `drama3-parity`: the reference's frames and logits. It writes its own beside them, for a comparison outside.
- `drama3-stream-check`: the blocks other than `upsample.1`, which it only writes to `blocks.json`. In every line and every way of cutting, the pieces may differ from the whole by 1e-5 at `upsample.1`, the last block in float32, and by 0.0068 in the sound. Both are the RMS of the difference over that of the whole, and a sound below -50 dB counts as -50 dB. That does not show a click of one sample, an error in the FP16 convolutions below 0.7% of the level, a larger one in a few frames, or whether the sound is right. Between the pieces and the whole, a fault in the attention window shows only in lines of 128 frames or more; if there is none, the last line says so. The streams that the check builds itself, with 130 frames of history, can show one too.
- `drama3-codec-check` and `drama3-encode-check`: whether samples and codes are right. They only check that results do not depend on earlier calls, and write them for a comparison outside. `drama3-encode-check` writes the output of each block only if its output directory has a directory `blocks`.

### Clip codes as SGLang-Omni gives them

The encoder's attention over 512 rows uses 76,800 bytes of static shared memory, more than the documented 48 KB. We checked that it runs with driver 580.196.07; with a driver that refuses it, reading a clip ends with an error.

The clip encoder computes in float32. A second mode rounds to BF16 as SGLang-Omni 4370faa does when it serves. It gave the same codes for 96 of 96 clips we compared, on an earlier, unpublished commit, `e3a1755`. It is off by default, and the normal build and the exact encoder need none of its parts. Its directory holds:

- `libfuego_drama3_bf16.so`, from `scripts/build_bf16_encoder.sh` of the same version of this repository; the program refuses any other,
- `cudnn/`, the libraries of cuDNN 9.24.0. They are NVIDIA's and under its license, and not part of Fuego: `pip install nvidia-cudnn-cu13==9.24.0.43` brings them in `nvidia/cudnn/lib`,
- `folded/model.safetensors`, from `scripts/drama3_fold_bf16.py` and `codec.pth`,
- `filters/model.safetensors`, from `scripts/drama3_bf16_filters.py`: the resampling of the usual sample rates.

It needs cuBLAS 13.1.1. If a part is missing or of another version, the start fails and names it; it never takes the exact encoder instead. Clips of 8, 11.025, 12, 16, 22.05, 24, 32, 44.1, 48 and 96 kHz are accepted, others refused. `drama3-encode-as-sglang --bf16-encoder DIR` encodes a directory of clips, `drama3-encode-cost --bf16-encoder DIR` measures both encoders in turns and needs the GPU alone.

## Server

```bash
target/release/fuego-drama3 serve --model-dir MODEL_DIR --codec-dir CODEC_DIR
curl -s http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' -o line.wav \
  -d "{\"input\": \"[calm] Good evening.\", \"references\": [{\"data\": \"$(base64 < voice.wav | tr -d '\n')\", \"text\": \"The words of the clip.\"}]}"
```

Options: `--bind` (default `127.0.0.1:8080`), `--slots` (lines that speak at once, 1 to 12, default 12), `--slots-while-streaming` (the same while one of them is a stream; default: 4, and all slots for a single streamed scene with enough sound in advance; a number set here limits which new lines begin; lines that speak already finish), `--queue` (requests that may wait, default 24), `--max-seq` (rows of one line, prompt and speech, default 4096), `--voice-minutes` (default 15, see below), `--bf16-encoder DIR` (clip codes as SGLang-Omni gives them, see above; default: the exact ones), `--prompt-products` (`per-piece`, the default, or `joined`, see below). `fuego-drama3 serve --help` prints the same options and defaults. Usage errors, including an unknown option, a missing value, a bad number, or omitted required directories, are refused before CUDA or model files load and end with exit code 2; runtime failures, including a directory that cannot be loaded, keep exit code 1. The server has no login and no TLS; keep it on a trusted network. Bound to this machine, it answers only requests for `localhost` or a loopback address, so that no web page can reach it under a name of its own; a proxy in front must send such a `Host`. A non-loopback bind prints `Warning: no login, no TLS, reachable from the network.` and reports only the port and network scope, not the address.

`POST /v1/audio/speech` speaks one text in one voice. The field names are those of SGLang-Omni.

| Field | |
|---|---|
| `input` | the text. The only speaker tag is `<|speaker:0|>` |
| `references` | up to 4 clips of the voice: `data` (WAV in base64: PCM16, PCM24 or float32, mono or stereo, at most 30 s and 12 MiB) and `text` (its words, required). Without it the model picks a voice |
| `response_format` | `wav` (default) or `pcm`: 16 bit, little endian, mono, 44.1 kHz |
| `stream` | with `pcm`: the sound as it is made. Needs HTTP/1.1. A player should start as long after the first sound as `x-fuego-play-after-ms` says, 250 ms |
| `seed`, `temperature`, `top_p`, `top_k` | as in a `drama3` request. The answer names the seed in `x-fuego-seed`. Seeds go up to 2^64 - 1, so read them as integers |
| `max_new_tokens` | the most frames, 46.4 ms each; up to 2048, the default |

Any other field is refused, and so are paths and URLs. `model`, `voice`, `speed`, `repetition_penalty` and `stream_format` are accepted only with the value that changes nothing. A request may have 32 MiB, a text 64 KiB.

**Experimental:** `POST /v1/experimental/drama3/scenes` speaks a scene, or one of its lines again. It may change without notice.

```json
{
  "characters": [{"name": "Brann", "references": [{"data": "...", "text": "The words of the clip."}]}],
  "lines": [{"character": "Brann", "input": "[whispering] Hold the gate.", "seed": 7}],
  "return": "lines"
}
```

- Up to 16 characters and 32 lines, and no more lines than the server has places (`--slots` and `--queue` together). Each line is made by itself with its character's clips, and lines are made together. `temperature`, `top_p`, `top_k` and `max_new_tokens` apply to all lines. If lines do not fit the model's context, the error names one: the first that is too long even without its character's clips, or if there is none, the first that is too long with them.
- `return`: `file` (default) is one WAV with `pause_ms` of silence between lines (default 300, at most 10000); a line that is cut or fails fails the scene, and the message names it. `lines` is JSON, one entry per line in order: `audio` (WAV in base64), `seed` and `take`, or `error`. `stream` gives the sound while it is made, see below.
- **Redo:** send the character and the one line, with the `take` of the earlier answer as `previous_take`. The new take hears the earlier one, which keeps it close; `"fresh": true` leaves it out, for a different performance. The server keeps no takes.

With `"return": "stream"` the answer is one JSON object on each line of text (`application/x-ndjson`), in the order of the scene:

```json
{"line": 0, "audio": "<a piece of the sound, base64, PCM as in /v1/audio/speech>"}
{"line": 0, "seed": 7, "waited_ms": 364, "take": {"input": "...", "codes": [[...]]}}
{"line": 1, "seed": 8, "error": {"code": "cut", "message": "..."}}
{"done": true}
```

All pieces of a line come before its end, and then the next line; the server makes later lines meanwhile and holds them back. A line that is cut or fails says so in its place, also after some of its sound was sent, and the others go on. The status is sent before the lines are made, so only a bad request or a full server has one of its own. Nothing more comes until the first sound, also if the scene has to wait long; `waited_ms` at the end of a line that was made, not of one that was cut or failed, says how long after the request that line began, as `x-fuego-waited-ms` does for a single one. Without `done` the answer is incomplete. If the client leaves, all lines of the scene end. There is no silence between lines, so `pause_ms` is refused; a player adds its own. The scene counts as a stream and needs HTTP/1.1: the rules for streams, see below, hold for its lines and for those of other requests until its last line is made, so all of it is ready later than with `file` or `lines`. A player should start 250 ms after the first piece, as `x-fuego-play-after-ms` says. **Silence is possible** before or early in a line whose voice is new if the lines before it are short, beside other requests, or on a slow network; `scripts/scene_gaps.py` measures it.

`scripts/play_scene.py` is an example client, standard library only: it writes such a scene to a WAV or gives it to a player while it is made, adds the pauses, and keeps the takes for a redo. The server may refuse a redo that has become too long for the model's context or too large for a request; the take is whole all the same.

Errors are JSON, `{"error": {"code", "message"}}`: 400 for a bad request, 413 for one that is too large, 422 with code `cut` for a line that reached its limit before the speech ended, 503 with `Retry-After` when all places are taken, 500 for the engine. A stream that is cut or fails breaks off without the end of its body, so clients must treat an incomplete body as an error. A connection ends when its client sends nothing of a request, or takes nothing of an answer, for 30 s; a slow client that goes on reading is not cut off. The body of a request must be complete within 10 minutes, or the answer is 408. A request that was refused before has its answer already, 415 or 503 for example; for it, only the reading of the rest of its body ends, at this limit at the latest.

The server keeps the 16 voices used last, and drops one that a waiting line needs only if there is no other. They are found only by their exact clips and transcripts, and listed nowhere. A saved voice starts to speak sooner, so whoever has the same clip and transcript can tell from the time that it was used lately. A voice leaves after `--voice-minutes` without use. **Experimental:** `POST /v1/experimental/drama3/voices/delete` with the same `references` removes it at once. Lines that were accepted before still speak, but do not save it again. The answer is the same whether the voice was there or not.

**Streams and playback:** a player should start 0.25 s after the first sound. The sound of a stream is equal to that of a whole line up to rounding in the codec, not byte for byte. While a stream speaks or waits, no more than `--slots-while-streaming` lines speak, and the others wait in the queue, because more do not keep up with playback. `/health` shows this number as `slots_while_streaming`, and in `slots_while_streaming_set` whether somebody set it. Without streams all slots are used.

If nobody set the number, there is one exception: a scene as a stream that speaks alone and has begun to play takes all slots, once the voices of its lines are read and no older request waits. It does not count as alone while another scene has begun and waits with none of its lines speaking. If more than four of its lines are at work, all go on only while the player has at least 0.5 s in advance, or more if a new voice of somebody else waits, or a clip that needs it and a slot is free; otherwise only the line that is played goes on and the others rest. This decides only which lines go on, not which get a slot: a line that rests keeps its own and says the same afterwards. Other requests get a place once fewer than four lines are at work, the older ones that wait have theirs, and their own voice is ready. If some lines of a scene are much longer than others, that can be some seconds later than with `--slots-while-streaming 4`. A new voice of another request is read only once a slot is free, so it can wait until a line of the scene ends.

A scene as a stream says the time after which a player should start in `x-fuego-play-after-ms`.

While lines of another request speak, streamed or not, a scene as a stream waits for its new voices before it begins, because one that is read later can leave the player without sound for a second or more. It keeps its place meanwhile. Its voices, and those of other requests that nobody hears yet, are read in the time that every stream has in advance beyond 0.75 s, in case the machine is slow for a moment. One at a time is read down to 0.25 s once it was held back for 5 s, or 7.5 s if it is that of a scene as a stream. One that is the only voice still to be read, and not that of a scene as a stream, is not held back. So if two or more such requests come at once beside listeners with little in advance, all of them begin some seconds later, the first too. A stream goes before an older request that is none, so that one can wait for as long as new streams with new voices keep coming. Later voices of a scene that is heard keep the 0.75 s too if others listen. If that time runs out, the scene begins once the new voices of its first six lines are read, and the others are read while it speaks. This waiting applies to its beginning only, and not to a scene that begins while no other request speaks or begins. It waits 7.5 s at most, and not for a voice that finds no memory to be kept, nor for more than four new voices beyond the 16 that the server keeps; so it takes no more memory for voices than other requests. It does not begin before an older stream whose voice is held back. If older requests have all places, it waits for them, by no fixed number of seconds: one line has at most 95 s of sound. The status and the head of the answer come at once, and then nothing until the first sound. Behind four long streams that were sent just before it, its first line came after about 13 to 15 s. A scene as a stream that has begun keeps a place for its next line, also before requests that came earlier, and two places while one of its lines that wait has a new voice; so another request can begin more than 10 s later. That is sure only beside one other scene: of three or more, one that got its place while it waited for its voices can begin in a place that another one keeps, and a line of that one then waits until somebody else ends. The voice of its next line is read first. If a scene began without all its voices, for example after the 7.5 s, or if lines of others have all places when its next line should begin, a silence before a later line stays possible. If its first line is shorter than a second and the next one has a new voice, the scene can be silent for most of a second when other requests come at that moment.

New lines are made ready only in the time that every stream has in advance beyond these 0.25 s, and in about 0.125 s of one step, by estimate, while somebody listens: a later start is better than a gap in a line that is playing. Of a scene as a stream only the line that is played now counts, not later ones that are held back, and a later line leaves a place for every earlier one that still waits. So a new voice may wait long beside streams, a saved one less; after 3 s no line with a saved voice overtakes it any more, except a line of a scene as a stream in a place that the scene keeps. `x-fuego-waited-ms` in the answer to a line says how long after the request it began, the reading of a new voice included. A line whose new voice is read together with its text begins only after its first draw, so the time includes the reading of the text, also in a later step, and that draw. So does `voice` in the log line of the server; if there was no memory to keep the voice, `voice` is 0 and that time is in `first frame`. A line with a saved voice, or whose voice was read before it had a place, begins before its first draw. Clips are encoded and sound is made on threads of their own, beside the steps; clips one at a time, and beside streams only when each of them has the time to spare. A whole line that is very long lets the sound of streams go first between its parts. Beside streams, up to 4 new voices are read together, a part in each step; a line that has a place reads its text in the same pass. In the log, the seconds and `first sound` of a line that was held back include that time.

What clients can make the server hold beside the engine is bounded: 512 connections, 512 MiB of bodies on their way, 4 requests read at a time, and 32 MiB for each place; about 2.3 GB with the default 36 places. That includes the sound of a streamed scene that is held back: a line has at most 95 s of it, and all lines keep their places until the whole answer is sent. A place is free again when the answer is sent and the work for it has ended.

With `--bf16-encoder` the server does not start if a part of that mode is missing, and a clip with a sample rate the mode does not have gets a 400. A server has one mode for as long as it runs, and saved voices are kept under the mode that made them. `clip_codes` in `/health` names it: `exact` or `sglang-omni-4370faa-bf16`.

If nobody speaks and nothing is streamed, new voices whose clips are ready wait for the clips of the other requests that are already there, so that one pass reads all of them. The wait ends 0.6 s after the first of these clips at the latest, and at once when a stream comes. It makes a group of lines end sooner, but **a line that is sent together with others gets its first sound later**. One new voice alone does not wait.

With `--prompt-products joined` the server multiplies the prompts of all waiting lines by a weight at once, so that new voices are read sooner. **It gives other bytes** than the default, but a line is still meant to have the same ones alone and in any company. That held for 15 of 15 prompts we tested, on an earlier, unpublished commit, `036a7e3`. It needs the algorithms that cuBLASLt 13.1.1 chooses; with any other the start fails and says which weight is affected. `prompt_products` in `engine`, in `/health` then says `joined-512`; for the default the field is missing. `drama3-batch-check` and `drama3-batch-bench` have the same option.

If the engine or a thread of the codec breaks, every request that needs it gets an error and `GET /health` answers 503; start the server again. `seconds_in_step` in `/health` says how long the engine is at the same step, or the codec at the same clip or sound if that is longer. It is under a second or two while they work; if it keeps growing, one of them hangs. `left` counts the lines since the start that were dropped after they had got a place to speak, also while their prompt was still read, and before the step that ends them, because nobody waited for them any more: their client left or read nothing for too long, or another line of their scene, asked for as one file, was cut or failed.

`previous_take` takes codes beyond their codebook too, and the log line counts them.

A change to the server needs `scripts/check_server.py` against the real weights in its proof; the script says how. It compares the sound that comes back, and the codes where an answer has them: only a scene with `"return": "lines"` or `"stream"` does. For a streamed line it compares only the sound, up to rounding; `drama3-batch-check` compares the codes of lines together with those alone. The last line of the script has to begin with `ALL PASS`: without `--program`, or if one of the 12 lines or its record is missing, it is `INCOMPLETE`, names what was left out, and the exit status is 1. `scripts/scene_gaps.py` measures whether a scene as a stream can be played while it is made. `python3 -m unittest crates/drama3/scripts/test_check_server.py` tests the script itself against a small stand-in for the server, without a model or a GPU.

`drama3-prompt`, `drama3-parity`, `drama3-bench`, `drama3-codec-check`, `drama3-stream-check` and `drama3-encode-check` are for development; `src/commands.rs` describes their inputs.
