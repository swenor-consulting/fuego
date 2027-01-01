//! `fuego-drama3 serve`: speech over HTTP.
//!
//! A request is checked completely before it may wait. One thread owns the engine (`worker`) and
//! requests send it lines. Beside it one thread reads clips and one makes sound (`sound`), which goes straight to the
//! request. Logs name no text, clip or voice.
//!
//! What a client can make the server hold is bounded:
//! - connections, and how long they may be idle (`connection`);
//! - bodies on their way, by their bytes together;
//! - requests that are read at the same time (`PARSERS`);
//! - lines, by `slots + queue` places. A complete request takes one, a scene one for each line, and gives it back
//!   when its answer is sent and all work for it has ended, also if the client has left.

mod clips;
mod connection;
mod gather;
mod request;
mod sound;
#[cfg(test)]
mod tests;
mod worker;

use crate::commands::{load_tokenizer, MAX_NEW_FRAMES};
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{header, StatusCode, Version};
use axum::middleware::{from_fn, from_fn_with_state, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use fuego_drama3::codec::{limited_codes, pcm16, wav_header, wav_pcm16, Clip, ClipEncoder, ClipMode, ClipSamples, Codec, CodecFile, StreamState, SAMPLE_RATE};
use fuego_drama3::{build_prompt, SpokenPart, BatchError, Drama3Batch, Drama3Config, Drama3Runner, Frame, JoinedPrompts, LineId, Prompt, SamplerParams, Snapshot, StepOut, MAX_LINES, NUM_CODEBOOKS};
use fuego_drama3::record::codebooks;
use clips::Clips;
use connection::{pieces, whole, Conn, Connections, Held, Piece, Place};
use request::{Context, Cutting, Delivery, Line};
use serde_json::json;
use sound::{Codes, Decoder};
use std::sync::atomic::Ordering;
use std::sync::{mpsc, Arc};
use std::net::SocketAddr;
use std::time::Duration;
use tokio::sync::{mpsc as channel, oneshot, OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinSet;
use tokio::time::Instant;
use worker::{Ask, Engine, Finished, Job, Load, Reply, Turn, Waits};

/// For a client that sends nothing of its request, or takes nothing of its answer.
const IDLE: Duration = Duration::from_secs(30);
/// Requests read at the same time: each may need several times the memory of its body for a moment.
const PARSERS: usize = 4;
/// What a place needs at most, in bytes: four clips of 30 s, or 95 s of sound in one form while the next is made.
#[cfg(test)]
const PLACE_BYTES: usize = 32 << 20;
/// Saved voices leave after this many minutes without use.
const VOICE_MINUTES: usize = 15;
/// Lines that speak at once while one of them is a stream. More fall behind playback.
const BESIDE_STREAMS: usize = 4;
const RETRY_AFTER_SECONDS: &str = "2";

#[derive(Clone, Debug)]
pub struct ApiError { status: StatusCode, code: &'static str, message: String }

impl ApiError {
    fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self { status, code, message: message.into() }
    }

    fn busy(message: &str) -> Self {
        Self::new(StatusCode::SERVICE_UNAVAILABLE, "busy", message)
    }

    fn stopped() -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "engine_error", "the engine has stopped")
    }

    fn json(&self) -> serde_json::Value {
        json!({"code": self.code, "message": self.message})
    }

    /// A line without its end is an error, so that nobody takes it for the whole line.
    fn cut(frames: usize) -> Self {
        Self::new(StatusCode::UNPROCESSABLE_ENTITY, "cut", format!("the line was cut at its limit of {frames} frames before the speech ended"))
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut r = (self.status, Json(json!({"error": self.json()}))).into_response();
        if self.status == StatusCode::SERVICE_UNAVAILABLE {
            r.headers_mut().insert(header::RETRY_AFTER, header::HeaderValue::from_static(RETRY_AFTER_SECONDS));
        }
        r
    }
}

#[derive(Clone)]
struct Server {
    asks: mpsc::Sender<Ask>,
    places: Arc<Semaphore>,
    all_places: usize,
    bodies: Arc<Semaphore>,
    parsers: Arc<Semaphore>,
    idle: Duration,
    /// Bound to this machine only.
    is_local: bool,
    cx: Arc<Context>,
    load: Arc<Load>,
    slots: usize,
    beside_streams: Option<usize>,
}

fn ms(t: Duration) -> f64 {
    t.as_secs_f64() * 1e3
}

/// One accepted request until its answer is complete.
struct Open {
    text: String,
    seed: u64,
    from: channel::UnboundedReceiver<Reply>,
    /// What the model made, once the line is complete.
    frames: Vec<Frame>,
    started: Instant,
    /// After `started`, which is when the engine was asked.
    first_sound: Option<Duration>,
    /// For a place, before the engine began.
    waited: Duration,
    place: Arc<OwnedSemaphorePermit>,
}

impl Open {
    /// The whole sound of a complete line.
    async fn all(&mut self) -> Result<Vec<f32>, ApiError> {
        let mut sound = Vec::new();
        while let Some(piece) = self.next().await? {
            // There is only one, unless the line is streamed.
            if sound.is_empty() { sound = piece } else { sound.extend(piece) }
        }
        Ok(sound)
    }

    /// The next piece of sound, or None when the line is complete.
    async fn next(&mut self) -> Result<Option<Vec<f32>>, ApiError> {
        let mut reply = self.from.recv().await;
        if let Some(Reply::Begins(waited)) = reply {
            self.waited = waited;
            reply = self.from.recv().await;
        }
        match reply {
            Some(Reply::Begins(_)) => unreachable!("a line begins once"),
            Some(Reply::Sound(sound)) => {
                self.first_sound.get_or_insert(self.started.elapsed());
                Ok(Some(sound))
            }
            Some(Reply::Done(made)) => self.complete(*made).map(|_| None),
            Some(Reply::Failed(e)) => {
                eprintln!("serve: a line failed after {:.2} s: {}", self.started.elapsed().as_secs_f64(), e.message);
                Err(e)
            }
            None => Err(ApiError::stopped()),
        }
    }

    fn complete(&mut self, made: Finished) -> Result<(), ApiError> {
        let (frames, ended) = (made.frames.len(), made.ended);
        eprintln!(
            "serve: {frames} frames in {:.2} s, {}, up to {} lines together; waited {:.0} ms, clips {:.0}, voice {:.0}, first frame {:.0}, first sound {:.0}{}",
            self.started.elapsed().as_secs_f64(), if ended { "complete" } else { "cut" }, made.largest_batch,
            ms(made.times.waited), ms(made.times.encoder), ms(made.times.voice), ms(made.times.first_frame), ms(self.first_sound.unwrap_or_default()),
            match limited_codes(&made.frames) { 0 => String::new(), 1 => "; 1 code beyond its codebook".into(), n => format!("; {n} codes beyond their codebook") }
        );
        self.frames = made.frames;
        if ended { Ok(()) } else { Err(ApiError::cut(frames)) }
    }
}

/// The places of one request.
struct Places { all: Arc<Semaphore>, most: usize, held: OwnedSemaphorePermit }

impl Places {
    fn first(server: &Server) -> Result<Self, ApiError> {
        let held = Self::take(&server.places, 1)?;
        Ok(Self { all: server.places.clone(), most: server.all_places, held })
    }

    fn take(all: &Arc<Semaphore>, n: usize) -> Result<OwnedSemaphorePermit, ApiError> {
        all.clone().try_acquire_many_owned(n as u32).map_err(|_| ApiError::busy("too few places are free; try again later"))
    }

    /// Makes them `n` together.
    fn grow(&mut self, n: usize) -> Result<(), ApiError> {
        if n > self.most {
            return Err(ApiError::new(StatusCode::BAD_REQUEST, "invalid_request", format!("{n} lines; this server takes at most {} at once", self.most)));
        }
        self.held.merge(Self::take(&self.all, n - self.held.num_permits())?);
        Ok(())
    }

    fn one(&mut self) -> Arc<OwnedSemaphorePermit> {
        Arc::new(self.held.split(1).expect("one place for each line"))
    }
}

impl Server {
    /// Gives a line to the engine.
    fn open(&self, line: Line, streamed: bool, turn: Option<Turn>, place: Arc<OwnedSemaphorePermit>) -> Result<Open, ApiError> {
        let (reply, from) = channel::unbounded_channel();
        let (text, seed) = (line.text.clone(), line.params.seed);
        let job = Job { line, stream: streamed, turn, sent: Instant::now(), keep_voice: true, _place: place.clone(), reply, asks: self.asks.clone() };
        self.asks.send(Ask::Speak(job)).map_err(|_| ApiError::stopped())?;
        Ok(Open { text, seed, from, frames: Vec::new(), started: Instant::now(), first_sound: None, waited: Duration::ZERO, place })
    }
}

/// Reads a request and has `parse` check it, away from the threads that serve the others. What the request holds
/// goes along, because that work goes on when the client leaves.
async fn read<T: Send + 'static>(
    server: &Server, request: Request, parse: impl FnOnce(&[u8], &Context, &mut Places) -> Result<T, ApiError> + Send + 'static,
) -> Result<(T, Places), ApiError> {
    let body = connection::read_body(request, &server.bodies, server.idle).await?;
    let mut places = Places::first(server)?;
    let turn = server.parsers.clone().acquire_owned().await.expect("never closed");
    let cx = server.cx.clone();
    tokio::task::spawn_blocking(move || {
        let (_turn, mut body) = (turn, body);
        let parsed = parse(&body.bytes, &cx, &mut places);
        body.bytes = Vec::new();
        parsed.map(|p| (p, places))
    }).await.map_err(|_| ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "internal", "the request could not be read"))?
}

/// A complete answer.
fn answer(kind: &str, mut head: Vec<(&'static str, String)>, parts: Vec<Vec<u8>>, places: Vec<Place>) -> Response {
    let (body, bytes) = whole(parts);
    head.push(("content-length", bytes.to_string()));
    respond(kind, head, body, places)
}

/// `places` are free again when the answer is sent.
fn respond(kind: &str, head: Vec<(&'static str, String)>, body: Body, places: Vec<Place>) -> Response {
    let mut response = Response::new(body);
    response.extensions_mut().insert(Held(places));
    for (name, value) in head.into_iter().chain([("content-type", kind.to_string())]) {
        response.headers_mut().insert(name, value.parse().expect("header values here are plain ASCII"));
    }
    response
}

async fn speech(State(server): State<Server>, request: Request) -> Result<Response, ApiError> {
    let version = request.version();
    let ((line, delivery), mut places) = read(&server, request, |body, cx, _| request::parse(body, cx)).await?;
    let streamed = delivery == Delivery::Stream;
    can_stream(streamed, version)?;
    let mut open = server.open(line, streamed, None, places.one())?;
    let mut head = vec![("x-fuego-seed", open.seed.to_string())];
    if !streamed {
        let sound = open.all().await?;
        head.push(("x-fuego-waited-ms", open.waited.as_millis().to_string()));
        return Ok(match delivery {
            Delivery::Wav => answer("audio/wav", head, vec![wav_pcm16(&sound, SAMPLE_RATE)], vec![open.place]),
            _ => answer("audio/pcm", head, vec![pcm16(&sound)], vec![open.place]),
        });
    }
    // Errors before the first sound still get their own status.
    let first = open.next().await?;
    head.push(("x-fuego-play-after-ms", worker::RESERVE.as_millis().to_string()));
    head.push(("x-fuego-waited-ms", open.waited.as_millis().to_string()));
    let (to, body) = pieces();
    let places = vec![open.place.clone()];
    tokio::spawn(send_sound(open, first, to));
    Ok(respond("audio/pcm", head, body, places))
}

fn can_stream(streamed: bool, version: Version) -> Result<(), ApiError> {
    if streamed && version < Version::HTTP_11 {
        return Err(ApiError::new(StatusCode::BAD_REQUEST, "invalid_request", "stream needs HTTP/1.1: before it, a client cannot tell a complete answer from one that broke off"));
    }
    Ok(())
}

/// Experimental: lines of several characters, spoken together, or one of them again.
async fn scene(State(server): State<Server>, request: Request) -> Result<Response, ApiError> {
    let version = request.version();
    let ((lines, cutting), mut places) = read(&server, request, |body, cx, places| request::parse_scene(body, cx, |n| places.grow(n))).await?;
    let streamed = matches!(cutting, Cutting::Stream);
    can_stream(streamed, version)?;
    let mut open = Vec::new();
    let turns = Turn::of_all(lines.len());
    for (line, turn) in lines.into_iter().zip(turns) {
        open.push(server.open(line, streamed, streamed.then_some(turn), places.one())?);
    }
    let seeds: Vec<_> = open.iter().map(|o| o.seed).collect();
    match cutting {
        Cutting::File { pause_ms } => {
            // All lines at once, so that the first error ends the others.
            let mut making = JoinSet::new();
            for (i, mut o) in open.into_iter().enumerate() {
                making.spawn(async move { (i, o.all().await.map(|sound| (pcm16(&sound), o.place))) });
            }
            let mut made: Vec<_> = seeds.iter().map(|_| None).collect();
            while let Some(line) = making.join_next().await {
                let (i, sound) = line.map_err(|_| ApiError::stopped())?;
                made[i] = Some(sound.map_err(|e| ApiError { message: format!("lines.{i}: {}", e.message), ..e })?);
            }
            let (sounds, held): (Vec<_>, Vec<_>) = made.into_iter().flatten().unzip();
            let pause = SAMPLE_RATE as usize * pause_ms as usize / 1000;
            let mut parts = vec![Vec::new()];
            for sound in sounds {
                if parts.len() > 1 {
                    parts.push(vec![0; pause * 2]);
                }
                parts.push(sound);
            }
            parts[0] = wav_header(parts.iter().map(Vec::len).sum::<usize>() / 2, SAMPLE_RATE);
            let head = vec![("x-fuego-seed", seeds.iter().map(u64::to_string).collect::<Vec<_>>().join(","))];
            Ok(answer("audio/wav", head, parts, held))
        }
        Cutting::Lines => {
            let mut parts = Vec::new();
            for (i, o) in open.iter_mut().enumerate() {
                let input = std::mem::take(&mut o.text);
                let mut line = match o.all().await {
                    // One form at a time.
                    Ok(sound) => {
                        let wav = wav_pcm16(&sound, SAMPLE_RATE);
                        drop(sound);
                        let audio = base64::encode(&wav);
                        drop(wav);
                        json!({"audio": audio, "take": {"input": input, "codes": codebooks(&o.frames)}})
                    }
                    // The other lines are still good.
                    Err(e) => json!({"error": e.json()}),
                };
                line["seed"] = json!(seeds[i]);
                parts.push(if i == 0 { b"{\"lines\":[".to_vec() } else { b",".to_vec() });
                parts.push(line.to_string().into_bytes());
            }
            parts.push(b"]}".to_vec());
            Ok(answer("application/json", Vec::new(), parts, open.into_iter().map(|o| o.place).collect()))
        }
        Cutting::Stream => {
            let (to, body) = pieces();
            // What is held back counts with the place of its line, so all are kept until the answer is sent.
            let held = open.iter().map(|o| o.place.clone()).collect();
            tokio::spawn(send_scene(open, to));
            Ok(respond("application/x-ndjson", vec![("x-fuego-play-after-ms", worker::RESERVE.as_millis().to_string())], body, held))
        }
    }
}

/// Experimental: forgets a voice. The answer does not tell whether it was saved.
async fn delete_voice(State(server): State<Server>, request: Request) -> Result<Response, ApiError> {
    let (voice, places) = read(&server, request, |body, cx, _| request::parse_voice(body, cx)).await?;
    let (done, is_done) = oneshot::channel();
    server.asks.send(Ask::Delete { voice, done, _places: places.held }).map_err(|_| ApiError::stopped())?;
    is_done.await.map_err(|_| ApiError::stopped())?;
    Ok(Json(json!({"status": "not saved"})).into_response())
}

/// Sends a stream piece by piece. Only a complete line gives `End`; without it the connection breaks off.
/// Returning early drops `open`, which frees the slot. The place stays with the answer (`Held`).
async fn send_sound(mut open: Open, first: Option<Vec<f32>>, to: channel::Sender<Piece>) {
    let mut sound = first;
    while let Some(piece) = sound {
        if to.send(Piece::Sound(pcm16(&piece))).await.is_err() {
            return;
        }
        sound = tokio::select! {
            next = open.next() => match next {
                Ok(next) => next,
                Err(_) => return,
            },
            _ = to.closed() => return,
        };
    }
    let _ = to.send(Piece::End).await;
}

/// What a scene as a stream says. Only `written` knows its form.
enum Said<'a> { Sound(&'a [f32]), Made(&'a Open), Failed(&'a Open, &'a ApiError) }

/// One JSON object on a line of text, about line `i` of the scene; None is the end of the scene.
fn written(said: Option<(usize, Said)>) -> Vec<u8> {
    let object = match said {
        Some((i, Said::Sound(sound))) => json!({"line": i, "audio": base64::encode(pcm16(sound))}),
        Some((i, Said::Made(o))) => json!({"line": i, "seed": o.seed, "waited_ms": o.waited.as_millis() as u64, "take": {"input": o.text, "codes": codebooks(&o.frames)}}),
        Some((i, Said::Failed(o, e))) => json!({"line": i, "seed": o.seed, "error": e.json()}),
        None => json!({"done": true}),
    };
    format!("{object}\n").into_bytes()
}

/// Sends the lines in their order. What later ones have ready waits in their channels. Returning early drops all that
/// are left, which frees their slots. The places stay with the answer (`Held`).
async fn send_scene(open: Vec<Open>, to: channel::Sender<Piece>) {
    for (i, mut line) in open.into_iter().enumerate() {
        loop {
            let next = tokio::select! {
                next = line.next() => next,
                _ = to.closed() => return,
            };
            let said = match &next {
                Ok(Some(sound)) => Said::Sound(sound),
                Ok(None) => Said::Made(&line),
                // The other lines are still good.
                Err(e) => Said::Failed(&line, e),
            };
            if to.send(Piece::Sound(written(Some((i, said))))).await.is_err() {
                return;
            }
            if !matches!(next, Ok(Some(_))) {
                break;
            }
        }
    }
    if to.send(Piece::Sound(written(None))).await.is_ok() {
        let _ = to.send(Piece::End).await;
    }
}

/// A web page can have its own name lead to this machine and then read answers. A server that is bound to this
/// machine only is therefore asked for by a name of this machine, or by none.
async fn known_host(State(server): State<Server>, request: Request, next: Next) -> Response {
    let host = request.uri().authority().map(|a| a.as_str())
        .or_else(|| request.headers().get(header::HOST).map(|v| v.to_str().unwrap_or("?")));
    if server.is_local && host.is_some_and(|h| !is_this_machine(h)) {
        return ApiError::new(StatusCode::FORBIDDEN, "unknown_host", "this server is bound to this machine; ask for localhost or 127.0.0.1").into_response();
    }
    next.run(request).await
}

fn is_local(ip: std::net::IpAddr) -> bool {
    ip.to_canonical().is_loopback()
}

fn is_this_machine(host: &str) -> bool {
    let name = match host.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap(),
        None => host.split(':').next().unwrap(),
    };
    name.eq_ignore_ascii_case("localhost") || name.parse::<std::net::IpAddr>().is_ok_and(is_local)
}

async fn health(State(server): State<Server>) -> Response {
    if server.load.stopped.load(Ordering::Relaxed) {
        return (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"status": "failed", "message": "the engine has stopped; start the server again"}))).into_response();
    }
    let lines = server.load.lines();
    // A step takes well under a second. An engine that hangs shows here.
    let step = server.load.since_around().map(|t| t.as_secs_f64());
    Json(json!({
        "status": "ok", "model": "drama-3", "engine": fuego_drama3::record::engine_with(server.cx.prompt_products), "sample_rate": SAMPLE_RATE,
        "slots": server.slots, "slots_while_streaming": server.beside_streams.unwrap_or(BESIDE_STREAMS), "slots_while_streaming_set": server.beside_streams.is_some(),
        "speaking": lines.speaking, "waiting": lines.waiting, "left": lines.left,
        "seconds_in_step": step, "clip_codes": server.cx.clip_codes.unwrap_or(ClipMode::Exact.name()),
    })).into_response()
}

fn router(server: Server) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/audio/speech", post(speech))
        .route("/v1/experimental/drama3/scenes", post(scene))
        .route("/v1/experimental/drama3/voices/delete", post(delete_voice))
        .layer(from_fn_with_state(server.clone(), known_host))
        .layer(from_fn(connection::in_use))
        .with_state(server)
}

/// `beside_streams` is None if nobody set it: `BESIDE_STREAMS`, and all slots for one streamed scene alone.
struct Setup { slots: usize, beside_streams: Option<usize>, queue: usize, keep_voices: Duration, waits: Waits }

/// Marks the engine as stopped, however its thread ends.
struct Alive(Arc<Load>);

impl Drop for Alive {
    fn drop(&mut self) {
        self.0.stopped.store(true, Ordering::Relaxed);
    }
}

/// Serves for as long as the process lives. `load` makes the engine on the thread that will own it. If the engine
/// stops later, the server answers that it did and makes no more speech.
async fn run<E: Engine, C: Clips, D: Decoder>(
    listener: Connections, setup: Setup, cx: Context, load: impl FnOnce(&Context) -> Result<(E, C, D), String> + Send + 'static,
) -> Result<(), String> {
    let (asks, from) = mpsc::channel();
    let (cx, counts) = (Arc::new(cx), Arc::new(Load::default()));
    let (ready, is_ready) = oneshot::channel();
    // `Instant` is the system's clock, but a test can hold that of its runtime. Its threads have to be in the runtime.
    let clock = tokio::runtime::Handle::current();
    std::thread::spawn({
        let (cx, alive) = (cx.clone(), Alive(counts.clone()));
        move || {
            let _clock = clock.enter();
            let (engine, clips, decoder) = match load(&cx) {
                Ok(parts) => parts,
                Err(e) => return drop(ready.send(Err(e))),
            };
            let _ = ready.send(Ok(()));
            if let Err(e) = worker::run(engine, clips, decoder, &cx, from, &alive.0, setup.keep_voices, setup.beside_streams, setup.waits) {
                eprintln!("serve: the engine stopped: {e}");
            }
        }
    });
    is_ready.await.map_err(|_| "loading the engine ended in a panic")??;
    let at = listener.address().map_err(|e| e.to_string())?;
    let (endpoint, warning) = listener_start(at);
    println!("fuego-drama3: listening on {endpoint}");
    if let Some(warning) = warning {
        eprintln!("{warning}");
    }
    let all_places = setup.slots + setup.queue;
    let server = Server {
        asks, cx, load: counts, slots: setup.slots, beside_streams: setup.beside_streams, places: Arc::new(Semaphore::new(all_places)), all_places, bodies: connection::room_for_bodies(),
        parsers: Arc::new(Semaphore::new(PARSERS)), idle: listener.idle(), is_local: is_local(at.ip()),
    };
    axum::serve(listener, router(server).into_make_service_with_connect_info::<Conn>()).await.map_err(|e| e.to_string())
}

/// The real engine and codec. All calls into them are here.
struct Native(Drama3Batch);

impl Engine for Native {
    type Voice = Arc<Snapshot>;
    type Id = LineId;

    fn admit_voice(&mut self, prompt: &Prompt) -> Result<LineId, BatchError> {
        self.0.admit_voice(prompt)
    }

    fn voice(&mut self, id: LineId) -> Result<Arc<Snapshot>, BatchError> {
        self.0.snapshot(id).map(Arc::new)
    }

    fn admit_new_voice(&mut self, prompt: &Prompt, params: SamplerParams, limit: usize) -> Result<LineId, BatchError> {
        self.0.admit_new_voice(prompt, params, limit)
    }

    fn take_voice(&mut self, id: LineId) -> Option<Arc<Snapshot>> {
        self.0.take_voice(id)
    }

    fn free_slots(&self) -> usize {
        self.0.free_slots()
    }

    fn admit(&mut self, voice: &Arc<Snapshot>, prompt: &Prompt, params: SamplerParams, limit: usize) -> Result<LineId, BatchError> {
        self.0.admit(voice, prompt, params, limit)
    }

    fn step(&mut self, prompts: Duration) -> Result<Vec<(LineId, StepOut)>, String> {
        Ok(self.0.step(prompts)?)
    }

    fn rest(&mut self, id: LineId, rests: bool) {
        self.0.rest(id, rests);
    }

    fn hold_voice(&mut self, id: LineId, waits: bool) {
        self.0.hold_voice(id, waits);
    }

    fn drop_line(&mut self, id: LineId) {
        self.0.drop_line(id);
    }
}

impl Clips for ClipEncoder {
    fn encode(&self, samples: ClipSamples, done: impl FnOnce(Result<Vec<Codes>, String>) + Send + 'static) -> Result<(), String> {
        ClipEncoder::encode(self, samples, done)
    }
}

impl Decoder for Codec {
    type Stream = StreamState;

    fn decode(&mut self, frames: &[Codes], between: &mut dyn FnMut(&mut Self)) -> Result<Vec<f32>, String> {
        self.decode_with(frames, between)
    }

    fn decode_next(&mut self, lines: &mut [(&mut StreamState, &[Codes])]) -> Result<Vec<Vec<f32>>, String> {
        self.decode_together(lines)
    }
}

/// Makes a short line with a new voice in every way there is, because each kernel, the encoder and the tokenizer
/// load when they are first used. The first request then finds everything as later ones do.
fn warm_up<D: Decoder>(engine: &mut impl Engine, clips: &impl Clips, decoder: &mut D, cx: &Context) -> Result<(), String> {
    // Quiet noise, as long as a usual clip.
    let mut x = 1u32;
    let samples = (0..4 * SAMPLE_RATE).map(|_| { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x as f32 / u32::MAX as f32 * 0.02 - 0.01 }).collect();
    let (done, codes) = mpsc::channel();
    let clip = Clip { rate: SAMPLE_RATE, channels: 1, samples };
    clips.encode((cx.samples)(&clip)?, move |codes| drop(done.send(codes)))?;
    let codes = codes.recv().map_err(|_| "the first clip was not read")??;
    let spoken = SpokenPart { transcript: "One, two, three.".into(), codes: (0..NUM_CODEBOOKS).map(|b| codes.iter().map(|f| f[b] as i32).collect()).collect() };
    let prompt = build_prompt("Four, five, six.", &[spoken], &[], cx.semantic_begin, &*cx.encode)?;
    let slots = engine.free_slots();
    let id = engine.admit_voice(&prompt)?;
    while !engine.step(Duration::MAX)?.iter().any(|(_, out)| *out == StepOut::VoiceRead) {
        if engine.free_slots() == slots {
            return Err("the first voice was not read".into());
        }
    }
    let voice = engine.voice(id)?;
    engine.drop_line(id);
    // All slots, since every number of lines has its own graphs.
    let lines = (0..slots).map(|i| engine.admit(&voice, &prompt, SamplerParams::with_seed(i as u64), 100)).collect::<Result<Vec<_>, _>>()?;
    for id in lines.into_iter().rev() {
        engine.step(Duration::MAX)?;
        engine.drop_line(id);
    }
    for n in (1..=slots).rev() {
        let mut streams: Vec<D::Stream> = (0..n).map(|_| Default::default()).collect();
        for frames in [1, 4] {
            decoder.decode_next(&mut streams.iter_mut().map(|s| (s, &codes[..frames])).collect::<Vec<_>>())?;
        }
    }
    // As long as a line can be, so that no later one needs more memory, for which all streams would have to wait.
    let longest: Vec<Codes> = codes.iter().copied().cycle().take(MAX_NEW_FRAMES).collect();
    decoder.decode(&longest, &mut |_| ()).map(|_| ())
}

/// The value of `--prompt-products`.
pub fn joined_products(value: &str) -> Result<bool, String> {
    match value {
        "joined" => Ok(true),
        "per-piece" => Ok(false),
        _ => Err("--prompt-products must be per-piece or joined".into()),
    }
}

#[derive(Debug)]
pub struct Options { model_dir: String, codec_dir: String, bind: String, slots: usize, beside_streams: Option<usize>, queue: usize, max_seq: usize, voice_minutes: usize, bf16_encoder: Option<String>, joined: bool }

fn check_bind(value: &str) -> Result<(), String> {
    if value.parse::<SocketAddr>().is_ok() {
        return Ok(());
    }
    if let Some((host, port)) = value.rsplit_once(':') {
        let host = host.strip_suffix('.').unwrap_or(host);
        let ipv4_like = host.bytes().filter(|&b| b == b'.').count() == 3
            && host.bytes().all(|b| b.is_ascii_digit() || b == b'.');
        if !ipv4_like
            && host.split('.').all(|label| {
                !label.is_empty()
                    && label.chars().all(|c| c.is_alphanumeric() || matches!(c, '-' | '_'))
            })
            && port.parse::<u16>().is_ok()
        {
            return Ok(());
        }
    }
    Err("expected an IP address or hostname with a numeric port (bracket IPv6)".into())
}

const VALUE_OPTIONS: &[&str] = &[
    "--model-dir", "--codec-dir", "--bf16-encoder", "--prompt-products", "--bind", "--slots",
    "--slots-while-streaming", "--queue", "--max-seq", "--voice-minutes",
];

fn is_value_option(option: &str) -> bool {
    VALUE_OPTIONS.iter().any(|known| *known == option)
}

fn unknown_option(option: &str, position: usize) -> String {
    let name = option.split('=').next().unwrap_or_default();
    if name != option && is_value_option(name) {
        return format!("{name:?} takes its value as the next argument, without \"=\"");
    }
    if !name.is_empty() && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')) {
        format!("unknown option {name:?}")
    } else {
        format!("unknown option at argument {position}")
    }
}

impl Options {
    pub fn read(args: &[String]) -> Result<Self, String> {
        let (mut model_dir, mut codec_dir, mut bf16_encoder, mut joined) = (None, None, None, false);
        let (mut bind, mut slots, mut beside_streams, mut queue, mut max_seq, mut voice_minutes) = ("127.0.0.1:8080".to_string(), MAX_LINES, None, 24, 4096, VOICE_MINUTES);
        let mut i = 0;
        while i < args.len() {
            let option = &args[i];
            if !option.starts_with('-') {
                return Err(format!("unexpected argument {} in serve", i + 2));
            }
            if !is_value_option(option) {
                return Err(unknown_option(option, i + 2));
            }
            let value = args.get(i + 1).filter(|value| !value.starts_with("--"))
                .ok_or_else(|| format!("missing value for {option:?}"))?;
            if value.is_empty() {
                return Err(format!("invalid value for {option:?}: expected a nonempty value"));
            }
            let number = || value.parse::<usize>().map_err(|_| format!("invalid value for {option:?}: expected an integer in range"));
            match option.as_str() {
                "--model-dir" => model_dir = Some(value.clone()),
                "--codec-dir" => codec_dir = Some(value.clone()),
                "--bf16-encoder" => bf16_encoder = Some(value.clone()),
                "--prompt-products" => joined = joined_products(value)?,
                "--bind" => {
                    check_bind(value).map_err(|e| format!("invalid value for {option:?}: {e}"))?;
                    bind = value.clone();
                }
                "--slots" => slots = number()?,
                "--slots-while-streaming" => beside_streams = Some(number()?),
                "--queue" => queue = number()?,
                "--max-seq" => max_seq = number()?,
                "--voice-minutes" => voice_minutes = number()?,
                _ => unreachable!(),
            }
            i += 2;
        }
        let (Some(model_dir), Some(codec_dir)) = (model_dir, codec_dir) else { return Err("needs --model-dir and --codec-dir".into()) };
        if !(1..=MAX_LINES).contains(&slots) || !(1..=MAX_LINES).contains(&beside_streams.unwrap_or(1)) || queue > 1024 || voice_minutes > 7 * 24 * 60 {
            return Err(format!("--slots and --slots-while-streaming must be 1 to {MAX_LINES}, --queue at most 1024 and --voice-minutes at most a week"));
        }
        if max_seq == 0 {
            return Err("invalid value for \"--max-seq\": expected a positive sequence length".into());
        }
        Ok(Self { model_dir, codec_dir, bind, slots, beside_streams, queue, max_seq, voice_minutes, bf16_encoder, joined })
    }
}

pub fn help_requested(args: &[String]) -> bool {
    let mut expects_value = false;
    for arg in args {
        if matches!(arg.as_str(), "-h" | "--help") || (arg == "help" && !expects_value) {
            return true;
        }
        expects_value = (!expects_value || arg.starts_with("--")) && is_value_option(arg);
    }
    false
}

/// Help for `fuego-drama3 serve`.
pub fn usage() -> &'static str {
    "Usage: fuego-drama3 serve --model-dir DIR --codec-dir DIR [OPTIONS]\nOptions:\n  --model-dir DIR                 Model directory (required)\n  --codec-dir DIR                 Codec directory (required)\n  --bind HOST:PORT                HTTP listener address (default: 127.0.0.1:8080)\n  --slots N                       Lines that speak at once, 1 to 12 (default: 12)\n  --slots-while-streaming N       The same while one line streams, 1 to 12 (default: 4, and all slots\n                                  for a single streamed scene with enough sound in advance;\n                                  a number set here limits which new lines begin;\n                                  lines that speak already finish)\n  --queue N                       Requests that may wait, at most 1024 (default: 24)\n  --max-seq N                     Rows of one line, prompt and speech (default: 4096)\n  --voice-minutes N               Saved-voice lifetime, at most one week (default: 15)\n  --bf16-encoder DIR              Clip codes as SGLang-Omni gives them (default: the exact ones)\n  --prompt-products per-piece|joined\n                                  Prompt product mode (default: per-piece)\n  -h, --help, help                Show help\n"
}

fn listener_start(addr: SocketAddr) -> (String, Option<&'static str>) {
    let loopback = addr.ip().to_canonical().is_loopback();
    if loopback {
        return (format!("http://{addr}"), None);
    }
    let port = addr.port();
    let endpoint = if addr.ip().is_unspecified() {
        format!("port {port} on all network interfaces")
    } else {
        format!("port {port} on one network interface (address not logged)")
    };
    (endpoint, Some("Warning: no login, no TLS, reachable from the network."))
}

/// Like `listener_start`, this names an address only if it is of this machine alone.
fn not_bound(bind: &str, e: &std::io::Error) -> String {
    let (host, port) = bind.rsplit_once(':').unwrap_or((bind, ""));
    if host.eq_ignore_ascii_case("localhost") || bind.parse::<SocketAddr>().is_ok_and(|a| a.ip().to_canonical().is_loopback()) {
        return format!("--bind {bind}: {e}");
    }
    format!("--bind, port {port} (address not logged): {e}")
}

/// Puts the option before an error in what it names.
fn of(option: &str) -> impl Fn(String) -> String + '_ {
    move |e| format!("{option}: {e}")
}

pub fn serve(options: Options) -> Result<(), String> {
    let Options { model_dir, codec_dir, bind, slots, beside_streams, queue, max_seq, voice_minutes, bf16_encoder, joined } = options;
    // First, so that a missing part of the mode ends the start at once. Nothing falls back to the exact mode.
    let mode = ClipMode::open(bf16_encoder.as_deref().map(std::path::Path::new)).map_err(of("--bf16-encoder"))?;
    let clip_codes = (!mode.is_exact()).then(|| mode.name());
    let prompt_products = joined.then_some(JoinedPrompts::NAME);
    // All of the codec's file is read here, before the model, which takes much longer.
    let codec_file = CodecFile::open(&codec_dir).map_err(of("--codec-dir"))?;
    let tokenizer = load_tokenizer(&model_dir).map_err(of("--model-dir"))?;
    let config = Drama3Config::load(&model_dir).map_err(of("--model-dir"))?;
    config.check_context(max_seq).map_err(of("--max-seq"))?;
    let cx = Context {
        semantic_begin: config.semantic_begin, max_seq,
        encode: Box::new(move |s| Ok(tokenizer.encode(s, true).map_err(|e| format!("tokenize: {e}"))?.get_ids().to_vec())),
        samples: Box::new({ let mode = mode.clone(); move |clip| mode.samples(clip) }),
        frames: Box::new({ let mode = mode.clone(); move |clip| mode.frames(clip) }), clip_codes, prompt_products,
    };
    println!("fuego-drama3: clip codes: {}", mode.name());
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().map_err(|e| e.to_string())?;
    runtime.block_on(async {
        // Before the weights are read.
        let listener = Connections::bind(&bind, IDLE).await.map_err(|e| not_bound(&bind, &e))?;
        run(listener, Setup { slots, beside_streams, queue, keep_voices: Duration::from_secs(voice_minutes as u64 * 60), waits: worker::WAITS }, cx, move |cx| {
            let joined = joined.then(JoinedPrompts::prepare).transpose()?;
            let mut runner = Drama3Runner::load(&model_dir, max_seq)?;
            if let Some(joined) = joined { runner.join_prompts(joined) }
            let batch = Drama3Batch::new(runner, slots)?;
            let (mut engine, clips, mut decoder) = (Native(batch), ClipEncoder::start_with(&codec_file, &mode)?, Codec::of(codec_file)?);
            warm_up(&mut engine, &clips, &mut decoder, cx)?;
            Ok((engine, clips, decoder))
        }).await
    })
}
