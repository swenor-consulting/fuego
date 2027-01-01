//! What a client may send for a line or a scene, checked before it may wait for the engine.

use super::ApiError;
use axum::http::StatusCode;
use crate::commands::frame_limit;
use fuego_drama3::codec::{self, frame_codes, ClipSamples, read_wav, MAX_FRAMES};
use fuego_drama3::{build_prompt, SamplerParams, SpokenPart, NUM_CODEBOOKS};
use serde::de::{Error, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use sha2::{Digest, Sha256};
use std::fmt::{self, Display, Write};
use std::sync::Arc;

/// Clips of one voice.
pub const MAX_CLIPS: usize = 4;
/// Bytes of one clip: 30 s in stereo float32 at 48 kHz fit.
pub const MAX_CLIP_BYTES: usize = 12 << 20;
/// Bytes of one text, checked before it gets to the tokenizer. A context of 4096 rows holds far less.
pub const MAX_TEXT_BYTES: usize = 64 << 10;
/// Characters and lines of a scene. Every line takes one of the server's places.
pub const MAX_CHARACTERS: usize = 16;
pub const MAX_SCENE_LINES: usize = 32;
const DEFAULT_PAUSE_MS: u32 = 300;
const MAX_PAUSE_MS: u32 = 10_000;
/// A clip that never gets louder than this (-60 dBFS) holds no voice.
const SILENCE: f32 = 1e-3;

pub type Encode = Box<dyn Fn(&str) -> Result<Vec<u32>, String> + Send + Sync>;

/// Makes the samples of a clip, in the way of the encoder that will read them. An error is the client's.
pub type Samples = Box<dyn Fn(&codec::Clip) -> Result<ClipSamples, String> + Send + Sync>;

/// The number of frames that such samples have, without making them.
pub type Frames = Box<dyn Fn(&codec::Clip) -> usize + Send + Sync>;

/// What is needed to build a prompt and to know whether it fits.
pub struct Context {
    pub semantic_begin: i32,
    pub encode: Encode,
    pub max_seq: usize,
    pub samples: Samples,
    pub frames: Frames,
    /// Name of the way in which clips become codes, unless it is the exact one.
    pub clip_codes: Option<&'static str>,
    /// Name of the products that read the prompts, unless they are the usual ones.
    pub prompt_products: Option<&'static str>,
}

impl Context {
    /// The begin of a voice's name. A voice of one mode, or read by one kind of products, is never found in another.
    fn voice_hash(&self) -> Sha256 {
        [self.clip_codes, self.prompt_products].into_iter().flatten().fold(Sha256::new(), |hash, name| hash.chain_update(name))
    }
}

/// A clip with its transcript, as samples for the codec.
pub struct Clip {
    pub transcript: String,
    pub samples: ClipSamples,
}

/// Names a voice by what was sent: the clips and transcripts in their order. Only who has them can hit it.
pub type VoiceKey = [u8; 32];

/// One line, ready for the engine.
pub struct Line {
    pub text: String,
    /// Shared by the lines of a character.
    pub clips: Arc<Vec<Clip>>,
    pub voice: VoiceKey,
    /// Takes the line hears before it speaks, for a redo.
    pub earlier: Vec<SpokenPart>,
    pub params: SamplerParams,
    pub limit: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Delivery {
    Wav,
    /// PCM16 when the line is finished.
    Pcm,
    /// PCM16 as it is made.
    Stream,
}

/// A list that stops being read at `MAX` entries. Three bytes of JSON can become a hundred in memory.
struct List<T, const MAX: usize>(Vec<T>);

impl<'de, T: Deserialize<'de>, const MAX: usize> Deserialize<'de> for List<T, MAX> {
    fn deserialize<D: Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        struct Read<T, const MAX: usize>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>, const MAX: usize> Visitor<'de> for Read<T, MAX> {
            type Value = List<T, MAX>;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                write!(f, "a list of at most {MAX}")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut from: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::new();
                while let Some(x) = from.next_element()? {
                    if out.len() == MAX {
                        return Err(A::Error::custom(format!("this list may have at most {MAX} entries")));
                    }
                    out.push(x);
                }
                Ok(List(out))
            }
        }
        from.deserialize_seq(Read(std::marker::PhantomData))
    }
}

/// A text of at most `MAX_TEXT_BYTES`.
struct Text(String);

impl<'de> Deserialize<'de> for Text {
    fn deserialize<D: Deserializer<'de>>(from: D) -> Result<Self, D::Error> {
        struct Read;
        impl Visitor<'_> for Read {
            type Value = Text;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a text")
            }

            fn visit_str<E: Error>(self, s: &str) -> Result<Text, E> {
                if s.len() > MAX_TEXT_BYTES {
                    return Err(E::custom(format!("a text may have at most {MAX_TEXT_BYTES} bytes")));
                }
                Ok(Text(s.to_string()))
            }
        }
        from.deserialize_str(Read)
    }
}

/// The names of SGLang-Omni. A field that is not here is refused by name.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SpeechBody {
    input: Text,
    references: Option<Clips>,
    stream: Option<bool>,
    response_format: Option<String>,
    seed: Option<u64>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<i32>,
    max_new_tokens: Option<usize>,
    // Common to speech APIs. Accepted only with the value that changes nothing.
    model: Option<String>,
    voice: Option<String>,
    speed: Option<f64>,
    repetition_penalty: Option<f64>,
    stream_format: Option<String>,
}

type Clips = List<Reference, MAX_CLIPS>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reference {
    text: Option<Text>,
    /// A WAV file in base64.
    data: Option<String>,
    media_type: Option<String>,
    audio_path: Option<serde::de::IgnoredAny>,
    ref_audio: Option<serde::de::IgnoredAny>,
    audio: Option<serde::de::IgnoredAny>,
}

/// Keeps the first characters of a text and takes no memory for the rest.
struct Begin { text: String, left: usize }

impl Write for Begin {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        if let Some((end, _)) = s.char_indices().nth(self.left) {
            self.text.push_str(&s[..end]);
            self.left = 0;
            return Err(fmt::Error);
        }
        self.text.push_str(s);
        self.left -= s.chars().count();
        Ok(())
    }
}

fn bad(message: impl Display) -> ApiError {
    // It may quote the request.
    let mut begin = Begin { text: String::new(), left: 400 };
    if write!(begin, "{message}").is_err() {
        begin.text.push_str(" ...");
    }
    ApiError::new(StatusCode::BAD_REQUEST, "invalid_request", begin.text)
}

/// `Ok` if the field is missing or has one of `values`.
fn only(field: &str, value: Option<String>, values: &[&str]) -> Result<(), ApiError> {
    match value {
        Some(v) if !values.contains(&v.as_str()) => Err(bad(format!("{field} can only be {} here", values.join(" or ")))),
        _ => Ok(()),
    }
}

/// This route has one voice. Tags with other forms are the prompt builder's to refuse.
fn check_speaker(text: &str, location: &str) -> Result<(), ApiError> {
    const TAG: &str = "<|speaker:";
    if text.match_indices(TAG).any(|(at, _)| !text[at + TAG.len()..].starts_with("0|>")) {
        return Err(bad(format!("{location}: this route has one voice, so the only speaker tag is <|speaker:0|>")));
    }
    Ok(())
}

/// The bytes of a clip. Their number is checked before they are decoded.
fn clip_bytes(r: Reference, at: &str) -> Result<Vec<u8>, ApiError> {
    if r.audio_path.is_some() || r.ref_audio.is_some() || r.audio.is_some() {
        return Err(bad(format!("{at}: paths and URLs are not accepted; send the clip itself in data, as base64")));
    }
    only(&format!("{at}.media_type"), r.media_type, &["audio/wav", "audio/x-wav", "audio/wave"])?;
    let data = r.data.ok_or_else(|| bad(format!("{at}.data is missing: a WAV file in base64")))?;
    if data.len().div_ceil(4) * 3 > MAX_CLIP_BYTES + 2 {
        return Err(ApiError::new(StatusCode::PAYLOAD_TOO_LARGE, "clip_too_large", format!("{at}: a clip may have at most {MAX_CLIP_BYTES} bytes")));
    }
    // The decoder itself would accept missing padding.
    Some(&data).filter(|d| d.len() % 4 == 0).and_then(|d| base64::decode(d).ok())
        .ok_or_else(|| bad(format!("{at}.data is not base64 (standard alphabet, with padding, no white space, no data: prefix)")))
}

/// Adds one clip to a voice's name.
fn name_clip(hash: &mut Sha256, transcript: &str, clip: &[u8]) {
    for bytes in [transcript.as_bytes(), clip] {
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    }
}

/// A seed for a request that names none. The answer names it, so that the line can be made again.
fn any_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    std::collections::hash_map::RandomState::new().build_hasher().finish()
}

/// A voice whose texts were checked, and whose clips were not looked at yet.
struct Texts { references: Vec<Reference>, spoken: Vec<SpokenPart> }

impl Texts {
    fn check(references: Vec<Reference>, at: &str) -> Result<Self, ApiError> {
        let mut spoken = Vec::new();
        for (i, r) in references.iter().enumerate() {
            let transcript = r.text.as_ref().map(|t| t.0.clone()).filter(|t| !t.trim().is_empty())
                .ok_or_else(|| bad(format!("{at}references.{i}.text is missing: the words that are spoken in the clip")))?;
            check_speaker(&transcript, &format!("{at}references.{i}"))?;
            // One frame stands for the codes that only the engine can make.
            spoken.push(SpokenPart { transcript, codes: vec![vec![0]; NUM_CODEBOOKS] });
        }
        Ok(Self { references, spoken })
    }

    /// Prompt rows of a line, without those of the clips' codes.
    fn rows(&self, input: &str, earlier: &[SpokenPart], cx: &Context) -> Result<usize, ApiError> {
        check_speaker(input, "input")?;
        let prompt = build_prompt(input, &self.spoken, earlier, cx.semantic_begin, &*cx.encode).map_err(bad)?;
        Ok(prompt.rows.len() - self.spoken.len())
    }

    /// Reads the clips.
    fn read(self, at: &str, cx: &Context) -> Result<RawVoice, ApiError> {
        let mut hash = cx.voice_hash();
        let mut clips = Vec::new();
        for (i, (r, part)) in self.references.into_iter().zip(self.spoken).enumerate() {
            let at = format!("{at}references.{i}");
            let bytes = clip_bytes(r, &at)?;
            name_clip(&mut hash, &part.transcript, &bytes);
            let clip = read_wav(&bytes).map_err(|e| bad(format!("{at}: {e}")))?;
            if clip.samples.iter().all(|s| s.abs() < SILENCE) {
                return Err(bad(format!("{at}: the clip is silent")));
            }
            clips.push((clip, part.transcript));
        }
        Ok(RawVoice { frames: clips.iter().map(|(c, _)| (cx.frames)(c)).sum(), clips, key: hash.finalize().into() })
    }
}

/// A voice whose clips were read, with the number of their frames. The work of resampling them comes after the
/// check that the lines fit.
struct RawVoice { clips: Vec<(codec::Clip, String)>, frames: usize, key: VoiceKey }

impl RawVoice {
    fn resample(self, at: &str, cx: &Context) -> Result<Voice, ApiError> {
        let clips = self.clips.into_iter().enumerate().map(|(i, (c, transcript))| {
            let samples = (cx.samples)(&c).map_err(|e| bad(format!("{at}references.{i}: {e}")))?;
            Ok(Clip { samples, transcript })
        }).collect::<Result<_, ApiError>>()?;
        Ok(Voice { clips: Arc::new(clips), key: self.key })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VoiceBody { references: Clips }

/// The name of the voice that these clips and transcripts make.
pub fn parse_voice(body: &[u8], cx: &Context) -> Result<VoiceKey, ApiError> {
    let b: VoiceBody = json(body)?;
    let texts = Texts::check(b.references.0, "")?;
    if texts.spoken.is_empty() {
        return Err(bad("references needs a clip"));
    }
    let mut hash = cx.voice_hash();
    for (i, (r, part)) in texts.references.into_iter().zip(texts.spoken).enumerate() {
        name_clip(&mut hash, &part.transcript, &clip_bytes(r, &format!("references.{i}"))?);
    }
    Ok(hash.finalize().into())
}

#[derive(Clone)]
struct Voice { clips: Arc<Vec<Clip>>, key: VoiceKey }

fn sampler(seed: Option<u64>, temperature: Option<f64>, top_p: Option<f64>, top_k: Option<i32>) -> Result<SamplerParams, ApiError> {
    let d = SamplerParams::with_seed(seed.unwrap_or_else(any_seed));
    let params = SamplerParams { temperature: temperature.unwrap_or(d.temperature), top_p: top_p.unwrap_or(d.top_p), top_k: top_k.unwrap_or(d.top_k), ..d };
    params.validate().map_err(bad)?;
    Ok(params)
}

/// Reads the JSON of a request. Only the value of a field `data` may be a long string, and no error quotes that one.
/// An error quotes any other value that does not belong where it is, and the name of an unknown field, which could
/// take many times the memory of the request.
fn json<'a, T: Deserialize<'a>>(body: &'a [u8]) -> Result<T, ApiError> {
    let (mut at, mut last) = (0, &body[..0]);
    while let Some(start) = body[at..].iter().position(|&b| b == b'"').map(|n| at + n + 1) {
        let mut end = start;
        while body.get(end).is_some_and(|&b| b != b'"') {
            end += if body[end] == b'\\' { 2 } else { 1 };
        }
        let end = end.min(body.len());
        let is_data = last == b"data" && body[at..start - 1].trim_ascii() == b":";
        // An escape has up to six bytes for one.
        if end - start > 6 * MAX_TEXT_BYTES && !is_data {
            return Err(bad(format!("a text may have at most {MAX_TEXT_BYTES} bytes")));
        }
        (at, last) = ((end + 1).min(body.len()), &body[start..end]);
    }
    // serde_json still writes its own text before `bad` cuts it: below 4.8 MB for one error, for at most 4 requests at a
    // time (`PARSERS`).
    serde_json::from_slice(body).map_err(bad)
}

pub fn parse(body: &[u8], cx: &Context) -> Result<(Line, Delivery), ApiError> {
    let b: SpeechBody = json(body)?;
    only("model", b.model, &["drama-3", "fishaudio/drama-3"])?;
    only("voice", b.voice, &["default"])?;
    only("stream_format", b.stream_format, &["audio"])?;
    if b.speed.is_some_and(|v| v != 1.0) || b.repetition_penalty.is_some_and(|v| v != 1.0) {
        return Err(bad("speed and repetition_penalty can only be 1.0 here"));
    }
    let delivery = match (b.response_format.as_deref().unwrap_or("wav"), b.stream.unwrap_or(false)) {
        ("wav", false) => Delivery::Wav,
        ("pcm", false) => Delivery::Pcm,
        ("pcm", true) => Delivery::Stream,
        ("wav", true) => return Err(bad("stream needs response_format pcm: a WAV file states its length first")),
        _ => return Err(bad("response_format can only be wav or pcm here")),
    };
    let params = sampler(b.seed, b.temperature, b.top_p, b.top_k)?;
    // All texts first: they cost nothing, clips do.
    let texts = Texts::check(b.references.map_or_else(Vec::new, |r| r.0), "")?;
    let rows = texts.rows(&b.input.0, &[], cx)?;
    frame_limit(b.max_new_tokens, rows, cx.max_seq).map_err(bad)?;
    let raw = texts.read("", cx)?;
    let limit = frame_limit(b.max_new_tokens, rows + raw.frames, cx.max_seq).map_err(bad)?;
    let voice = raw.resample("", cx)?;
    Ok((Line { text: b.input.0, clips: voice.clips, voice: voice.key, earlier: Vec::new(), params, limit }, delivery))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SceneBody {
    characters: List<Character, MAX_CHARACTERS>,
    lines: List<SceneLine, MAX_SCENE_LINES>,
    #[serde(rename = "return")]
    returns: Option<String>,
    pause_ms: Option<u32>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<i32>,
    max_new_tokens: Option<usize>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Character { name: Text, references: Clips }

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SceneLine {
    character: Text,
    input: Text,
    seed: Option<u64>,
    /// What an answer gave as `take`: the line is a redo and hears it, unless `fresh` is set.
    previous_take: Option<PreviousTake>,
    fresh: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PreviousTake { input: Text, codes: List<List<i32, MAX_FRAMES>, NUM_CODEBOOKS> }

/// How a scene comes back.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cutting {
    /// One WAV with this much silence between lines.
    File { pause_ms: u32 },
    /// Every line by itself, with what a redo needs.
    Lines,
    /// The same, with the sound while it is made.
    Stream,
}

/// Every line is a request of its own to the engine, so that no line takes the voice of another character.
/// The lines are checked twice: all without the clips of their characters, and then, in order again, with them.
/// So a line that is too long without its clips is named even if one before it does not fit with them.
/// `places` is asked for the number of lines before any clip is read: clips are what a line needs memory for.
pub fn parse_scene(body: &[u8], cx: &Context, places: impl FnOnce(usize) -> Result<(), ApiError>) -> Result<(Vec<Line>, Cutting), ApiError> {
    let b: SceneBody = json(body)?;
    let cutting = match (b.returns.as_deref().unwrap_or("file"), b.pause_ms) {
        ("file", pause) => Cutting::File { pause_ms: pause.unwrap_or(DEFAULT_PAUSE_MS) },
        ("lines", None) => Cutting::Lines,
        ("stream", None) => Cutting::Stream,
        ("lines" | "stream", Some(_)) => return Err(bad("pause_ms is only for return file")),
        _ => return Err(bad("return can only be file, lines or stream")),
    };
    if matches!(cutting, Cutting::File { pause_ms } if pause_ms > MAX_PAUSE_MS) {
        return Err(bad(format!("pause_ms can be at most {MAX_PAUSE_MS}")));
    }
    for (what, n, most) in [("characters", b.characters.0.len(), MAX_CHARACTERS), ("lines", b.lines.0.len(), MAX_SCENE_LINES)] {
        if n == 0 {
            return Err(bad(format!("{n} {what}; a scene has 1 to {most}")));
        }
    }
    let mut names = Vec::new();
    let mut texts = Vec::new();
    for (i, c) in b.characters.0.into_iter().enumerate() {
        if c.name.0.trim().is_empty() || names.contains(&c.name.0) {
            return Err(bad(format!("characters.{i}.name must not be empty or used twice")));
        }
        if c.references.0.is_empty() {
            return Err(bad(format!("characters.{i}.references needs a clip")));
        }
        texts.push(Texts::check(c.references.0, &format!("characters.{i}."))?);
        names.push(c.name.0);
    }
    let mut lines = Vec::new();
    for (i, l) in b.lines.0.into_iter().enumerate() {
        let in_line = |e: ApiError| ApiError { message: format!("lines.{i}: {}", e.message), ..e };
        let who = names.iter().position(|n| *n == l.character.0).ok_or_else(|| bad(format!("lines.{i}.character is not in characters")))?;
        let earlier: Vec<_> = l.previous_take.filter(|_| l.fresh != Some(true)).into_iter()
            .map(|t| SpokenPart { transcript: t.input.0, codes: t.codes.0.into_iter().map(|c| c.0).collect() }).collect();
        for t in &earlier {
            check_speaker(&t.transcript, "previous_take").map_err(in_line)?;
            // The prompt builder looks at the codes too, but does not name the field.
            for f in 0..t.codes.iter().map(Vec::len).min().filter(|_| t.codes.len() == NUM_CODEBOOKS).unwrap_or(0) {
                let frame = std::array::from_fn(|c| if c == 0 { 0 } else { t.codes[c - 1][f] });
                frame_codes(&frame).map_err(|_| in_line(bad(format!("previous_take.codes: frame {f} has a code that the model cannot draw"))))?;
            }
        }
        let rows = texts[who].rows(&l.input.0, &earlier, cx).map_err(in_line)?;
        frame_limit(b.max_new_tokens, rows, cx.max_seq).map_err(|e| in_line(bad(e)))?;
        lines.push((who, l.input.0, earlier, sampler(l.seed, b.temperature, b.top_p, b.top_k)?, rows));
    }
    places(lines.len())?;
    let raw = texts.into_iter().enumerate().map(|(who, t)| {
        // The clips of a character without a line are not looked at.
        if lines.iter().all(|l| l.0 != who) {
            return Ok(None);
        }
        t.read(&format!("characters.{who}."), cx).map(Some)
    }).collect::<Result<Vec<_>, ApiError>>()?;
    let limits = lines.iter().enumerate().map(|(i, l)| {
        let frames = raw[l.0].as_ref().expect("this character has a line").frames;
        frame_limit(b.max_new_tokens, l.4 + frames, cx.max_seq).map_err(|e| bad(format!("lines.{i}: {e}")))
    }).collect::<Result<Vec<_>, ApiError>>()?;
    let voices = raw.into_iter().enumerate().map(|(who, r)| {
        r.map(|r| r.resample(&format!("characters.{who}."), cx)).transpose()
    }).collect::<Result<Vec<_>, ApiError>>()?;
    let lines = lines.into_iter().zip(limits).map(|((who, text, earlier, params, _), limit)| {
        let voice = voices[who].clone().expect("this character has a line");
        Line { text, clips: voice.clips, voice: voice.key, earlier, params, limit }
    }).collect();
    Ok((lines, cutting))
}
