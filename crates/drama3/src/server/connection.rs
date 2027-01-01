//! Connections and bodies: how many, how long they may be idle, and what they hold until they are done.

use super::ApiError;
use axum::body::{Body, BodyDataStream, Bytes, HttpBody};
use axum::extract::connect_info::Connected;
use axum::extract::{ConnectInfo, Request};
use axum::http::{header, StatusCode};
use axum::middleware::Next;
use axum::response::Response;
use axum::serve::{IncomingStream, Listener};
use std::collections::VecDeque;
use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpSocket, TcpStream};
use tokio::sync::{mpsc, OwnedSemaphorePermit, Semaphore};
use tokio::time::{sleep, timeout_at, Instant, Sleep};
use tokio_stream::{Stream, StreamExt};

/// Bytes of a whole request.
pub const MAX_BODY_BYTES: usize = 32 << 20;
/// More connections wait in the system's queue until one ends.
const MAX_CONNECTIONS: usize = 512;
/// Bodies on their way and not yet read are counted in units of this many bytes, as they arrive.
pub const BODY_UNIT: usize = 1 << 20;
/// For all bodies together.
pub const MAX_BODIES_BYTES: usize = 512 << 20;
/// What the system may keep of an answer for a slow client. Small, so that a client that reads at all is seen to
/// make progress, and so that an answer counts as sent only when nearly all of it has been.
const SEND_BUFFER: u32 = 256 << 10;
/// An answer goes to the connection in pieces of this size.
const PIECE: usize = 64 << 10;
/// A body may take this many times the idle time in all, with its end and with what is read after a refusal.
pub const WHOLE_BODY: u32 = 20;

/// What a connection and its requests know together.
#[derive(Clone)]
pub struct Conn(Arc<Mutex<Now>>);

struct Now {
    /// Since when it has had no request; None while it has one.
    since: Option<Instant>,
    /// Whether hyper may hold something of an answer that it has not written yet.
    unwritten: bool,
    /// Of answers that hyper has given up while it did.
    places: Vec<Place>,
}

pub type Place = Arc<OwnedSemaphorePermit>;

/// Goes with an answer: its places, which are free when the answer is written or its connection has ended.
#[derive(Clone)]
pub struct Held(pub Vec<Place>);

impl Connected<IncomingStream<'_, Connections>> for Conn {
    fn connect_info(stream: IncomingStream<'_, Connections>) -> Self {
        stream.io().conn.clone()
    }
}

pub struct Connections { tcp: TcpListener, free: Arc<Semaphore>, idle: Duration }

impl Connections {
    pub async fn bind(address: &str, idle: Duration) -> io::Result<Self> {
        let mut last = io::Error::new(io::ErrorKind::InvalidInput, "no address");
        for at in tokio::net::lookup_host(address).await? {
            let listen = || {
                let socket = if at.is_ipv4() { TcpSocket::new_v4()? } else { TcpSocket::new_v6()? };
                socket.set_reuseaddr(true)?;
                // Accepted connections inherit it.
                socket.set_send_buffer_size(SEND_BUFFER)?;
                socket.bind(at)?;
                socket.listen(1024)
            };
            match listen() {
                Ok(tcp) => return Ok(Self { tcp, free: Arc::new(Semaphore::new(MAX_CONNECTIONS)), idle }),
                Err(e) => last = e,
            }
        }
        Err(last)
    }

    pub fn idle(&self) -> Duration {
        self.idle
    }

    pub fn address(&self) -> io::Result<SocketAddr> {
        self.tcp.local_addr()
    }
}

impl Listener for Connections {
    type Io = Io;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Io, SocketAddr) {
        let one = self.free.clone().acquire_owned().await.expect("never closed");
        loop {
            match self.tcp.accept().await {
                Ok((tcp, from)) => {
                    // Small pieces of sound must not wait for more.
                    let _ = tcp.set_nodelay(true);
                    let conn = Conn(Arc::new(Mutex::new(Now { since: Some(Instant::now()), unwritten: false, places: Vec::new() })));
                    let timer = || Box::pin(sleep(self.idle));
                    return (Io { tcp, conn, idle: self.idle, to_read: timer(), to_write: timer(), stuck: None, _one: one }, from);
                }
                // The client has left already, or the system is short of something for the moment.
                Err(_) => sleep(Duration::from_millis(50)).await,
            }
        }
    }

    fn local_addr(&self) -> io::Result<SocketAddr> {
        self.address()
    }
}

/// A connection that fails when it is idle for too long: when no whole request head comes, or when the client
/// takes nothing of an answer. How slow a client is does not matter as long as it goes on.
pub struct Io {
    tcp: TcpStream,
    conn: Conn,
    idle: Duration,
    to_read: Pin<Box<Sleep>>,
    to_write: Pin<Box<Sleep>>,
    /// Since when the client has taken nothing.
    stuck: Option<Instant>,
    _one: OwnedSemaphorePermit,
}

fn is_late(timer: &mut Pin<Box<Sleep>>, at: Instant, cx: &mut Context) -> bool {
    if timer.deadline() != at {
        timer.as_mut().reset(at);
    }
    timer.as_mut().poll(cx).is_ready()
}

impl Io {
    fn written(&mut self, cx: &mut Context, wrote: Poll<io::Result<usize>>) -> Poll<io::Result<usize>> {
        if wrote.is_ready() {
            self.stuck = None;
            return wrote;
        }
        let since = *self.stuck.get_or_insert_with(Instant::now);
        if is_late(&mut self.to_write, since + self.idle, cx) {
            return Poll::Ready(Err(io::ErrorKind::TimedOut.into()));
        }
        Poll::Pending
    }
}

impl AsyncRead for Io {
    fn poll_read(mut self: Pin<&mut Self>, cx: &mut Context, buf: &mut ReadBuf) -> Poll<io::Result<()>> {
        let me = &mut *self;
        let since = me.conn.0.lock().unwrap().since;
        // For the whole head, however many pieces it comes in.
        if since.is_some_and(|t| is_late(&mut me.to_read, t + me.idle, cx)) {
            return Poll::Ready(Err(io::ErrorKind::TimedOut.into()));
        }
        Pin::new(&mut me.tcp).poll_read(cx, buf)
    }
}

impl AsyncWrite for Io {
    fn poll_write(mut self: Pin<&mut Self>, cx: &mut Context, bytes: &[u8]) -> Poll<io::Result<usize>> {
        let wrote = Pin::new(&mut self.tcp).poll_write(cx, bytes);
        self.written(cx, wrote)
    }

    fn poll_write_vectored(mut self: Pin<&mut Self>, cx: &mut Context, bytes: &[io::IoSlice]) -> Poll<io::Result<usize>> {
        let wrote = Pin::new(&mut self.tcp).poll_write_vectored(cx, bytes);
        self.written(cx, wrote)
    }

    fn is_write_vectored(&self) -> bool {
        self.tcp.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context) -> Poll<io::Result<()>> {
        let flushed = Pin::new(&mut self.tcp).poll_flush(cx);
        // hyper comes here only when it has nothing left to write itself. The places of an answer that it has not given
        // up yet are not among these: it may take more of it. It can also give one up only after this, without another
        // write; see `Busy`.
        if flushed.is_ready() {
            let mut now = self.conn.0.lock().unwrap();
            now.unwritten = false;
            now.places.clear();
        }
        flushed
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context) -> Poll<io::Result<()>> {
        Pin::new(&mut self.tcp).poll_shutdown(cx)
    }
}

/// A connection with a request, until hyper has taken its answer or given it up. Then the places are free, or if hyper
/// has something left to write, when that is done.
struct Busy { conn: Conn, places: Vec<Place> }

impl Drop for Busy {
    fn drop(&mut self) {
        let mut now = self.conn.0.lock().unwrap();
        now.since = Some(Instant::now());
        if now.unwritten {
            now.places.append(&mut self.places);
        }
    }
}

/// The body of an answer, with its connection.
struct Answer { from: BodyDataStream, busy: Busy }

impl Stream for Answer {
    type Item = Result<Bytes, axum::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context) -> Poll<Option<Self::Item>> {
        let next = Pin::new(&mut self.from).poll_next(cx);
        // hyper writes something for the end of a stream too.
        if next.is_ready() {
            self.busy.conn.0.lock().unwrap().unwritten = true;
        }
        next
    }
}

/// Around every request: marks its connection as in use, and keeps the places of its answer.
pub async fn in_use(ConnectInfo(conn): ConnectInfo<Conn>, request: Request, next: Next) -> Response {
    conn.0.lock().unwrap().since = None;
    let mut busy = Busy { conn, places: Vec::new() };
    let mut response = next.run(request).await;
    if let Some(Held(places)) = response.extensions_mut().remove() {
        busy.places = places;
    }
    // A stream does not know its length.
    if let Some(n) = response.body().size_hint().exact() {
        response.headers_mut().entry(header::CONTENT_LENGTH).or_insert(n.into());
    }
    handed_over(busy, response)
}

/// hyper writes the head of what this returns, before anything else.
fn handed_over(busy: Busy, response: Response) -> Response {
    busy.conn.0.lock().unwrap().unwritten = true;
    response.map(|body| Body::from_stream(Answer { from: body.into_data_stream(), busy }))
}

/// The body of an answer that is complete: `parts` in pieces.
struct Whole { parts: VecDeque<Vec<u8>>, at: usize }

impl Stream for Whole {
    type Item = Result<Vec<u8>, io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, _: &mut Context) -> Poll<Option<Self::Item>> {
        while let Some(part) = self.parts.front() {
            let piece = part[self.at..].iter().take(PIECE).copied().collect::<Vec<u8>>();
            if !piece.is_empty() {
                self.at += piece.len();
                return Poll::Ready(Some(Ok(piece)));
            }
            self.parts.pop_front();
            self.at = 0;
        }
        Poll::Ready(None)
    }
}

/// The body and its length.
pub fn whole(parts: Vec<Vec<u8>>) -> (Body, usize) {
    let bytes = parts.iter().map(Vec::len).sum();
    (Body::from_stream(Whole { parts: parts.into(), at: 0 }), bytes)
}

/// What a body made piece by piece is told.
pub enum Piece {
    Sound(Vec<u8>),
    /// The answer is complete.
    End,
}

/// A body that ends in order only after `Piece::End`. However else its sender goes away, the connection breaks
/// off, so that no client takes what it got for the whole answer.
struct Pieces { from: mpsc::Receiver<Piece>, broken: bool }

impl Stream for Pieces {
    type Item = Result<Vec<u8>, io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context) -> Poll<Option<Self::Item>> {
        match self.from.poll_recv(cx) {
            Poll::Ready(Some(Piece::Sound(bytes))) => Poll::Ready(Some(Ok(bytes))),
            Poll::Ready(Some(Piece::End)) => Poll::Ready(None),
            // An error makes hyper throw away what it has not sent yet, so the last piece gets a turn first.
            Poll::Ready(None) if !self.broken => {
                self.broken = true;
                cx.waker().wake_by_ref();
                Poll::Pending
            }
            Poll::Ready(None) => Poll::Ready(Some(Err(io::Error::other("the answer is not complete")))),
            Poll::Pending => Poll::Pending,
        }
    }
}

pub fn pieces() -> (mpsc::Sender<Piece>, Body) {
    let (to, from) = mpsc::channel(1);
    (to, Body::from_stream(Pieces { from, broken: false }))
}

/// The room for bodies, in `BODY_UNIT`s.
pub fn room_for_bodies() -> Arc<Semaphore> {
    Arc::new(Semaphore::new(MAX_BODIES_BYTES / BODY_UNIT))
}

/// The next piece of a body, or its end, and None if that took too long: `idle` since the last one, or past `end`.
async fn next_piece(from: &mut BodyDataStream, idle: Duration, end: Instant) -> Option<Option<Result<Bytes, axum::Error>>> {
    let piece = timeout_at(end.min(Instant::now() + idle), from.next()).await.ok()?;
    // What is there already comes also when the time is over.
    (Instant::now() < end).then_some(piece)
}

/// A body and the room that it takes. The memory goes first: the fields are dropped in this order.
pub struct Received { pub bytes: Vec<u8>, pub room: OwnedSemaphorePermit }

/// Reads a JSON body, and takes room for it as it comes, so that a client that only announces one takes none.
/// What is refused before its end is still read and thrown away: a client that is sending would otherwise see a
/// broken connection and not the reason.
pub async fn read_body(request: Request, room: &Arc<Semaphore>, idle: Duration) -> Result<Received, ApiError> {
    let end = Instant::now() + idle * WHOLE_BODY;
    let kind = request.headers().get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("");
    // Also keeps web pages from sending requests: a browser asks before it sends this type to another site.
    let is_json = kind.split(';').next().unwrap().trim().eq_ignore_ascii_case("application/json");
    let stated = request.headers().get(header::CONTENT_LENGTH).and_then(|v| v.to_str().ok()?.parse::<usize>().ok()).unwrap_or(0);
    let mut from = request.into_body().into_data_stream();
    let too_large = || ApiError::new(StatusCode::PAYLOAD_TOO_LARGE, "invalid_request", format!("a request may have at most {MAX_BODY_BYTES} bytes"));
    let refused = if !is_json {
        ApiError::new(StatusCode::UNSUPPORTED_MEDIA_TYPE, "invalid_request", "send application/json")
    } else if stated > MAX_BODY_BYTES {
        too_large()
    } else {
        // A stated length is no reason to take memory.
        let mut body = Received { bytes: Vec::new(), room: room.clone().try_acquire_many_owned(0).expect("never closed") };
        let slow = || ApiError::new(StatusCode::REQUEST_TIMEOUT, "invalid_request", "the request took too long to arrive");
        loop {
            let piece = match next_piece(&mut from, idle, end).await {
                Some(Some(piece)) => piece.map_err(|_| ApiError::new(StatusCode::BAD_REQUEST, "invalid_request", "the body broke off"))?,
                Some(None) => return Ok(body),
                None => return Err(slow()),
            };
            let bytes = body.bytes.len() + piece.len();
            if bytes > MAX_BODY_BYTES {
                break too_large();
            }
            let more = bytes.div_ceil(BODY_UNIT) - body.room.num_permits();
            match room.clone().try_acquire_many_owned(more as u32) {
                Ok(more) => body.room.merge(more),
                Err(_) => break ApiError::busy("too many requests are on their way; try again later"),
            }
            if body.bytes.capacity() < bytes {
                // Whole units, so that the body never has more memory than it has taken room for.
                body.bytes.reserve_exact(bytes.next_multiple_of(BODY_UNIT) - body.bytes.len());
            }
            body.bytes.extend_from_slice(&piece);
        }
    };
    tokio::spawn(async move {
        let mut left = 2 * MAX_BODY_BYTES;
        while let Some(Some(Ok(piece))) = next_piece(&mut from, idle, end).await {
            left = left.saturating_sub(piece.len());
            if left == 0 {
                break;
            }
        }
    });
    Err(refused)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::poll_fn;

    /// A connection, its client, and an answer in `pieces` that has the only place.
    async fn answering(pieces: Vec<Vec<u8>>) -> (Io, TcpStream, BodyDataStream, Arc<Semaphore>) {
        let mut listener = Connections::bind("127.0.0.1:0", Duration::from_secs(30)).await.unwrap();
        let client = TcpStream::connect(listener.address().unwrap()).await.unwrap();
        let (io, _) = listener.accept().await;
        let all = Arc::new(Semaphore::new(1));
        let busy = Busy { conn: io.conn.clone(), places: vec![Arc::new(all.clone().try_acquire_owned().unwrap())] };
        let body = handed_over(busy, Response::new(whole(pieces).0)).into_body().into_data_stream();
        (io, client, body, all)
    }

    async fn flush(io: &mut Io) {
        poll_fn(|cx| Pin::new(&mut *io).poll_flush(cx)).await.unwrap();
    }

    /// If the last piece fills the socket, hyper waits until all is written before it gives the body up.
    #[tokio::test]
    async fn a_place_is_free_at_once_when_all_was_written_before_the_body_is_given_up() {
        let (mut io, _client, mut body, places) = answering(vec![vec![1; 100]]).await;
        assert_eq!(body.next().await.unwrap().unwrap().len(), 100);
        flush(&mut io).await;
        assert_eq!(places.available_permits(), 0, "hyper has the body and may take more of it");
        drop(body);
        assert_eq!(places.available_permits(), 1, "a request that is there already is refused, though the answer before it is written");
    }

    #[tokio::test]
    async fn a_place_is_not_free_before_what_hyper_took_is_written() {
        // What hyper takes after the last time that all was written: the head, a piece, or the end, for which it writes
        // the last chunk of a stream.
        for (what, written, taken) in [("the head", 0, 0), ("a piece", 0, 1), ("the second piece", 1, 1), ("the end", 1, 2)] {
            let (mut io, _client, mut body, places) = answering(vec![vec![1; 100], vec![2; 100]][..written.max(taken).min(2)].to_vec()).await;
            for _ in 0..written {
                assert!(body.next().await.is_some());
                flush(&mut io).await;
            }
            for _ in 0..taken {
                let _ = body.next().await;
            }
            drop(body);
            assert_eq!(places.available_permits(), 0, "{what}");
            flush(&mut io).await;
            assert_eq!(places.available_permits(), 1, "{what}");
        }
    }

    #[tokio::test]
    async fn a_connection_that_ends_gives_its_place_back() {
        let (io, _client, mut body, places) = answering(vec![vec![1; 100]]).await;
        assert!(body.next().await.is_some());
        drop(body);
        assert_eq!(places.available_permits(), 0);
        drop(io);
        assert_eq!(places.available_permits(), 1);
    }
}
