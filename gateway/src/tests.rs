//! Loopback WebSocket and private Unix socket tests. No real devices required.
use super::*;
use axum::{Json, body::Bytes, extract::Path};
use futures_util::SinkExt;
use serde_json::{Value, json};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use tokio::{
    net::{TcpStream, UnixListener},
    time::timeout,
};
use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream, connect_async,
    tungstenite::{Message, client::IntoClientRequest},
};

const LIMIT: Duration = Duration::from_secs(3);
const TEST_DIGEST: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const JPEG: &[u8] = b"pretend-jpeg";
type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;

struct Fixture {
    path: PathBuf,
    url: String,
    changes: broadcast::Sender<Change>,
    stage: Arc<AtomicUsize>,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

async fn mock(
    State(stage): State<Arc<AtomicUsize>>,
    Path(action): Path<String>,
    headers: HeaderMap,
    Json(input): Json<Value>,
) -> Response {
    if headers
        .get("x-inky-internal")
        .is_none_or(|v| v != "test-private")
        || headers.get("x-inky-key").is_none_or(|v| v != "test-key")
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if !matches!(action.as_str(), "auth" | "pair" | "hello")
        && headers["x-inky-session"] != "current"
    {
        return StatusCode::CONFLICT.into_response();
    }
    let body = match action.as_str() {
        "pair" | "auth" | "disconnect" => json!({"ok":true}),
        "hello" => json!({"device_id":7,"session":"current","orientation":"landscape"}),
        "poll" => {
            let item = match stage.load(Ordering::SeqCst) {
                1 => json!({"type":"offer","id":"one","size":JPEG.len(),"resolution":[800,480],
                    "profile":"six","force":true,"sha256":TEST_DIGEST}),
                3 => json!({"type":"reboot","id":"reset"}),
                5 => return StatusCode::UNAUTHORIZED.into_response(),
                _ => Value::Null,
            };
            json!({"work":item,"orientation":"landscape"})
        }
        "need" if input["id"] == "one" => {
            stage.store(2, Ordering::SeqCst);
            return JPEG.into_response();
        }
        "ack" if input["id"] == "one" => {
            stage.store(3, Ordering::SeqCst);
            json!({"ok":true})
        }
        "result" if input["id"] == "reset" => {
            stage.store(4, Ordering::SeqCst);
            json!({"ok":true})
        }
        _ => return StatusCode::BAD_REQUEST.into_response(),
    };
    Json(body).into_response()
}

async fn fixture() -> Fixture {
    protected_fixture(None).await
}

async fn protected_fixture(auth: Option<dashboard::Credentials>) -> Fixture {
    static NUMBER: AtomicUsize = AtomicUsize::new(1);
    let path = PathBuf::from(format!(
        "/tmp/inky-test-{}-{}.sock",
        std::process::id(),
        NUMBER.fetch_add(1, Ordering::Relaxed)
    ));
    let stage = Arc::new(AtomicUsize::new(0));
    let backend = Router::new()
        .route("/api/v1/pi/internal/{action}", post(mock))
        .route("/stream", post(|body: Body| async move { body }))
        .route(
            "/echo",
            post(|headers: HeaderMap, data: Bytes| async move {
                if headers.contains_key("x-inky-internal") || headers.contains_key("x-inky-key") {
                    return StatusCode::FORBIDDEN.into_response();
                }
                data.into_response()
            }),
        )
        .route(
            "/device/v1/release/image",
            get(|headers: HeaderMap| async move {
                assert_eq!(headers["range"], "bytes=0-2");
                (
                    StatusCode::PARTIAL_CONTENT,
                    [("content-range", "bytes 0-2/9")],
                    "abc",
                )
            }),
        )
        .with_state(stage.clone());
    let uds = UnixListener::bind(&path).unwrap();
    tokio::spawn(axum::serve(uds, backend).into_future());
    let mut hub = Hub::new(path.clone(), HeaderValue::from_static("test-private")).unwrap();
    hub.auth = auth;
    let changes = hub.changes.clone();
    let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = tcp.local_addr().unwrap().to_string();
    tokio::spawn(axum::serve(tcp, hub.router()).into_future());
    Fixture {
        path,
        url,
        changes,
        stage,
    }
}

async fn text(socket: &mut Socket) -> Value {
    let msg = timeout(LIMIT, socket.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    serde_json::from_str(msg.into_text().unwrap().as_str()).unwrap()
}

async fn transmit(socket: &mut Socket, msg: Value) {
    socket
        .send(Message::Text(msg.to_string().into()))
        .await
        .unwrap();
}

async fn connected(f: &Fixture) -> Socket {
    let mut request = format!("ws://{}{CONNECT_PATH}", f.url)
        .into_client_request()
        .unwrap();
    request
        .headers_mut()
        .insert("x-inky-key", HeaderValue::from_static("test-key"));
    let (mut socket, _) = connect_async(request).await.unwrap();
    transmit(
        &mut socket,
        json!({"type":"hello","shown":null,"info":{
            "hostname":"test","model":"Inky","resolution":[800,480],"version":"1",
            "revision":"dev","os":"test","inky_version":"2.7.1","address":"127.0.0.1",
            "metrics":{"cpu":1.0,"memory":2.0,"disk":3.0}
        }}),
    )
    .await;
    assert_eq!(text(&mut socket).await["type"], "ready");
    socket
}

fn wake(f: &Fixture, stage: usize) {
    f.stage.store(stage, Ordering::SeqCst);
    f.changes
        .send(Change {
            topic: "devices".into(),
            device_id: Some(7),
            ui_only: false,
        })
        .unwrap();
}

#[tokio::test]
async fn scoped_offer_binary_confirmation_maintenance_and_revocation() {
    let f = fixture().await;
    let mut ws = connected(&f).await;
    wake(&f, 1);
    assert_eq!(text(&mut ws).await["id"], "one");
    transmit(&mut ws, json!({"type":"need","id":"one"})).await;
    let bytes = timeout(LIMIT, ws.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap()
        .into_data();
    assert_eq!(bytes.as_ref(), JPEG);
    transmit(
        &mut ws,
        json!({"type":"ack","id":"one","sha256":TEST_DIGEST,"matched":false}),
    )
    .await;
    assert_eq!(text(&mut ws).await["type"], "reboot");
    transmit(
        &mut ws,
        json!({"type":"result","id":"reset","status":"success"}),
    )
    .await;
    timeout(LIMIT, async {
        while f.stage.load(Ordering::SeqCst) != 4 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    wake(&f, 5);
    assert!(!matches!(
        timeout(LIMIT, ws.next()).await.unwrap(),
        Some(Ok(Message::Binary(_) | Message::Text(_)))
    ));
}

#[tokio::test]
async fn malformed_or_cross_device_request_is_never_dispatched() {
    let f = fixture().await;
    assert!(
        connect_async(format!("ws://{}{CONNECT_PATH}", f.url))
            .await
            .is_err()
    );
    for input in [
        json!({"type":"need","id":"other"}),
        json!({"type":"unexpected"}),
    ] {
        let mut ws = connected(&f).await;
        wake(&f, 1);
        assert_eq!(text(&mut ws).await["type"], "offer");
        transmit(&mut ws, input).await;
        assert!(!matches!(
            timeout(LIMIT, ws.next()).await.unwrap(),
            Some(Ok(Message::Binary(_)))
        ));
        assert_eq!(f.stage.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn proxy_delivers_first_response_chunk_before_upload_finishes() {
    let f = fixture().await;
    let (writer, reader) = tokio::sync::mpsc::channel(1);
    let stream = tokio_stream::wrappers::ReceiverStream::new(reader);
    writer.send(Ok::<_, Infallible>("a")).await.unwrap();
    // Withhold the trailing bytes until the echo reaches us. Buffering in
    // either direction would leave both peers waiting for each other.
    timeout(LIMIT, async {
        let mut reply = reqwest::Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .post(format!("http://{}/stream", f.url))
            .body(reqwest::Body::wrap_stream(stream))
            .send()
            .await
            .unwrap();
        assert_eq!(reply.chunk().await.unwrap().unwrap(), "a");
        writer.send(Ok("b")).await.unwrap();
        drop(writer);
        assert_eq!(reply.bytes().await.unwrap(), "b");
    })
    .await
    .expect("proxy buffered the stream");
}

#[tokio::test]
async fn proxy_strips_private_headers_streams_uploads_and_preserves_ranges() {
    let f = fixture().await;
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let url = format!("http://{}", f.url);
    let data = vec![23; 131072];
    let reply = client
        .post(format!("{url}/echo"))
        .header("x-inky-internal", "test-private")
        .header("x-inky-key", "test-key")
        .body(data.clone())
        .send()
        .await
        .unwrap();
    assert_eq!(reply.bytes().await.unwrap().as_ref(), data);
    let reply = client
        .get(format!("{url}/device/v1/release/image"))
        .header("range", "bytes=0-2")
        .send()
        .await
        .unwrap();
    assert_eq!(reply.status(), StatusCode::PARTIAL_CONTENT);
    assert_eq!(reply.headers()["content-range"], "bytes 0-2/9");
    let reply = client
        .post(format!("{url}/api/v1/pi/internal/auth"))
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(reply.status(), StatusCode::NOT_FOUND);
    let reply = client
        .post(format!("{url}{PAIR_PATH}"))
        .header("x-inky-key", "test-key")
        .json(&json!({"phase":"ready"}))
        .send()
        .await
        .unwrap();
    assert!(reply.status().is_success());
    let reply = client
        .post(format!("{url}{PAIR_PATH}"))
        .header("x-inky-key", "test-key")
        .body(vec![0; MAX_TEXT + 1])
        .send()
        .await
        .unwrap();
    assert_eq!(reply.status(), StatusCode::PAYLOAD_TOO_LARGE);
}

#[tokio::test]
async fn dashboard_forwards_only_small_known_invalidation_events() {
    let f = fixture().await;
    let mut stream = reqwest::Client::builder()
        .no_proxy()
        .build()
        .unwrap()
        .get(format!("http://{}/api/v1/events", f.url))
        .send()
        .await
        .unwrap()
        .bytes_stream();
    let (send, recv) = UnixDatagram::pair().unwrap();
    tokio::spawn(notifications(recv, f.changes.clone()));
    send.send(br#"{"topic":"unknown"}"#).await.unwrap();
    send.send(br#"{"topic":"devices","device_id":7,"private":"ignored"}"#)
        .await
        .unwrap();
    let bytes = timeout(LIMIT, stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let data = std::str::from_utf8(&bytes)
        .unwrap()
        .trim()
        .strip_prefix("data:")
        .unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(data).unwrap(),
        json!({"topic":"devices","device_id":7})
    );
}

#[tokio::test]
async fn dashboard_login_protects_api_and_events_but_devices_authenticate_independently() {
    let f =
        protected_fixture(dashboard::Credentials::configured("owner", "example").unwrap()).await;
    let url = format!("http://{}", f.url);
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    for path in ["/", "/api/v1/events", "/api/v1/devices", "/media/file.jpg"] {
        let response = client.get(format!("{url}{path}")).send().await.unwrap();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert!(response.headers().contains_key("www-authenticate"));
    }
    let bad = client
        .get(format!("{url}/api/v1/events"))
        .basic_auth("owner", Some("wrong"))
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), StatusCode::UNAUTHORIZED);
    let ok = client
        .get(format!("{url}/api/v1/events"))
        .basic_auth("owner", Some("example"))
        .send()
        .await
        .unwrap();
    assert!(ok.status().is_success());
    let _socket = connected(&f).await;
    let no_key = client
        .post(format!("{url}{PAIR_PATH}"))
        .basic_auth("owner", Some("example"))
        .json(&json!({}))
        .send()
        .await
        .unwrap();
    assert_eq!(no_key.status(), StatusCode::UNAUTHORIZED);
}
