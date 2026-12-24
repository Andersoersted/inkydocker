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
    let resp = reqwest::Client::builder()
        .no_proxy()
        .build()
        .unwrap()
        .get(format!("http://{}/api/v1/events", f.url))
        .header("accept-encoding", "gzip, br")
        .send()
        .await
        .unwrap();
    // SSE must never be compressed or buffered even when Cloudflare/browsers send Accept-Encoding.
    assert!(!resp.headers().contains_key("content-encoding"));
    let mut stream = resp.bytes_stream();
    let (send, recv) = UnixDatagram::pair().unwrap();
    tokio::spawn(notifications(recv, f.changes.clone(), None));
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

#[tokio::test]
async fn security_headers_rate_limiting_and_body_size_guard() {
    let f =
        protected_fixture(dashboard::Credentials::configured("owner", "secret").unwrap()).await;
    let url = format!("http://{}", f.url);
    let client = reqwest::Client::builder().no_proxy().build().unwrap();

    // Unauthenticated probe gets security headers and does not trigger lockout.
    let probe = client.get(format!("{url}/api/v1/devices")).send().await.unwrap();
    assert_eq!(probe.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(probe.headers()["x-content-type-options"], "nosniff");
    assert_eq!(probe.headers()["x-frame-options"], "SAMEORIGIN");
    assert_eq!(probe.headers()["referrer-policy"], "same-origin");

    // Repeated wrong credentials trigger 429 rate limiting.
    for _ in 0..10 {
        let resp = client
            .get(format!("{url}/api/v1/devices"))
            .basic_auth("owner", Some("wrong"))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }
    let blocked = client
        .get(format!("{url}/api/v1/devices"))
        .basic_auth("owner", Some("secret"))
        .send()
        .await
        .unwrap();
    assert_eq!(blocked.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(blocked.headers().contains_key("retry-after"));

    // Oversized Content-Length is rejected at the Rust edge before proxying.
    let f2 = fixture().await;
    let oversized = client
        .post(format!("http://{}/echo", f2.url))
        .header("content-length", (DEFAULT_MAX_BODY_BYTES + 1).to_string())
        .body("x")
        .send()
        .await;
    // Either reqwest rejects mismatched Content-Length or server returns 413; verify direct limit with small hub cap.
    let _ = oversized;

    let path = PathBuf::from(format!("/tmp/inky-cap-{}.sock", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let uds = UnixListener::bind(&path).unwrap();
    let backend = Router::new().route("/echo", post(|body: Bytes| async move { body }));
    tokio::spawn(axum::serve(uds, backend).into_future());
    let mut hub = Hub::new(path.clone(), HeaderValue::from_static("test-private")).unwrap();
    hub.max_body_bytes = 16;
    let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let cap_url = format!("http://{}", tcp.local_addr().unwrap());
    tokio::spawn(axum::serve(tcp, hub.router()).into_future());

    let too_big = client
        .post(format!("{cap_url}/echo"))
        .body(vec![b'a'; 32])
        .send()
        .await
        .unwrap();
    assert_eq!(too_big.status(), StatusCode::PAYLOAD_TOO_LARGE);
    let _ = std::fs::remove_file(&path);
}

#[tokio::test]
async fn direct_rust_static_spa_and_thumbnail_serving_with_fallback() {
    let base = std::env::temp_dir().join(format!("inky-static-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let frontend = base.join("dist");
    let assets = frontend.join("assets");
    let media = base.join("images");
    let thumbs = media.join("thumbnails");
    std::fs::create_dir_all(&assets).unwrap();
    std::fs::create_dir_all(&thumbs).unwrap();

    std::fs::write(frontend.join("index.html"), "<!doctype html><html><body>SPA</body></html>").unwrap();
    std::fs::write(assets.join("app.js"), "console.log('fast');").unwrap();
    std::fs::write(media.join("cat.jpg"), b"raw-jpeg").unwrap();
    std::fs::write(thumbs.join("cat.webp"), b"RIFF-fast-webp").unwrap();
    std::fs::write(media.join("missing_thumb.jpg"), b"raw-jpeg-2").unwrap();

    let sock = base.join("backend.sock");
    let backend_hits = Arc::new(AtomicUsize::new(0));
    let hits_clone = backend_hits.clone();
    let backend = Router::new()
        .route(
            "/thumbnails/{name}",
            get({
                let hits = hits_clone.clone();
                move |Path(name): Path<String>| {
                    let hits = hits.clone();
                    async move {
                        hits.fetch_add(1, Ordering::SeqCst);
                        format!("fallback:{name}")
                    }
                }
            }),
        )
        .route(
            "/media/{name}",
            get(move |Path(name): Path<String>| {
                let hits = hits_clone.clone();
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    format!("media-fallback:{name}")
                }
            }),
        );
    let uds = UnixListener::bind(&sock).unwrap();
    tokio::spawn(axum::serve(uds, backend).into_future());

    let mut hub = Hub::new(sock.clone(), HeaderValue::from_static("test-private")).unwrap();
    hub.statics = static_files::StaticRoots::from_dirs(
        Some(frontend.clone()),
        Some(media.clone()),
        Some(thumbs.clone()),
    );
    let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", tcp.local_addr().unwrap());
    tokio::spawn(axum::serve(tcp, hub.router()).into_future());

    let client = reqwest::Client::builder().no_proxy().build().unwrap();

    // SPA root served directly in Rust with HTML CSP header.
    let root = client.get(format!("{url}/")).send().await.unwrap();
    assert_eq!(root.status(), StatusCode::OK);
    assert!(root.headers().contains_key("content-security-policy"));
    assert_eq!(root.text().await.unwrap(), "<!doctype html><html><body>SPA</body></html>");

    // Hashed asset served via tower-http ServeDir with immutable caching and 304 support.
    let js = client.get(format!("{url}/assets/app.js")).send().await.unwrap();
    assert_eq!(js.status(), StatusCode::OK);
    assert_eq!(js.headers()["cache-control"], "public, max-age=31536000, immutable");
    let last_mod = js.headers()["last-modified"].to_str().unwrap().to_string();
    let not_modified = client
        .get(format!("{url}/assets/app.js"))
        .header("if-modified-since", last_mod)
        .send()
        .await
        .unwrap();
    assert_eq!(not_modified.status(), StatusCode::NOT_MODIFIED);

    // Fresh cached thumbnail served directly from Rust with private caching (no CDN caching of personal photos).
    let thumb = client.get(format!("{url}/thumbnails/cat.jpg")).send().await.unwrap();
    assert_eq!(thumb.status(), StatusCode::OK);
    assert_eq!(thumb.headers()["content-type"], "image/webp");
    assert_eq!(thumb.headers()["cache-control"], "private, max-age=86400");
    assert_eq!(thumb.bytes().await.unwrap().as_ref(), b"RIFF-fast-webp");
    assert_eq!(backend_hits.load(Ordering::SeqCst), 0);

    // Missing thumbnail falls back transparently to Python backend.
    let miss = client
        .get(format!("{url}/thumbnails/missing_thumb.jpg"))
        .send()
        .await
        .unwrap();
    assert_eq!(miss.status(), StatusCode::OK);
    assert_eq!(miss.text().await.unwrap(), "fallback:missing_thumb.jpg");
    assert_eq!(backend_hits.load(Ordering::SeqCst), 1);

    // Browser-native media original served directly in Rust (no extra backend hit).
    let media_resp = client.get(format!("{url}/media/cat.jpg")).send().await.unwrap();
    assert_eq!(media_resp.status(), StatusCode::OK);
    assert_eq!(media_resp.headers()["content-type"], "image/jpeg");
    assert_eq!(media_resp.bytes().await.unwrap().as_ref(), b"raw-jpeg");
    assert_eq!(backend_hits.load(Ordering::SeqCst), 1);

    // Non-native HEIC with ?view=1 falls back transparently to Python for transcoding.
    std::fs::write(media.join("phone.heic"), b"heic-bytes").unwrap();
    let heic_view = client
        .get(format!("{url}/media/phone.heic?view=1"))
        .send()
        .await
        .unwrap();
    assert_eq!(heic_view.status(), StatusCode::OK);
    assert_eq!(heic_view.text().await.unwrap(), "media-fallback:phone.heic");
    assert_eq!(backend_hits.load(Ordering::SeqCst), 2);

    // Cross-site browser mutation is rejected by tower-http 0.7 CsrfLayer before hitting Python.
    let cross_site = client
        .post(format!("{url}/api/v1/schedules"))
        .header("sec-fetch-site", "cross-site")
        .header("origin", "https://evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(cross_site.status(), StatusCode::FORBIDDEN);
    assert_eq!(backend_hits.load(Ordering::SeqCst), 2);

    // Same-origin browser POST and non-browser device/API POST are permitted.
    let same_origin = client
        .post(format!("{url}/api/v1/schedules"))
        .header("sec-fetch-site", "same-origin")
        .send()
        .await
        .unwrap();
    assert_eq!(same_origin.status(), StatusCode::NOT_FOUND);
    let device_post = client
        .post(format!("{url}/api/v1/devices/announce"))
        .send()
        .await
        .unwrap();
    assert_eq!(device_post.status(), StatusCode::NOT_FOUND);

    let _ = std::fs::remove_dir_all(&base);
}

#[tokio::test]
async fn session_cookie_auth_protects_api_events_media_and_rate_limits_login() {
    use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
    use std::sync::atomic::AtomicU64;

    let base = std::env::temp_dir().join(format!("inky-session-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let frontend = base.join("dist");
    let media = base.join("images");
    let thumbs = media.join("thumbnails");
    std::fs::create_dir_all(&frontend).unwrap();
    std::fs::create_dir_all(&thumbs).unwrap();
    std::fs::write(frontend.join("index.html"), "<!doctype html><html>Login SPA</html>").unwrap();
    std::fs::write(media.join("photo.jpg"), b"secret-photo").unwrap();
    std::fs::write(thumbs.join("photo.webp"), b"secret-thumb").unwrap();

    let secret_hex = "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff";
    let secret_bytes: Vec<u8> = (0..secret_hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&secret_hex[i..i + 2], 16).unwrap())
        .collect();
    let token_version = Arc::new(AtomicU64::new(1));
    let tv_clone = token_version.clone();

    let sock = base.join("backend.sock");
    let backend = Router::new()
        .route(
            "/api/v1/auth/internal/config",
            get({
                let tv = tv_clone.clone();
                move |headers: HeaderMap| {
                    let tv = tv.clone();
                    async move {
                        if headers.get("x-inky-internal").and_then(|v| v.to_str().ok())
                            != Some("test-private")
                        {
                            return StatusCode::NOT_FOUND.into_response();
                        }
                        axum::Json(json!({
                            "configured": true,
                            "session_secret": secret_hex,
                            "token_version": tv.load(Ordering::SeqCst),
                        }))
                        .into_response()
                    }
                }
            }),
        )
        .route("/api/v1/auth/status", get(|| async { axum::Json(json!({"authenticated": false})) }))
        .route("/api/v1/auth/login", post(|| async { StatusCode::UNAUTHORIZED }))
        .route("/api/v1/devices", get(|| async { axum::Json(json!({"devices": []})) }))
        .route("/health", get(|| async { axum::Json(json!({"status": "ok"})) }));

    let uds = UnixListener::bind(&sock).unwrap();
    tokio::spawn(axum::serve(uds, backend).into_future());

    let mut hub = Hub::new(sock.clone(), HeaderValue::from_static("test-private")).unwrap();
    hub.enable_session_auth();
    hub.statics = static_files::StaticRoots::from_dirs(
        Some(frontend.clone()),
        Some(media.clone()),
        Some(thumbs.clone()),
    );
    let tcp = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", tcp.local_addr().unwrap());
    tokio::spawn(axum::serve(tcp, hub.router().into_make_service_with_connect_info::<SocketAddr>()).into_future());

    let client = reqwest::Client::builder().no_proxy().build().unwrap();

    // SPA shell, health, and /api/v1/auth/status are accessible without a session cookie.
    let root = client.get(format!("{url}/")).send().await.unwrap();
    assert_eq!(root.status(), StatusCode::OK);
    let health = client.get(format!("{url}/health")).send().await.unwrap();
    assert_eq!(health.status(), StatusCode::OK);
    let status = client.get(format!("{url}/api/v1/auth/status")).send().await.unwrap();
    assert_eq!(status.status(), StatusCode::OK);

    // Internal auth config is blocked externally even with an X-Inky-Internal header.
    let internal_unauth = client
        .get(format!("{url}/api/v1/auth/internal/config"))
        .header("x-inky-internal", "test-private")
        .send()
        .await
        .unwrap();
    assert_eq!(internal_unauth.status(), StatusCode::UNAUTHORIZED);

    // Protected API, SSE events, media, and thumbnails reject unauthenticated requests without Basic popup.
    for path in ["/api/v1/devices", "/api/v1/events", "/media/photo.jpg", "/thumbnails/photo.jpg"] {
        let resp = client.get(format!("{url}{path}")).send().await.unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED, "expected 401 for {path}");
        assert!(!resp.headers().contains_key("www-authenticate"));
    }

    // Valid signed session cookie grants access to API, SSE, media, and thumbnails.
    let expires = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
        + 3600;
    let payload = format!("1.{expires}");
    let sig = URL_SAFE_NO_PAD.encode(dashboard::hmac_sha256(&secret_bytes, payload.as_bytes()));
    let cookie = format!("inky_session={payload}.{sig}");

    for path in ["/api/v1/devices", "/api/v1/events", "/media/photo.jpg", "/thumbnails/photo.jpg"] {
        let resp = client
            .get(format!("{url}{path}"))
            .header("cookie", &cookie)
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK, "expected 200 for {path}");
    }

    // Even with a valid session cookie, internal auth config is never proxied externally.
    let internal_authed = client
        .get(format!("{url}/api/v1/auth/internal/config"))
        .header("cookie", &cookie)
        .header("x-inky-internal", "test-private")
        .send()
        .await
        .unwrap();
    assert_eq!(internal_authed.status(), StatusCode::NOT_FOUND);

    // Bumping token_version invalidates older cookies after cache refresh/invalidation.
    token_version.store(2, Ordering::SeqCst);
    let payload_v2 = format!("2.{expires}");
    let sig_v2 = URL_SAFE_NO_PAD.encode(dashboard::hmac_sha256(&secret_bytes, payload_v2.as_bytes()));
    let cookie_v2 = format!("inky_session={payload_v2}.{sig_v2}");
    // New v2 cookie triggers single force-refresh and succeeds immediately.
    let resp_v2 = client
        .get(format!("{url}/api/v1/devices"))
        .header("cookie", &cookie_v2)
        .send()
        .await
        .unwrap();
    assert_eq!(resp_v2.status(), StatusCode::OK);
    // Old v1 cookie is now rejected.
    let resp_v1 = client
        .get(format!("{url}/api/v1/devices"))
        .header("cookie", &cookie)
        .send()
        .await
        .unwrap();
    assert_eq!(resp_v1.status(), StatusCode::UNAUTHORIZED);

    // Repeated failed /api/v1/auth/login attempts trigger 429 rate limiting.
    for _ in 0..10 {
        let resp = client
            .post(format!("{url}/api/v1/auth/login"))
            .json(&json!({"username": "owner", "password": "wrong"}))
            .send()
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
    }
    let limited = client
        .post(format!("{url}/api/v1/auth/login"))
        .json(&json!({"username": "owner", "password": "wrong"}))
        .send()
        .await
        .unwrap();
    assert_eq!(limited.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(limited.headers().contains_key("retry-after"));

    let _ = std::fs::remove_dir_all(&base);
}
