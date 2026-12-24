//! The only public listener. Gunicorn accepts short requests on a private
//! Unix socket, keeping device sockets and dashboard streams off its threads.
mod dashboard;
mod device;
mod security;
mod static_files;
#[cfg(test)]
mod tests;

use axum::{
    Router,
    body::Body,
    extract::{DefaultBodyLimit, Request, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{get, post},
};
use futures_util::StreamExt;
use inky_protocol::{CONNECT_PATH, MAX_TEXT, PAIR_PATH};
use serde::{Deserialize, Serialize};
use std::{
    convert::Infallible,
    env,
    net::SocketAddr,
    os::unix::fs::FileTypeExt,
    path::PathBuf,
    time::Duration,
};
use tokio::{
    net::{TcpListener, UnixDatagram},
    sync::broadcast,
};
use tokio_stream::wrappers::BroadcastStream;
use tower_http::{
    compression::CompressionLayer, csrf::CsrfLayer, limit::RequestBodyLimitLayer,
};

const DEFAULT_MAX_BODY_BYTES: usize = 50 * 1024 * 1024;

#[derive(Clone, Debug, Deserialize, Serialize)]
struct Change {
    topic: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    device_id: Option<i64>,
    #[serde(skip)]
    ui_only: bool,
}

#[derive(Clone)]
struct Hub {
    backend: reqwest::Client,
    secret: HeaderValue,
    changes: broadcast::Sender<Change>,
    auth: Option<dashboard::Credentials>,
    session_auth: Option<dashboard::SessionAuth>,
    limiter: security::AuthLimiter,
    statics: static_files::StaticRoots,
    max_body_bytes: usize,
}

impl Hub {
    fn new(socket: PathBuf, secret: HeaderValue) -> Result<Self, reqwest::Error> {
        let backend = reqwest::Client::builder()
            .unix_socket(socket)
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(3))
            .timeout(Duration::from_secs(180))
            .build()?;
        Ok(Self {
            backend,
            secret,
            changes: broadcast::channel(128).0,
            auth: None,
            session_auth: None,
            limiter: security::AuthLimiter::new(10, Duration::from_secs(60)),
            statics: static_files::StaticRoots::default(),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
        })
    }

    fn enable_session_auth(&mut self) {
        self.session_auth = Some(dashboard::SessionAuth::new(
            self.backend.clone(),
            self.secret.clone(),
        ));
    }

    fn router(self) -> Router {
        let auth_state = dashboard::AuthState {
            credentials: self.auth.clone(),
            session: self.session_auth.clone(),
            limiter: self.limiter.clone(),
        };
        let max_body = self.max_body_bytes;
        Router::new()
            .route(
                PAIR_PATH,
                post(device::pair).layer(DefaultBodyLimit::max(MAX_TEXT)),
            )
            .route(CONNECT_PATH, get(device::connect))
            .route("/api/v1/events", get(events))
            .fallback(proxy)
            .layer(RequestBodyLimitLayer::new(max_body))
            .layer(CsrfLayer::new())
            .layer(CompressionLayer::new())
            .layer(axum::middleware::from_fn_with_state(
                auth_state,
                dashboard::authorize,
            ))
            .layer(axum::middleware::from_fn(security::html_csp))
            .layer(security::permissions_policy_layer())
            .layer(security::referrer_policy_layer())
            .layer(security::frame_options_layer())
            .layer(security::nosniff_layer())
            .with_state(self)
    }
}

async fn events(State(hub): State<Hub>) -> Response {
    // The dashboard path stays behind the same login as the SPA. Only
    // invalidation topics cross this stream. On overflow invalidate all.
    let stream = BroadcastStream::new(hub.changes.subscribe()).map(|change| {
        let event = change.unwrap_or_else(|_| Change {
            topic: "all".into(),
            device_id: None,
            ui_only: true,
        });
        Ok::<_, Infallible>(Event::default().data(serde_json::json!(event).to_string()))
    });
    let mut response = Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response();
    response
        .headers_mut()
        .insert("x-accel-buffering", HeaderValue::from_static("no"));
    response
}

async fn notifications(
    socket: UnixDatagram,
    changes: broadcast::Sender<Change>,
    session_auth: Option<dashboard::SessionAuth>,
) {
    let mut buf = [0; 1024];
    while let Ok(n) = socket.recv(&mut buf).await {
        if let Ok(change) = serde_json::from_slice::<Change>(&buf[..n]) {
            if change.topic == "auth" {
                if let Some(session) = &session_auth {
                    session.invalidate().await;
                }
                continue;
            }
            if matches!(
                change.topic.as_str(),
                "devices" | "content" | "schedules" | "immich" | "ai-status" | "all"
            ) {
                let _ = changes.send(change);
            }
        }
    }
}

fn strip_connection_headers(headers: &mut HeaderMap) {
    if let Some(connection) = headers.remove(header::CONNECTION)
        && let Ok(value) = connection.to_str()
    {
        for name in value.split(',') {
            headers.remove(name.trim());
        }
    }
    for name in [
        "keep-alive",
        "transfer-encoding",
        "upgrade",
        "te",
        "trailer",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "x-inky-internal",
        "x-inky-session",
        "x-inky-key",
    ] {
        headers.remove(name);
    }
}

async fn proxy(State(hub): State<Hub>, request: Request) -> Result<Response, StatusCode> {
    let (mut parts, body) = request.into_parts();
    let path = parts.uri.path_and_query().map_or("/", |s| s.as_str());
    if !path.starts_with('/')
        || path.starts_with("/api/v1/pi/internal/")
        || path.starts_with("/api/v1/auth/internal/")
    {
        return Err(StatusCode::NOT_FOUND);
    }
    if let Some(response) =
        static_files::try_serve_thumbnail(&hub.statics, &parts.method, &parts.uri, &parts.headers)
            .await
    {
        return Ok(response);
    }
    if let Some(response) =
        static_files::try_serve_media(&hub.statics, &parts.method, &parts.uri, &parts.headers).await
    {
        return Ok(response);
    }
    if let Some(response) =
        static_files::try_serve_spa(&hub.statics, &parts.method, &parts.uri, &parts.headers).await
    {
        return Ok(response);
    }
    let body_present = parts.headers.contains_key(header::CONTENT_LENGTH)
        || parts.headers.contains_key(header::TRANSFER_ENCODING)
        || parts.version == axum::http::Version::HTTP_2;
    strip_connection_headers(&mut parts.headers);
    let mut request = hub
        .backend
        .request(parts.method, format!("http://localhost{path}"))
        .headers(parts.headers);
    if body_present {
        request = request.body(reqwest::Body::wrap_stream(body.into_data_stream()));
    }
    let upstream = request.send().await.map_err(|_| StatusCode::BAD_GATEWAY)?;
    let mut response = Response::builder().status(upstream.status());
    let mut headers = upstream.headers().clone();
    strip_connection_headers(&mut headers);
    *response.headers_mut().unwrap() = headers;
    response
        .body(Body::from_stream(upstream.bytes_stream()))
        .map_err(|_| StatusCode::BAD_GATEWAY)
}

fn remove_stale_socket(path: &str) -> std::io::Result<()> {
    if std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_socket()) {
        std::fs::remove_file(path)?;
    }
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bind = env::var("INKY_BIND").unwrap_or_else(|_| "0.0.0.0:5001".into());
    let backend =
        env::var("INKY_BACKEND_SOCKET").unwrap_or_else(|_| "/tmp/inky-backend.sock".into());
    let path = env::var("INKY_EVENTS_SOCKET").unwrap_or_else(|_| "/tmp/inky-events.sock".into());
    let mut secret = HeaderValue::from_str(&env::var("INKY_INTERNAL_TOKEN")?)?;
    if secret.is_empty() {
        return Err("Missing private socket token".into());
    }
    secret.set_sensitive(true);
    let mut hub = Hub::new(backend.into(), secret)?;
    let basic_user = env::var("INKY_DASHBOARD_USER").unwrap_or_default();
    let basic_pass = env::var("INKY_DASHBOARD_PASSWORD").unwrap_or_default();
    let disable_auth = env::var("INKY_DISABLE_AUTH")
        .map(|v| v.eq_ignore_ascii_case("true") || v == "1")
        .unwrap_or(false);
    if !disable_auth {
        match dashboard::Credentials::configured(&basic_user, &basic_pass) {
            Ok(Some(creds)) => hub.auth = Some(creds),
            Ok(None) => hub.enable_session_auth(),
            Err(msg) => {
                eprintln!(
                    "Warning: {msg} Falling back to built-in web login."
                );
                hub.enable_session_auth();
            }
        }
    }
    hub.statics = static_files::StaticRoots::from_dirs(
        env::var("INKY_FRONTEND_DIR")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from),
        env::var("INKY_MEDIA_DIR")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from),
        env::var("INKY_THUMBNAIL_DIR")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from),
    );
    if let Some(bytes) = env::var("INKY_MAX_BODY_BYTES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= MAX_TEXT)
    {
        hub.max_body_bytes = bytes;
    }
    let listener = TcpListener::bind(bind).await?;
    remove_stale_socket(&path)?;
    let events = UnixDatagram::bind(&path)?;
    tokio::spawn(notifications(
        events,
        hub.changes.clone(),
        hub.session_auth.clone(),
    ));
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    // Closing SSE and WebSocket connections is deliberate on shutdown. Each
    // agent sends its last durable receipt when the container comes back.
    let service = hub
        .router()
        .into_make_service_with_connect_info::<SocketAddr>();
    tokio::select! {
        result = axum::serve(listener, service).into_future() => result?,
        _ = term.recv() => (),
        _ = tokio::signal::ctrl_c() => (),
    }
    let _ = std::fs::remove_file(path);
    Ok(())
}
