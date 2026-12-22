//! Static SPA, media, and cached WebP thumbnail serving backed by `tower-http::fs`.
//! Missing/stale thumbnails and `?view=1` HEIC transcodes fall back transparently to Python.
use axum::{
    extract::Request,
    http::{HeaderMap, HeaderValue, Method, StatusCode, Uri, header},
    response::{IntoResponse, Response},
};
use std::path::{Path, PathBuf};
use tower::ServiceExt;
use tower_http::services::{ServeDir, ServeFile};

#[derive(Clone, Default)]
pub(crate) struct StaticRoots {
    pub(crate) frontend: Option<PathBuf>,
    pub(crate) media: Option<PathBuf>,
    pub(crate) thumbnails: Option<PathBuf>,
}

impl StaticRoots {
    pub(crate) fn from_dirs(
        frontend: Option<PathBuf>,
        media: Option<PathBuf>,
        thumbnails: Option<PathBuf>,
    ) -> Self {
        Self {
            frontend: frontend.and_then(|p| std::fs::canonicalize(p).ok()),
            media: media.and_then(|p| std::fs::canonicalize(p).ok()),
            thumbnails: thumbnails.and_then(|p| std::fs::canonicalize(p).ok()),
        }
    }
}

fn safe_single_name(name: &str) -> Option<&str> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
    {
        return None;
    }
    Some(name)
}

async fn canonical_within(base: &Path, candidate: PathBuf) -> Option<PathBuf> {
    let resolved = tokio::fs::canonicalize(candidate).await.ok()?;
    resolved.starts_with(base).then_some(resolved)
}

async fn serve_single_file(
    path: PathBuf,
    req: Request,
    content_type: Option<&'static str>,
    cache_control: &'static str,
) -> Option<Response> {
    let mut resp = ServeFile::new(path).oneshot(req).await.ok()?.into_response();
    if resp.status() == StatusCode::NOT_FOUND {
        return None;
    }
    let headers = resp.headers_mut();
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache_control));
    if let Some(mime) = content_type {
        headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(mime));
    }
    Some(resp)
}

/// Serves a fresh cached `.webp` thumbnail via `tower_http::services::ServeFile`.
/// Returns `None` when missing or older than the source so Flask generates it on demand.
pub(crate) async fn try_serve_thumbnail(
    roots: &StaticRoots,
    method: &Method,
    uri: &Uri,
    headers: &HeaderMap,
) -> Option<Response> {
    if !matches!(*method, Method::GET | Method::HEAD) {
        return None;
    }
    let raw_name = uri.path().strip_prefix("/thumbnails/")?;
    let (Some(media_root), Some(thumb_root)) = (&roots.media, &roots.thumbnails) else {
        return None;
    };
    let filename = safe_single_name(raw_name)?;
    let source = canonical_within(media_root, media_root.join(filename)).await?;
    let source_meta = tokio::fs::metadata(&source).await.ok()?;
    if !source_meta.is_file() {
        return None;
    }
    let stem = Path::new(filename).file_stem()?.to_str()?;
    let thumb_name = format!("{stem}.webp");
    safe_single_name(&thumb_name)?;
    let thumb = canonical_within(thumb_root, thumb_root.join(thumb_name)).await?;
    let thumb_meta = tokio::fs::metadata(&thumb).await.ok()?;
    if !thumb_meta.is_file() {
        return None;
    }
    if thumb_meta.modified().ok()? < source_meta.modified().ok()? {
        return None;
    }
    let sub_req = build_head_request(method, uri, headers)?;
    serve_single_file(thumb, sub_req, Some("image/webp"), "private, max-age=86400").await
}

/// Serves browser-native media originals via `tower_http::services::ServeFile`
/// (with Range, Last-Modified, and streaming support). Falls back to Flask for `?view=1` HEIC.
pub(crate) async fn try_serve_media(
    roots: &StaticRoots,
    method: &Method,
    uri: &Uri,
    headers: &HeaderMap,
) -> Option<Response> {
    if !matches!(*method, Method::GET | Method::HEAD) {
        return None;
    }
    let raw_name = uri.path().strip_prefix("/media/")?;
    let media_root = roots.media.as_ref()?;
    let filename = safe_single_name(raw_name)?;
    let lower = filename.to_ascii_lowercase();
    let is_native = lower.ends_with(".jpg")
        || lower.ends_with(".jpeg")
        || lower.ends_with(".png")
        || lower.ends_with(".webp")
        || lower.ends_with(".gif");
    let wants_view_transcode = uri
        .query()
        .is_some_and(|q| q.split('&').any(|pair| pair == "view=1"));
    if wants_view_transcode && !is_native {
        return None;
    }
    let source = canonical_within(media_root, media_root.join(filename)).await?;
    let sub_req = build_head_request(method, uri, headers)?;
    serve_single_file(source, sub_req, None, "private, max-age=3600").await
}

/// Serves built React SPA static files via `tower_http::services::ServeDir` + `ServeFile`.
pub(crate) async fn try_serve_spa(
    roots: &StaticRoots,
    method: &Method,
    uri: &Uri,
    headers: &HeaderMap,
) -> Option<Response> {
    if !matches!(*method, Method::GET | Method::HEAD) {
        return None;
    }
    let frontend_root = roots.frontend.as_ref()?;
    let path = uri.path();
    if path == "/health"
        || path.starts_with("/api/")
        || path.starts_with("/media/")
        || path.starts_with("/thumbnails/")
        || path.starts_with("/device/")
    {
        return None;
    }
    let sub_req = build_head_request(method, uri, headers)?;
    let mut resp = if path.starts_with("/assets/") {
        ServeDir::new(frontend_root)
            .oneshot(sub_req)
            .await
            .ok()?
            .into_response()
    } else {
        ServeDir::new(frontend_root)
            .fallback(ServeFile::new(frontend_root.join("index.html")))
            .oneshot(sub_req)
            .await
            .ok()?
            .into_response()
    };
    if resp.status().is_success() || resp.status() == StatusCode::NOT_MODIFIED {
        let cache = if path.starts_with("/assets/") {
            "public, max-age=31536000, immutable"
        } else {
            "no-cache"
        };
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static(cache));
    }
    Some(resp)
}

fn build_head_request(method: &Method, uri: &Uri, headers: &HeaderMap) -> Option<Request> {
    let mut builder = Request::builder().method(method.clone()).uri(uri.clone());
    for (name, value) in headers {
        builder = builder.header(name, value);
    }
    builder.body(axum::body::Body::empty()).ok()
}
