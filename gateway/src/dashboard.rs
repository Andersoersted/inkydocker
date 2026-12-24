//! Dashboard authentication: optional HTTP Basic auth (via env vars) or
//! built-in HMAC-SHA256 session cookies created by the first-run setup & login UI.
use crate::security::{AuthLimiter, client_ip};
use axum::{
    extract::{Request, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use base64::{
    Engine,
    engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
};
use inky_protocol::{CONNECT_PATH, PAIR_PATH};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use subtle::ConstantTimeEq;
use tokio::sync::RwLock;

const SESSION_COOKIE_NAME: &str = "inky_session";
const SESSION_CONFIG_TTL: Duration = Duration::from_secs(30);

#[derive(Clone)]
pub(super) struct Credentials([u8; 32]);

impl Credentials {
    pub(super) fn configured(user: &str, password: &str) -> Result<Option<Self>, &'static str> {
        if user.is_empty() && password.is_empty() {
            return Ok(None);
        }
        if user.trim().is_empty() || user.contains(':') || password.is_empty() {
            return Err(
                "Set both INKY_DASHBOARD_USER and INKY_DASHBOARD_PASSWORD. Usernames cannot contain a colon.",
            );
        }
        let encoded = STANDARD.encode(format!("{user}:{password}"));
        Ok(Some(Self(Sha256::digest(encoded.as_bytes()).into())))
    }

    fn accepts(&self, value: &str) -> bool {
        let Some((scheme, encoded)) = value.split_once(' ') else {
            return false;
        };
        scheme.eq_ignore_ascii_case("basic")
            && bool::from(self.0.ct_eq(&Sha256::digest(encoded.as_bytes())))
    }
}

#[derive(Deserialize)]
struct InternalAuthConfig {
    configured: bool,
    session_secret: String,
    token_version: u64,
}

#[derive(Clone)]
struct CachedSessionConfig {
    configured: bool,
    secret: Vec<u8>,
    token_version: u64,
    fetched_at: Instant,
}

#[derive(Clone)]
pub(super) struct SessionAuth {
    backend: reqwest::Client,
    secret: HeaderValue,
    cache: Arc<RwLock<Option<CachedSessionConfig>>>,
}

impl SessionAuth {
    pub(super) fn new(backend: reqwest::Client, secret: HeaderValue) -> Self {
        Self {
            backend,
            secret,
            cache: Arc::new(RwLock::new(None)),
        }
    }

    pub(super) async fn invalidate(&self) {
        let mut guard = self.cache.write().await;
        *guard = None;
    }

    async fn fetch_config(&self, force_refresh: bool) -> Result<(CachedSessionConfig, bool), StatusCode> {
        if !force_refresh {
            let guard = self.cache.read().await;
            if let Some(cfg) = guard.as_ref()
                && cfg.fetched_at.elapsed() < SESSION_CONFIG_TTL
            {
                return Ok((cfg.clone(), true));
            }
        }
        let resp = self
            .backend
            .get("http://localhost/api/v1/auth/internal/config")
            .header("x-inky-internal", self.secret.clone())
            .timeout(Duration::from_secs(5))
            .send()
            .await
            .map_err(|_| StatusCode::BAD_GATEWAY)?;
        if !resp.status().is_success() {
            return Err(StatusCode::BAD_GATEWAY);
        }
        let payload = resp
            .json::<InternalAuthConfig>()
            .await
            .map_err(|_| StatusCode::BAD_GATEWAY)?;
        let secret = decode_hex(&payload.session_secret).unwrap_or_default();
        let cfg = CachedSessionConfig {
            configured: payload.configured,
            secret,
            token_version: payload.token_version,
            fetched_at: Instant::now(),
        };
        let mut guard = self.cache.write().await;
        *guard = Some(cfg.clone());
        Ok((cfg, false))
    }

    async fn verify(&self, token: &str) -> Result<bool, StatusCode> {
        let now = unix_now();
        let (cfg, from_cache) = self.fetch_config(false).await?;
        if cfg.configured && verify_session_token(token, &cfg.secret, cfg.token_version, now) {
            return Ok(true);
        }
        if from_cache {
            // Re-fetch once on mismatch so freshly created accounts or rotated sessions
            // work immediately even before an invalidation datagram arrives.
            let (fresh, _) = self.fetch_config(true).await?;
            return Ok(
                fresh.configured
                    && verify_session_token(token, &fresh.secret, fresh.token_version, now),
            );
        }
        Ok(false)
    }
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn decode_hex(raw: &str) -> Option<Vec<u8>> {
    let bytes = raw.as_bytes();
    if bytes.is_empty() || !bytes.len().is_multiple_of(2) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        let hi = (pair[0] as char).to_digit(16)?;
        let lo = (pair[1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
    }
    Some(out)
}

pub(crate) fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut block = [0u8; 64];
    if key.len() > 64 {
        let digest = Sha256::digest(key);
        block[..32].copy_from_slice(&digest);
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= block[i];
        opad[i] ^= block[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    outer.finalize().into()
}

pub(crate) fn verify_session_token(
    token: &str,
    secret: &[u8],
    expected_version: u64,
    now: u64,
) -> bool {
    if secret.is_empty() {
        return false;
    }
    let mut parts = token.split('.');
    let (Some(ver_s), Some(exp_s), Some(sig_b64), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    let (Ok(version), Ok(expires)) = (ver_s.parse::<u64>(), exp_s.parse::<u64>()) else {
        return false;
    };
    if version != expected_version || expires <= now {
        return false;
    }
    let Ok(provided_sig) = URL_SAFE_NO_PAD.decode(sig_b64) else {
        return false;
    };
    if provided_sig.len() != 32 {
        return false;
    }
    let payload = format!("{version}.{expires}");
    let expected_sig = hmac_sha256(secret, payload.as_bytes());
    bool::from(expected_sig.ct_eq(provided_sig.as_slice()))
}

fn extract_cookie<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    for value in headers.get_all(header::COOKIE) {
        let Ok(raw) = value.to_str() else {
            continue;
        };
        for pair in raw.split(';') {
            if let Some((k, v)) = pair.trim().split_once('=')
                && k.trim() == name
            {
                return Some(v.trim());
            }
        }
    }
    None
}

fn public(method: &Method, path: &str) -> bool {
    match *method {
        Method::POST => path == PAIR_PATH,
        Method::GET if path == CONNECT_PATH => true,
        Method::GET | Method::HEAD => {
            path == "/health"
                || path
                    .strip_prefix("/device/v1/release/")
                    .is_some_and(|name| {
                        !name.starts_with('.')
                            && !name.is_empty()
                            && name.bytes().all(|b| {
                                b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')
                            })
                    })
        }
        _ => false,
    }
}

fn is_public_auth_route(method: &Method, path: &str) -> bool {
    match *method {
        Method::GET => path == "/api/v1/auth/status",
        Method::POST => matches!(
            path,
            "/api/v1/auth/setup" | "/api/v1/auth/login" | "/api/v1/auth/logout"
        ),
        _ => false,
    }
}

fn is_spa_shell_route(method: &Method, path: &str) -> bool {
    matches!(*method, Method::GET | Method::HEAD)
        && !path.starts_with("/api/")
        && !path.starts_with("/media/")
        && !path.starts_with("/thumbnails/")
        && !path.starts_with("/device/")
}

#[derive(Clone)]
pub(super) struct AuthState {
    pub(super) credentials: Option<Credentials>,
    pub(super) session: Option<SessionAuth>,
    pub(super) limiter: AuthLimiter,
}

fn unauthorized_json() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        [
            (header::CONTENT_TYPE, "application/json"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        r#"{"error":"Authentication required"}"#,
    )
        .into_response()
}

pub(super) async fn authorize(
    State(auth): State<AuthState>,
    mut req: Request,
    next: Next,
) -> Response {
    if let Some(credentials) = auth.credentials {
        let header = req.headers_mut().remove(header::AUTHORIZATION);
        if !public(req.method(), req.uri().path()) {
            let ip = client_ip(&req);
            if let Some(wait) = auth.limiter.retry_after(ip) {
                return (
                    StatusCode::TOO_MANY_REQUESTS,
                    [
                        (header::RETRY_AFTER, wait.to_string()),
                        (header::CACHE_CONTROL, "no-store".to_string()),
                    ],
                )
                    .into_response();
            }
            let valid = header
                .as_ref()
                .and_then(|v| v.to_str().ok())
                .is_some_and(|v| credentials.accepts(v));
            if !valid {
                // Only count attempts that actually presented credentials so
                // browsers prompting for Basic Auth on first load aren't penalized.
                if header.is_some() {
                    auth.limiter.record_failure(ip);
                }
                return (
                    StatusCode::UNAUTHORIZED,
                    [
                        (
                            header::WWW_AUTHENTICATE,
                            r#"Basic realm="InkyDocker", charset="UTF-8""#,
                        ),
                        (header::CACHE_CONTROL, "no-store"),
                    ],
                )
                    .into_response();
            }
        }
        return next.run(req).await;
    }

    if let Some(session) = auth.session {
        let method = req.method().clone();
        let path = req.uri().path().to_string();
        if public(&method, &path) || is_spa_shell_route(&method, &path) {
            return next.run(req).await;
        }
        if is_public_auth_route(&method, &path) {
            let rate_limited_path =
                method == Method::POST && matches!(path.as_str(), "/api/v1/auth/login" | "/api/v1/auth/setup");
            let ip = client_ip(&req);
            if rate_limited_path && let Some(wait) = auth.limiter.retry_after(ip) {
                return (
                    StatusCode::TOO_MANY_REQUESTS,
                    [
                        (header::RETRY_AFTER, wait.to_string()),
                        (header::CONTENT_TYPE, "application/json".to_string()),
                        (header::CACHE_CONTROL, "no-store".to_string()),
                    ],
                    r#"{"error":"Too many login attempts. Please wait a moment and try again."}"#,
                )
                    .into_response();
            }
            let response = next.run(req).await;
            if path == "/api/v1/auth/login" && response.status() == StatusCode::UNAUTHORIZED {
                auth.limiter.record_failure(ip);
            }
            return response;
        }
        let Some(token) = extract_cookie(req.headers(), SESSION_COOKIE_NAME) else {
            return unauthorized_json();
        };
        return match session.verify(token).await {
            Ok(true) => next.run(req).await,
            Ok(false) => unauthorized_json(),
            Err(status) => status.into_response(),
        };
    }

    next.run(req).await
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_public_routes_and_complete_configuration() {
        assert!(Credentials::configured("", "").unwrap().is_none());
        assert!(Credentials::configured("user", "").is_err());
        assert!(Credentials::configured("", "password").is_err());
        assert!(Credentials::configured("a:b", "password").is_err());
        assert!(public(&Method::GET, "/health"));
        assert!(public(&Method::GET, CONNECT_PATH));
        assert!(public(&Method::POST, PAIR_PATH));
        assert!(!public(&Method::GET, PAIR_PATH));
        assert!(public(
            &Method::GET,
            "/device/v1/release/rpiinky-arm64.tar.gz"
        ));
        for path in [
            "/api/v1/events",
            "/device/v1/release/../devices",
            "/device/v1/release/%2e%2e",
            "/device/v1/release/",
            "/health/",
            "/device/v1/connect/other",
        ] {
            assert!(!public(&Method::GET, path));
        }
    }

    #[test]
    fn session_token_hmac_verification() {
        let secret = decode_hex("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
            .unwrap();
        let payload = "2.2000000000";
        let sig = URL_SAFE_NO_PAD.encode(hmac_sha256(&secret, payload.as_bytes()));
        // Must match Python's hmac.new(bytes.fromhex(secret), b"2.2000000000", hashlib.sha256)
        assert_eq!(sig, "5emymFC-QekElcbRILPfCTSwWRop7fsMfbmMd_ZYMuk");
        let token = format!("{payload}.{sig}");
        assert!(verify_session_token(&token, &secret, 2, 1_900_000_000));
        assert!(!verify_session_token(&token, &secret, 1, 1_900_000_000));
        assert!(!verify_session_token(&token, &secret, 2, 2_000_000_000));
        assert!(!verify_session_token(&format!("{token}x"), &secret, 2, 1_900_000_000));
    }
}
