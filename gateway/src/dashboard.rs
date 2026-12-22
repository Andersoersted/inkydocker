//! Optional HTTP Basic authentication for self-hosted dashboard deployments.
//! When disabled the external reverse proxy should protect the same routes.
use crate::security::{AuthLimiter, client_ip};
use axum::{
    extract::{Request, State},
    http::{Method, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use base64::{Engine, engine::general_purpose::STANDARD};
use inky_protocol::{CONNECT_PATH, PAIR_PATH};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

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

#[derive(Clone)]
pub(super) struct AuthState {
    pub(super) credentials: Option<Credentials>,
    pub(super) limiter: AuthLimiter,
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
}
