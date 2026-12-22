//! Security headers (via tower-http) and GCRA per-IP auth rate limiting (via governor).
use axum::{
    extract::{ConnectInfo, Request},
    http::{HeaderName, HeaderValue, header},
    middleware::Next,
    response::Response,
};
use governor::{
    Quota, RateLimiter,
    clock::{Clock, DefaultClock},
    state::keyed::DashMapStateStore,
};
use std::{
    collections::HashMap,
    net::{IpAddr, Ipv4Addr, SocketAddr},
    num::NonZeroU32,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tower_http::set_header::SetResponseHeaderLayer;

const CSP_HTML: &str = "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; font-src 'self' data:; object-src 'none'; base-uri 'self'; frame-ancestors 'self'";

pub(crate) fn nosniff_layer() -> SetResponseHeaderLayer<HeaderValue> {
    SetResponseHeaderLayer::if_not_present(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    )
}

pub(crate) fn frame_options_layer() -> SetResponseHeaderLayer<HeaderValue> {
    SetResponseHeaderLayer::if_not_present(
        header::X_FRAME_OPTIONS,
        HeaderValue::from_static("SAMEORIGIN"),
    )
}

pub(crate) fn referrer_policy_layer() -> SetResponseHeaderLayer<HeaderValue> {
    SetResponseHeaderLayer::if_not_present(
        header::REFERRER_POLICY,
        HeaderValue::from_static("same-origin"),
    )
}

pub(crate) fn permissions_policy_layer() -> SetResponseHeaderLayer<HeaderValue> {
    SetResponseHeaderLayer::if_not_present(
        HeaderName::from_static("permissions-policy"),
        HeaderValue::from_static("camera=(), microphone=(), geolocation=()"),
    )
}

pub(crate) async fn html_csp(req: Request, next: Next) -> Response {
    let mut response = next.run(req).await;
    let is_html = response
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("text/html"));
    if is_html {
        response
            .headers_mut()
            .entry(header::CONTENT_SECURITY_POLICY)
            .or_insert_with(|| HeaderValue::from_static(CSP_HTML));
    }
    response
}

type KeyedLimiter = RateLimiter<IpAddr, DashMapStateStore<IpAddr>, DefaultClock>;

/// Wraps `governor`'s GCRA keyed rate limiter to throttle repeated failed auth attempts per IP.
#[derive(Clone)]
pub(crate) struct AuthLimiter {
    limiter: Arc<KeyedLimiter>,
    blocked_until: Arc<Mutex<HashMap<IpAddr, Instant>>>,
    clock: DefaultClock,
}

impl AuthLimiter {
    pub(crate) fn new(max_failures: u32, refill_period: Duration) -> Self {
        // Allow `max_failures - 1` tokens in the burst so failure #max_failures triggers
        // GCRA NotUntil and blocks subsequent attempts until the governor window refills.
        let burst = NonZeroU32::new(max_failures.saturating_sub(1).max(1)).expect("non-zero burst");
        let quota = Quota::with_period(refill_period)
            .expect("non-zero refill period")
            .allow_burst(burst);
        Self {
            limiter: Arc::new(RateLimiter::dashmap(quota)),
            blocked_until: Arc::new(Mutex::new(HashMap::new())),
            clock: DefaultClock::default(),
        }
    }

    /// Returns wait seconds if the IP is currently in a `governor` backoff window.
    pub(crate) fn retry_after(&self, ip: IpAddr) -> Option<u64> {
        let now = Instant::now();
        let mut guard = self.blocked_until.lock().unwrap_or_else(|e| e.into_inner());
        let until = *guard.get(&ip)?;
        if now >= until {
            guard.remove(&ip);
            return None;
        }
        Some(until.saturating_duration_since(now).as_secs().max(1))
    }

    /// Consumes one GCRA failure token; when exhausted, records `governor`'s wait window.
    pub(crate) fn record_failure(&self, ip: IpAddr) {
        if self.limiter.len() > 4096 {
            self.limiter.retain_recent();
            self.limiter.shrink_to_fit();
        }
        if let Err(not_until) = self.limiter.check_key(&ip) {
            let wait = not_until.wait_time_from(self.clock.now());
            let mut guard = self.blocked_until.lock().unwrap_or_else(|e| e.into_inner());
            if guard.len() > 4096 {
                let now = Instant::now();
                guard.retain(|_, until| *until > now);
            }
            guard.insert(ip, Instant::now() + wait);
        }
    }
}

pub(crate) fn client_ip(req: &Request) -> IpAddr {
    let peer = req
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| ci.0.ip())
        .unwrap_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED));
    if trust_proxy() && is_private_peer(peer) {
        for header_name in ["cf-connecting-ip", "x-forwarded-for"] {
            if let Some(raw) = req.headers().get(header_name).and_then(|v| v.to_str().ok())
                && let Some(first) = raw.split(',').next()
                && let Ok(ip) = first.trim().parse::<IpAddr>()
            {
                return ip;
            }
        }
    }
    peer
}

pub(crate) fn client_ip_from_parts(
    headers: &axum::http::HeaderMap,
    extensions: &axum::http::Extensions,
) -> IpAddr {
    let peer = extensions
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ci| ci.0.ip())
        .unwrap_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED));
    if trust_proxy() && is_private_peer(peer) {
        for header_name in ["cf-connecting-ip", "x-forwarded-for"] {
            if let Some(raw) = headers.get(header_name).and_then(|v| v.to_str().ok())
                && let Some(first) = raw.split(',').next()
                && let Ok(ip) = first.trim().parse::<IpAddr>()
            {
                return ip;
            }
        }
    }
    peer
}

fn trust_proxy() -> bool {
    std::env::var("INKY_TRUST_PROXY")
        .map(|v| v.eq_ignore_ascii_case("true") || v == "1")
        .unwrap_or(false)
}

fn is_private_peer(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_private() || v4.is_loopback() || v4.is_unspecified(),
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || v6.is_unspecified()
                || (v6.segments()[0] & 0xfe00) == 0xfc00
        }
    }
}
