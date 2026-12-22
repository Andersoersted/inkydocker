//! Only authentication, bounded routing and connection state live here.
//! The private Python API serializes all queue and authorization changes.
use crate::{Change, Hub, security::client_ip_from_parts};
use axum::{
    body::Bytes,
    extract::{
        State, WebSocketUpgrade,
        ws::{Message, WebSocket},
    },
    http::{Extensions, HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use inky_protocol::{ClientMessage, HEARTBEAT_SECS, MAX_FRAME, MAX_TEXT, ServerMessage};
use serde::Deserialize;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::{
    sync::broadcast,
    time::{Instant, sleep_until, timeout},
};

type Result<T> = std::result::Result<T, StatusCode>;
const BAD: StatusCode = StatusCode::BAD_REQUEST;
const DOWN: StatusCode = StatusCode::BAD_GATEWAY;
const DEADLINE: Duration = Duration::from_secs(10);

struct Agent {
    hub: Hub,
    key: HeaderValue,
    session: String,
}

impl Agent {
    fn new(hub: Hub, headers: &HeaderMap) -> Result<Self> {
        let mut key = headers
            .get("x-inky-key")
            .ok_or(StatusCode::UNAUTHORIZED)?
            .clone();
        key.set_sensitive(true);
        Ok(Self {
            hub,
            key,
            session: String::new(),
        })
    }

    async fn call(&self, action: &str, body: &Value) -> Result<reqwest::Response> {
        let response = self
            .hub
            .backend
            .post(format!("http://localhost/api/v1/pi/internal/{action}"))
            .header("x-inky-internal", self.hub.secret.clone())
            .header("x-inky-key", self.key.clone())
            .header("x-inky-session", &self.session)
            .timeout(DEADLINE)
            .json(body)
            .send()
            .await
            .map_err(|_| DOWN)?;
        if !response.status().is_success() {
            return Err(response.status());
        }
        Ok(response)
    }

    async fn rpc<T: serde::de::DeserializeOwned>(&self, action: &str, body: &Value) -> Result<T> {
        self.call(action, body)
            .await?
            .json()
            .await
            .map_err(|_| DOWN)
    }
}

pub(super) async fn pair(
    State(hub): State<Hub>,
    headers: HeaderMap,
    extensions: Extensions,
    data: Bytes,
) -> Result<Response> {
    let ip = client_ip_from_parts(&headers, &extensions);
    if let Some(wait) = hub.limiter.retry_after(ip) {
        return Ok((
            StatusCode::TOO_MANY_REQUESTS,
            [
                (header::RETRY_AFTER, wait.to_string()),
                (header::CACHE_CONTROL, "no-store".to_string()),
            ],
        )
            .into_response());
    }
    let limiter = hub.limiter.clone();
    let agent = match Agent::new(hub, &headers) {
        Ok(agent) => agent,
        Err(status) => {
            if status == StatusCode::UNAUTHORIZED {
                limiter.record_failure(ip);
            }
            return Err(status);
        }
    };
    let payload: Value = serde_json::from_slice(&data).map_err(|_| BAD)?;
    match agent.rpc::<Value>("pair", &payload).await {
        Ok(reply) => Ok(([("cache-control", "no-store")], axum::Json(reply)).into_response()),
        Err(status) => {
            if status == StatusCode::UNAUTHORIZED {
                limiter.record_failure(ip);
            }
            Err(status)
        }
    }
}

pub(super) async fn connect(
    State(hub): State<Hub>,
    headers: HeaderMap,
    socket: WebSocketUpgrade,
) -> Result<Response> {
    let agent = Agent::new(hub, &headers)?;
    let _: Value = agent.rpc("auth", &json!({})).await?;
    Ok(socket
        .max_message_size(MAX_TEXT)
        .max_frame_size(MAX_TEXT)
        .on_upgrade(move |ws| serve(agent, ws)))
}

#[derive(Deserialize)]
struct Hello {
    device_id: i64,
    session: String,
    orientation: String,
}

#[derive(Deserialize)]
struct Poll {
    work: Option<ServerMessage>,
    orientation: String,
}

async fn send(ws: &mut WebSocket, msg: Message) -> Result<()> {
    timeout(DEADLINE, ws.send(msg))
        .await
        .map_err(|_| DOWN)?
        .map_err(|_| DOWN)
}

async fn text(ws: &mut WebSocket, message: ServerMessage) -> Result<()> {
    send(
        ws,
        Message::Text(serde_json::to_string(&message).map_err(|_| DOWN)?.into()),
    )
    .await
}

async fn serve(mut agent: Agent, mut ws: WebSocket) {
    // Listen before registering. We always read the authoritative queue
    // after registration, on each wake and on a heartbeat after a lost wake.
    let mut changes = agent.hub.changes.subscribe();
    let Ok(Some(Ok(Message::Text(raw)))) = timeout(DEADLINE, ws.recv()).await else {
        return;
    };
    let Ok(hello @ ClientMessage::Hello { .. }) = serde_json::from_str(&raw) else {
        return;
    };
    let Ok(Hello {
        device_id,
        session,
        orientation,
    }) = agent.rpc("hello", &json!(hello)).await
    else {
        return;
    };
    agent.session = session;
    let _ = run(&agent, &mut ws, device_id, orientation, &mut changes).await;
    // Disconnect is fenced with the same session token as every other call.
    let _ = agent.call("disconnect", &json!({})).await;
}

#[derive(Debug)]
enum Flight {
    Idle,
    Offer(String, usize),
    Refresh(String),
    Command(String),
    Accepted(String),
}

impl Flight {
    fn owns(&self, id: &str) -> bool {
        matches!(self, Self::Offer(job, _) | Self::Refresh(job) if job == id)
    }
}

async fn incoming(
    agent: &Agent,
    ws: &mut WebSocket,
    id: i64,
    phase: &mut Flight,
    input: ClientMessage,
) -> Result<()> {
    let body = json!(input);
    match input {
        ClientMessage::Heartbeat { .. } => {
            let result: Value = agent.rpc("heartbeat", &body).await?;
            if result["changed"] == true {
                // UI-only change. Avoid feeding an idle poll loop.
                let _ = agent.hub.changes.send(Change {
                    topic: "devices".into(),
                    device_id: Some(id),
                    ui_only: true,
                });
            }
        }
        ClientMessage::Need { id } => {
            let Flight::Offer(job, size) = phase else {
                return Err(BAD);
            };
            if *job != id {
                return Err(BAD);
            }
            let response = agent.call("need", &body).await?;
            if response.content_length() != Some(*size as u64) || *size > MAX_FRAME {
                return Err(DOWN);
            }
            let bytes = response.bytes().await.map_err(|_| DOWN)?;
            if bytes.len() != *size {
                return Err(DOWN);
            }
            send(ws, Message::Binary(bytes)).await?;
            *phase = Flight::Refresh(id);
        }
        ClientMessage::Ack { id, .. } if phase.owns(&id) => {
            agent.call("ack", &body).await?;
            *phase = Flight::Idle;
        }
        ClientMessage::Failed { id, .. } if phase.owns(&id) => {
            agent.call("failed", &body).await?;
            *phase = Flight::Idle;
        }
        ClientMessage::Result { id, status } if matches!(phase, Flight::Command(job) | Flight::Accepted(job) if *job == id) =>
        {
            agent.call("result", &body).await?;
            *phase = if status == "accepted" {
                Flight::Accepted(id)
            } else {
                Flight::Idle
            };
        }
        _ => return Err(BAD),
    }
    Ok(())
}

async fn run(
    agent: &Agent,
    ws: &mut WebSocket,
    device_id: i64,
    mut orientation: String,
    changes: &mut broadcast::Receiver<Change>,
) -> Result<()> {
    text(
        ws,
        ServerMessage::Ready {
            orientation: orientation.clone(),
        },
    )
    .await?;
    let mut phase = Flight::Idle;
    let mut activity = Instant::now();
    let mut ping = activity + Duration::from_secs(HEARTBEAT_SECS / 2);
    let mut retry = activity;
    let mut reconcile = true;
    loop {
        if reconcile {
            reconcile = false;
            let poll: Poll = agent.rpc("poll", &json!({})).await?;
            if matches!(phase, Flight::Idle) && orientation != poll.orientation {
                orientation = poll.orientation;
                text(
                    ws,
                    ServerMessage::Ready {
                        orientation: orientation.clone(),
                    },
                )
                .await?;
            }
            if matches!(phase, Flight::Idle)
                && let Some(message) = poll.work
            {
                phase = match &message {
                    ServerMessage::Offer { id, size, .. } if *size > 0 && *size <= MAX_FRAME => {
                        Flight::Offer(id.clone(), *size)
                    }
                    ServerMessage::Reboot { id } | ServerMessage::Update { id, .. } => {
                        Flight::Command(id.clone())
                    }
                    _ => return Err(DOWN),
                };
                text(ws, message).await?;
            }
        }
        tokio::select! {
            msg = ws.recv() => {
                let Some(Ok(msg)) = msg else { break };
                activity = Instant::now();
                ping = activity + Duration::from_secs(HEARTBEAT_SECS / 2);
                match msg {
                    Message::Text(raw) => {
                        let input = serde_json::from_str(&raw).map_err(|_| BAD)?;
                        let heartbeat = matches!(input, ClientMessage::Heartbeat { .. });
                        incoming(agent, ws, device_id, &mut phase, input).await?;
                        if matches!(phase, Flight::Accepted(_)) && !heartbeat {
                            retry = Instant::now() + Duration::from_secs(10);
                        }
                        reconcile = heartbeat || matches!(phase, Flight::Idle);
                    }
                    Message::Ping(_) | Message::Pong(_) => (),
                    Message::Close(_) => break,
                    Message::Binary(_) => return Err(BAD),
                }
            }
            signal = changes.recv() => {
                let concerns_us = |change: Change| {
                    !change.ui_only && (change.topic == "all" || (change.topic == "devices"
                        && change.device_id.is_none_or(|id| id == device_id)))
                };
                reconcile = match signal {
                    Ok(change) => concerns_us(change),
                    Err(broadcast::error::RecvError::Lagged(_)) => true,
                    Err(broadcast::error::RecvError::Closed) => break,
                };
                // A burst of commits needs one authoritative read. Bound the
                // drain so slow connections still service liveness deadlines.
                for _ in 0..128 {
                    match changes.try_recv() {
                        Ok(change) => reconcile |= concerns_us(change),
                        Err(broadcast::error::TryRecvError::Lagged(_)) => reconcile = true,
                        Err(_) => break,
                    }
                }
            }
            _ = sleep_until(retry), if matches!(phase, Flight::Accepted(_)) => {
                phase = Flight::Idle;
                reconcile = true;
            }
            _ = sleep_until(ping) => {
                if activity.elapsed() >= Duration::from_secs(2 * HEARTBEAT_SECS) { break; }
                send(ws, Message::Ping(Bytes::new())).await?;
                ping = Instant::now() + Duration::from_secs(HEARTBEAT_SECS / 2);
            }
        }
    }
    Ok(())
}
