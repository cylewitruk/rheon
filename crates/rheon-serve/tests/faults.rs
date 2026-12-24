//! Lifetime of a thread-confined engine and delivery of late execution failures.

mod common;

use std::{
    assert_matches, io,
    num::NonZeroUsize,
    rc::Rc,
    sync::{Arc, mpsc},
    thread::{self, ThreadId},
};

use axum::http::StatusCode;
use common::{WAIT, asking, config, get, health_until, hi, post, post_at, streamed};
use rheon_chat::testing::{Made, Scripted, script};
use rheon_core::{Completion as _, Error, Faults, Health, Result, Signal as _, host::Signal};
use rheon_sample::{Chooser, Limit, Pick, Read, TokenEngine};
use rheon_serve::{EngineState, router, router_with_inspection};
use serde_json::json;

/// No inference is expected on this thread-confined engine.
struct Local {
    faults: Faults,
    owner: Rc<ThreadId>,
    dropped: mpsc::Sender<ThreadId>,
}

impl Drop for Local {
    fn drop(&mut self) {
        let _ = self.dropped.send(thread::current().id());
    }
}

impl TokenEngine for Local {
    fn health(&self) -> &Health {
        self.faults.health()
    }

    fn read(&mut self, _: &[u32], _: &Chooser, _: &Limit) -> Result<Read> {
        panic!("read on a faulted engine")
    }

    fn decode(&mut self, _: &Chooser, _: &Limit) -> Result<Pick> {
        panic!("decode on a faulted engine")
    }

    fn ends(&self) -> &[u32] {
        &[]
    }
}

#[tokio::test]
async fn a_late_fault_wakes_the_owner_without_a_request_or_teardown() {
    let faults = Faults::default();
    let (signal, done) = Signal::new();
    done.report_fault_to(&faults);
    let (start, wait) = mpsc::channel();
    let (dropped, drops) = mpsc::channel();
    let (released, hooks) = mpsc::channel();
    let (resume, blocked) = mpsc::channel();
    let (server, handle) = router_with_inspection(
        config(),
        Made::new(),
        move || {
            wait.recv().unwrap();
            Ok(Local {
                faults,
                owner: Rc::new(thread::current().id()),
                dropped,
            })
        },
        move |engine| {
            let owner = thread::current().id();
            assert_eq!(owner, *engine.owner);
            released.send(owner).unwrap();
            blocked.recv_timeout(WAIT).unwrap();
        },
    )
    .unwrap();
    assert_eq!(handle.state(), EngineState::Starting);
    start.send(()).unwrap();
    health_until(&server, |health| health["status"] == "ready").await;

    let cause = Arc::new(Error::device_lost(io::Error::other("private-sentinel")));
    signal.complete(Err(Error::Upstream(Arc::clone(&cause))));
    let owner = hooks.recv_timeout(WAIT).unwrap();
    assert_ne!(owner, thread::current().id());
    assert_eq!(handle.state(), EngineState::Faulted);
    assert!(Arc::ptr_eq(handle.fault().unwrap(), &cause));
    let (status, health) = get(&server, "/health").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert!(!health.contains("private-sentinel"));

    let (status, body) = post(&server, &asking(&hi())).await;
    assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
    assert!(!body.contains("private-sentinel"));
    resume.send(()).unwrap();
    assert_matches!(drops.try_recv(), Err(mpsc::TryRecvError::Empty));
    drop(server);
    assert_eq!(drops.recv_timeout(WAIT).unwrap(), owner);
    assert!(drops.recv_timeout(WAIT).is_err());
    assert!(Arc::ptr_eq(handle.fault().unwrap(), &cause));
}

#[tokio::test]
async fn an_existing_fault_drains_a_full_queue_before_the_peer_hook() {
    let (start, wait) = mpsc::channel();
    let (release, blocked) = mpsc::channel();
    let (dropped, drops) = mpsc::channel();
    let (released, hooks) = mpsc::channel();
    let mut config = config();
    config.queue = Some(NonZeroUsize::MIN);
    let (server, handle) = router_with_inspection(
        config,
        Made::new(),
        move || {
            wait.recv().unwrap();
            let faults = Faults::default();
            faults.record(&Arc::new(Error::WorkerLost));
            Ok(Local {
                faults,
                owner: Rc::new(thread::current().id()),
                dropped,
            })
        },
        move |_| {
            released.send(()).unwrap();
            blocked.recv_timeout(WAIT).unwrap();
        },
    )
    .unwrap();

    let queued = common::pending_stream(&server);
    health_until(&server, |health| health["waiting"] == 1).await;
    start.send(()).unwrap();
    hooks.recv_timeout(WAIT).unwrap();
    assert_eq!(handle.state(), EngineState::Faulted);
    assert_eq!(
        tokio::time::timeout(WAIT / 2, queued)
            .await
            .unwrap()
            .unwrap()
            .0,
        StatusCode::INTERNAL_SERVER_ERROR
    );
    assert_matches!(handle.fault().map(AsRef::as_ref), Some(Error::WorkerLost));

    drop(server);
    release.send(()).unwrap();
    drops.recv_timeout(WAIT).unwrap();
}

#[tokio::test]
async fn private_causes_never_reach_a_json_or_streaming_response() {
    for (path, body) in [
        ("/v1/chat/completions", asking(&hi())),
        ("/v1/responses", json!({"model":"made","input":"hi"})),
        ("/v1/completions", json!({"model":"made","prompt":"hi"})),
    ] {
        for (request, picks) in [
            (body.clone(), 0),
            (streamed(&body), 0),
            (streamed(&body), 4),
        ] {
            let server = router(config(), Made::new(), move || {
                let failure = Error::link_lost(io::Error::other("private-sentinel"));
                let (signal, done) = Signal::new();
                signal.complete(Err(Error::Upstream(Arc::new(failure))));
                Ok(Scripted::new(script("</think>abcdef<end>"))
                    .failure_after(picks, done.wait_host().unwrap_err()))
            })
            .unwrap();
            let (status, reply) = post_at(&server, path, request.to_string()).await;
            assert!(!reply.contains("private-sentinel"), "{path}: {reply}");
            if picks == 0 {
                assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{path}: {reply}");
            } else {
                assert_eq!(status, StatusCode::OK, "{path}: {reply}");
                assert!(
                    reply.contains(if path == "/v1/responses" {
                        "response.failed"
                    } else {
                        "server_error"
                    }),
                    "{reply}"
                );
                assert!(!reply.contains("[DONE]"));
            }
        }
    }
}

#[tokio::test]
async fn queue_shutdown_cannot_hide_a_fault_already_published() {
    let faults = Faults::default();
    let writer = faults.clone();
    let (dropped, drops) = mpsc::channel();
    let (released, hooks) = mpsc::channel();
    let (server, handle) = router_with_inspection(
        config(),
        Made::new(),
        move || {
            Ok(Local {
                faults,
                owner: Rc::new(thread::current().id()),
                dropped,
            })
        },
        move |_| released.send(()).unwrap(),
    )
    .unwrap();
    health_until(&server, |health| health["status"] == "ready").await;

    // Queue closure wins the wake race. A producer may still hold its slot.
    let notify = writer.publish(&Arc::new(Error::WorkerLost)).unwrap();
    drop(server);
    hooks.recv_timeout(WAIT).unwrap();
    drops.recv_timeout(WAIT).unwrap();
    notify();
    assert!(hooks.try_recv().is_err());
    assert_matches!(handle.fault().map(AsRef::as_ref), Some(Error::WorkerLost));
}
