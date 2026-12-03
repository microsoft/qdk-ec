//! Unit tests for the shared coordinator protocol helpers.

use super::*;
use futures_util::StreamExt as _;

#[tokio::test]
async fn decode_batch_streams_each_gadget_as_it_finishes() {
    let coordinator = Arc::new(());
    let batch = OutcomesBatch {
        outcomes: vec![
            Outcomes {
                gid: 1,
                ..Default::default()
            },
            Outcomes {
                gid: 2,
                ..Default::default()
            },
        ],
    };
    let mut readouts = decode_each(&Arc::downgrade(&coordinator), batch, |_, outcomes| async move {
        if outcomes.gid == 2 {
            std::future::pending::<()>().await;
        }
        Ok(tonic::Response::new(Readouts {
            gid: outcomes.gid,
            ..Default::default()
        }))
    })
    .unwrap()
    .into_inner();
    let first = tokio::time::timeout(std::time::Duration::from_secs(5), readouts.next())
        .await
        .expect("a finished gadget must not wait for the rest of its batch");
    assert_eq!(first.unwrap().unwrap().gid, 1);
}
