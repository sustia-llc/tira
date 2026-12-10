//! `POMDPAgent::policy_predictions` read through the public surface of `aif`:
//! each policy's start belief, its predicted state and outcome, and the
//! pragmatic value of `policy_efe` rebuilt from the predicted outcome.

use aif::{AgentParams, AifError, GenerativeModel, POMDPAgent, PolicyPrediction};
use nalgebra::{DMatrix, DVector};

/// Linear preferences over the two outcomes of the one modality.
const C: [f64; 2] = [0.7, 0.3];
/// State prior of the one factor.
const D: [f64; 2] = [0.6, 0.4];

/// Asserts that `got` has the length of `want` and the bits of `want` per entry.
fn assert_vector_bits(got: &DVector<f64>, want: &DVector<f64>, what: &str) {
    assert_eq!(
        got.len(),
        want.len(),
        "{what}: {} entries vs {} expected",
        got.len(),
        want.len()
    );
    for (k, (g, w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{what} entry {k}: bits {:#018x} ({g}) vs expected {:#018x} ({w})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

/// One factor with two states and two controls, a stochastic transition model
/// that differs by column and by control, and one modality with two outcomes.
fn public_read_agent() -> Result<POMDPAgent, AifError> {
    POMDPAgent::from_model(
        GenerativeModel {
            a: vec![DMatrix::from_row_slice(2, 2, &[0.8, 0.3, 0.2, 0.7])],
            b: vec![vec![
                DMatrix::from_row_slice(2, 2, &[0.9, 0.2, 0.1, 0.8]),
                DMatrix::from_row_slice(2, 2, &[0.55, 0.6, 0.45, 0.4]),
            ]],
            c: vec![C.to_vec()],
            d: vec![D.to_vec()],
        },
        AgentParams::default(),
    )
}

#[test]
fn test_policy_predictions_public_read() -> Result<(), AifError> {
    let mut agent = public_read_agent()?;
    agent.action_probabilities_multi(&[0])?;
    agent.record_action(1);
    agent.action_probabilities_multi(&[1])?;

    let beliefs = agent.state_beliefs();
    let prior = DVector::from_column_slice(&D);
    let prior_gap = (&beliefs[0] - &prior).amax();
    assert!(
        prior_gap > 1e-6,
        "after two observations state_beliefs() is {:?}, within {prior_gap} of the prior {D:?}",
        beliefs[0].as_slice()
    );

    let predictions: Vec<PolicyPrediction> = agent.policy_predictions();
    let efe = agent.policy_efe();
    assert_eq!(
        (predictions.len(), efe.len()),
        (agent.n_actions(), agent.n_actions()),
        "{} predictions and {} policy_efe entries vs {} actions at depth 1",
        predictions.len(),
        efe.len(),
        agent.n_actions()
    );
    for (i, (p, e)) in predictions.iter().zip(efe.iter()).enumerate() {
        assert_eq!(
            p.actions, e.actions,
            "policy {i}: actions {:?} vs policy_efe {:?}",
            p.actions, e.actions
        );
        assert_eq!(
            (
                p.actions.len(),
                p.start.len(),
                p.states.len(),
                p.outcomes.len()
            ),
            (1, 1, 1, 1),
            "policy {i}: {} actions, {} start factors, {} state steps, {} outcome steps vs 1 each",
            p.actions.len(),
            p.start.len(),
            p.states.len(),
            p.outcomes.len()
        );
        assert_eq!(
            (p.states[0].len(), p.outcomes[0].len()),
            (1, 1),
            "policy {i}: {} factors and {} modalities at step 0 vs 1 each",
            p.states[0].len(),
            p.outcomes[0].len()
        );
        let u = p.actions[0];

        assert_vector_bits(
            &p.start[0],
            &beliefs[0],
            &format!("policy {i}: start[0] vs state_beliefs()[0]"),
        );
        assert_vector_bits(
            &p.states[0][0],
            &(&agent.transition_model()[0][u] * &p.start[0]),
            &format!("policy {i}: states[0][0] vs B[0][{u}]·start[0]"),
        );
        assert_vector_bits(
            &p.outcomes[0][0],
            &(&agent.observation_model()[0] * &p.states[0][0]),
            &format!("policy {i}: outcomes[0][0] vs A[0]·states[0][0]"),
        );

        assert_eq!(
            p.outcomes[0][0].len(),
            C.len(),
            "policy {i}: {} outcomes vs {} preferences",
            p.outcomes[0][0].len(),
            C.len()
        );
        let mut step_pragmatic = 0.0;
        step_pragmatic += p.outcomes[0][0]
            .iter()
            .zip(C.iter())
            .map(|(&qo, &c)| qo * c.ln())
            .sum::<f64>();
        let mut pragmatic = 0.0;
        pragmatic += step_pragmatic;
        assert_eq!(
            pragmatic.to_bits(),
            e.pragmatic.to_bits(),
            "policy {i}: Σ outcomes·ln C bits {:#018x} ({pragmatic}) vs policy_efe pragmatic \
             {:#018x} ({})",
            pragmatic.to_bits(),
            e.pragmatic.to_bits(),
            e.pragmatic
        );
    }
    Ok(())
}
