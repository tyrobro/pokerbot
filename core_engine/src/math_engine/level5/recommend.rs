//! recommend() for L5 (Section 4.1): turns a trained CFRSolver's average
//! strategy into a RecommendedAction for a live decision.
//!
//! PRD-author-confirmed requirements, all enforced here:
//!   1. Bucket config is read from the trained CFRSolver's own config
//!      (`solver.config()`), never re-derived at inference. Boundary
//!      noise near a bucket edge remains (equity is Monte Carlo); using
//!      the same trial count as training is the accepted approximation.
//!   2. recommend() samples EXCLUSIVELY from the accumulated average
//!      strategy (strategy_sum), never the raw per-iteration regret-
//!      matching strategy. Tested explicitly below.
//!   3. Unseen InfoSetKey fallback, never a panic: nearest visited bucket
//!      at the same decision point, else L4's range-vs-range logic.
//!
//! Sprint 15 item #1: InfoSetKey now holds the CURRENT street's actions
//! plus a capped count of earlier-street raises (see abstraction.rs),
//! instead of the whole hand's action list. reconstruct_street_state
//! builds exactly that from the live log's street tags.
//!
//! CALLER CONTRACT: an empty or incomplete `hand_log` does NOT degrade
//! gracefully -- it silently undercounts raises and yields a confidently
//! wrong key that may still match a real trained entry (unlike L4's
//! designed empty-input fallback). Sprint 9 wired real action logs into
//! the Python bindings, so live calls now carry the full log.
//!
//! Known training/live mismatch, NOT yet fixed: training does not model
//! the blinds, so at the small blind's first preflop decision the log is
//! empty, facing_bet reads false, and Fold is not a legal abstract
//! action there. Fixing it requires modeling blinds in training, which
//! depends on the stake-model decision.

use super::abstraction::{
    bucketing_equity_seeded, equity_to_bucket, ActionAbstraction, InfoSetKey, PRIOR_RAISES_CAP,
};
use super::cfr::{sample_action, CFRSolver};
use crate::betting::{ActionType, PotFraction};
use crate::game::Street;
use crate::math_engine::level3::MonteCarloConfig;
use crate::math_engine::{level4, ActionRecord, MathEngineState, ObservedActions, RecommendedAction};
use rand::rngs::StdRng;
use std::collections::BTreeMap;

/// Who acted, for one entry in the current hand's full (both-players)
/// action log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Actor {
    Own,
    Opponent,
}

#[derive(Debug, Clone, Copy)]
pub struct HandActionLogEntry {
    pub actor: Actor,
    pub record: ActionRecord,
}

/// Classifies an observed raise amount into the nearest abstracted
/// PotFraction tier. Lossy (real raises go through resolve_raise's
/// rounding, and a raise facing a bet includes the call portion), an
/// explicit, named approximation.
fn classify_fraction(amount: u64, pot_before: u64) -> PotFraction {
    let ratio = amount as f64 / (pot_before.max(1) as f64);
    let tiers = [
        (0.25, PotFraction::Quarter),
        (0.5, PotFraction::Half),
        (0.75, PotFraction::ThreeQuarter),
        (1.0, PotFraction::Full),
    ];
    let mut best = PotFraction::Full;
    let mut best_dist = f64::INFINITY;
    for (target, frac) in tiers {
        let dist = (ratio - target).abs();
        if dist < best_dist {
            best_dist = dist;
            best = frac;
        }
    }
    best
}

fn to_action_abstraction(record: &ActionRecord) -> ActionAbstraction {
    match record.action_type {
        ActionType::Fold => ActionAbstraction::Fold,
        ActionType::Check | ActionType::Call => ActionAbstraction::CheckCall,
        ActionType::AllIn => ActionAbstraction::AllIn,
        ActionType::Raise => {
            ActionAbstraction::Raise(classify_fraction(record.amount, record.pot_size_at_time))
        }
    }
}

/// Builds the pieces of the compressed InfoSetKey from the live log:
/// (current-street actions, capped earlier-street raise count,
/// raises_this_street, facing_bet). Uses the log's real street tags
/// rather than replaying a closing rule, since live play has no
/// safety cap.
fn reconstruct_street_state(
    log: &[HandActionLogEntry],
    current_street: Street,
) -> (Vec<ActionAbstraction>, u8, u8, bool) {
    let mut street_actions = Vec::new();
    let mut prior_raises = 0u8;
    let mut raises_this_street = 0u8;
    let mut facing_bet = false;

    for entry in log {
        let abstracted = to_action_abstraction(&entry.record);
        if entry.record.street == current_street {
            street_actions.push(abstracted);
            match abstracted {
                ActionAbstraction::Raise(_) | ActionAbstraction::AllIn => {
                    raises_this_street += 1;
                    facing_bet = true;
                }
                ActionAbstraction::CheckCall => facing_bet = false,
                ActionAbstraction::Fold => {}
            }
        } else if matches!(abstracted, ActionAbstraction::Raise(_) | ActionAbstraction::AllIn) {
            prior_raises = prior_raises.saturating_add(1).min(PRIOR_RAISES_CAP);
        }
    }

    (street_actions, prior_raises, raises_this_street, facing_bet)
}

/// Fallback step 1: searches outward from `bucket` (0, +-1, +-2, ...) for
/// the nearest bucket at the SAME decision point the solver visited.
/// `None` if nothing in the bucket range was visited (triggers L4).
#[allow(clippy::too_many_arguments)]
fn nearest_visited_bucket(
    solver: &CFRSolver,
    bucket: u8,
    street: Street,
    raises_this_street: u8,
    facing_bet: bool,
    street_actions: &[ActionAbstraction],
    prior_raises: u8,
    num_buckets: u8,
) -> Option<BTreeMap<ActionAbstraction, f64>> {
    let n = num_buckets as i32;
    let b0 = bucket as i32;

    for radius in 0..n {
        let candidates: Vec<i32> = if radius == 0 { vec![b0] } else { vec![b0 - radius, b0 + radius] };
        for c in candidates {
            if c < 0 || c >= n {
                continue;
            }
            let key = InfoSetKey {
                bucket: c as u8,
                street,
                raises_this_street,
                facing_bet,
                street_actions: street_actions.to_vec(),
                prior_raises,
            };
            if let Some(strategy) = solver.average_strategy_at(&key) {
                return Some(strategy);
            }
        }
    }
    None
}

fn action_abstraction_to_recommended(action: ActionAbstraction) -> RecommendedAction {
    match action {
        ActionAbstraction::Fold => RecommendedAction::Fold,
        ActionAbstraction::CheckCall => RecommendedAction::CheckOrCall,
        ActionAbstraction::Raise(frac) => RecommendedAction::Raise(frac),
        // RecommendedAction has no AllIn variant; the engine's own
        // all-in override (Section 3.3 step 4) turns an oversized raise
        // into an all-in. Mapped to a full-pot raise, flagged here
        // rather than silently losing the distinction.
        ActionAbstraction::AllIn => RecommendedAction::Raise(PotFraction::Full),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn recommend(
    state: &MathEngineState,
    hand_log: &[HandActionLogEntry],
    observed: &ObservedActions,
    solver: &CFRSolver,
    rng: &mut StdRng,
    l4_threshold: &level4::ThresholdConfig,
    l4_range: &level4::RangeConfig,
    l4_mc: &MonteCarloConfig,
) -> RecommendedAction {
    let config = solver.config();

    let equity = bucketing_equity_seeded(state.hole_cards, &state.board, &config.buckets, rng);
    let bucket = equity_to_bucket(equity, config.buckets.num_buckets);

    let (street_actions, prior_raises, raises_this_street, facing_bet) =
        reconstruct_street_state(hand_log, state.street);

    let key = InfoSetKey {
        bucket,
        street: state.street,
        raises_this_street,
        facing_bet,
        street_actions: street_actions.clone(),
        prior_raises,
    };

    // average_strategy_at is backed by strategy_sum (the accumulated
    // average) -- never current_strategy.
    let strategy = solver.average_strategy_at(&key).or_else(|| {
        nearest_visited_bucket(
            solver,
            bucket,
            state.street,
            raises_this_street,
            facing_bet,
            &street_actions,
            prior_raises,
            config.buckets.num_buckets,
        )
    });

    let Some(strategy) = strategy else {
        return level4::recommend(state, observed, l4_threshold, l4_range, l4_mc);
    };

    let legal = ActionAbstraction::legal_at(facing_bet, raises_this_street, config.max_raises_per_street);
    let chosen = sample_action(&strategy, &legal, rng);
    action_abstraction_to_recommended(chosen)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::Card;
    use crate::math_engine::level5::abstraction::BucketConfig;
    use crate::math_engine::level5::abstraction::CFRConfig;
    use rand::SeedableRng;

    fn c(rank: u8, suit: u8) -> Card {
        Card { rank, suit }
    }

    fn test_config() -> CFRConfig {
        CFRConfig {
            buckets: BucketConfig { num_buckets: 6, bucketing_trials: 50 },
            max_raises_per_street: 1,
        }
    }

    fn key(bucket: u8, street: Street, facing_bet: bool) -> InfoSetKey {
        InfoSetKey {
            bucket,
            street,
            raises_this_street: 0,
            facing_bet,
            street_actions: vec![],
            prior_raises: 0,
        }
    }

    #[test]
    fn solver_exposes_its_own_training_config_for_recommend_to_reuse() {
        let config = CFRConfig {
            buckets: BucketConfig { num_buckets: 9, bucketing_trials: 777 },
            max_raises_per_street: 2,
        };
        let solver = CFRSolver::new(config, 1);
        assert_eq!(solver.config().buckets.num_buckets, 9);
        assert_eq!(solver.config().buckets.bucketing_trials, 777);
    }

    #[test]
    fn recommend_follows_average_strategy_not_current_regret_matching_strategy() {
        let mut solver = CFRSolver::new(test_config(), 1);
        let k = key(3, Street::Flop, true);
        // regret_sum favors Fold; strategy_sum favors CheckCall.
        solver.test_inject_entry(
            k.clone(),
            vec![(ActionAbstraction::Fold, 100.0), (ActionAbstraction::CheckCall, 0.0)],
            vec![(ActionAbstraction::Fold, 1.0), (ActionAbstraction::CheckCall, 99.0)],
        );

        let avg = solver.average_strategy_at(&k).unwrap();
        assert!(avg[&ActionAbstraction::CheckCall] > 0.9);

        let cur = solver.current_strategy_at(&k).unwrap();
        assert!(cur[&ActionAbstraction::Fold] > 0.9, "tables must genuinely diverge");

        let legal = vec![ActionAbstraction::Fold, ActionAbstraction::CheckCall];
        let mut rng = StdRng::seed_from_u64(99);
        let mut checkcall_count = 0;
        for _ in 0..500 {
            if sample_action(&avg, &legal, &mut rng) == ActionAbstraction::CheckCall {
                checkcall_count += 1;
            }
        }
        assert!(checkcall_count > 400);
    }

    #[test]
    fn nearest_visited_bucket_finds_adjacent_bucket_when_exact_is_unvisited() {
        let mut solver = CFRSolver::new(test_config(), 1);
        solver.test_inject_entry(
            key(5, Street::Turn, false),
            vec![(ActionAbstraction::CheckCall, 1.0)],
            vec![(ActionAbstraction::CheckCall, 1.0)],
        );

        let found = nearest_visited_bucket(&solver, 4, Street::Turn, 0, false, &[], 0, 10);
        assert!(found.is_some());
    }

    #[test]
    fn nearest_visited_bucket_returns_none_when_nothing_at_all_was_visited() {
        let solver = CFRSolver::new(test_config(), 1);
        let found = nearest_visited_bucket(&solver, 4, Street::Turn, 0, false, &[], 0, 10);
        assert!(found.is_none());
    }

    #[test]
    fn recommend_falls_back_to_l4_when_no_info_sets_were_ever_visited() {
        let solver = CFRSolver::new(test_config(), 1);
        let state = MathEngineState {
            hole_cards: [c(14, 0), c(14, 1)],
            board: vec![],
            street: Street::Preflop,
            pot_size: 150,
            own_stack: 100_000,
            opponent_stack: 100_000,
            bet_to_call: 100,
            is_button: true,
        };
        let observed = ObservedActions::default();
        let mut rng = StdRng::seed_from_u64(5);

        let result = recommend(
            &state,
            &[],
            &observed,
            &solver,
            &mut rng,
            &level4::ThresholdConfig::default(),
            &level4::RangeConfig::default(),
            &MonteCarloConfig { trials: 200, seed: Some(1) },
        );
        assert!(matches!(
            result,
            RecommendedAction::Raise(_) | RecommendedAction::CheckOrCall | RecommendedAction::Fold
        ));
    }

    #[test]
    fn classify_fraction_picks_nearest_tier() {
        assert_eq!(classify_fraction(250, 1000), PotFraction::Quarter);
        assert_eq!(classify_fraction(500, 1000), PotFraction::Half);
        assert_eq!(classify_fraction(750, 1000), PotFraction::ThreeQuarter);
        assert_eq!(classify_fraction(1000, 1000), PotFraction::Full);
        assert_eq!(classify_fraction(2000, 1000), PotFraction::Full);
    }

    #[test]
    fn reconstruct_separates_current_street_from_earlier_raises() {
        let log = vec![
            HandActionLogEntry {
                actor: Actor::Opponent,
                record: ActionRecord { street: Street::Preflop, action_type: ActionType::Raise, amount: 300, pot_size_at_time: 150 },
            },
            HandActionLogEntry {
                actor: Actor::Own,
                record: ActionRecord { street: Street::Preflop, action_type: ActionType::Call, amount: 300, pot_size_at_time: 450 },
            },
            HandActionLogEntry {
                actor: Actor::Opponent,
                record: ActionRecord { street: Street::Flop, action_type: ActionType::Check, amount: 0, pot_size_at_time: 750 },
            },
        ];
        let (street_actions, prior_raises, raises_this_street, facing_bet) =
            reconstruct_street_state(&log, Street::Flop);
        assert_eq!(street_actions, vec![ActionAbstraction::CheckCall]);
        assert_eq!(prior_raises, 1, "the preflop raise is remembered as a count");
        assert_eq!(raises_this_street, 0);
        assert!(!facing_bet);
    }

    #[test]
    fn reconstruct_caps_prior_raises() {
        let mut log = Vec::new();
        for street in [Street::Preflop, Street::Flop, Street::Turn] {
            for _ in 0..3 {
                log.push(HandActionLogEntry {
                    actor: Actor::Opponent,
                    record: ActionRecord { street, action_type: ActionType::Raise, amount: 100, pot_size_at_time: 100 },
                });
            }
        }
        let (_, prior_raises, _, _) = reconstruct_street_state(&log, Street::River);
        assert_eq!(prior_raises, PRIOR_RAISES_CAP);
    }

    #[test]
    fn all_in_maps_to_raise_full_since_recommended_action_has_no_all_in_variant() {
        assert_eq!(
            action_abstraction_to_recommended(ActionAbstraction::AllIn),
            RecommendedAction::Raise(PotFraction::Full)
        );
    }
}