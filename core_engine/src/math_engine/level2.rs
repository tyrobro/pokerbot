//! Math engine Level 2 (Section 4.1): "Static thresholds + basic pot-odds
//! calculation."
//!
//! Confirmed with PRD author: L2 treats the L1 hand-strength percentile
//! directly as an equity proxy (building a real percentile->equity lookup
//! would smuggle L3's Monte Carlo job in a level early). The pot-odds rule
//! is scoped to ONLY widen fold->call; it never touches the raise
//! threshold, which stays pure L1 percentile logic unchanged -- otherwise
//! this would blur into L4's bet-sizing-theory territory.
//!
//! Exact rule (PRD author, percentile as a 0-1 fraction, higher=stronger):
//!   required_equity = amount_to_call / pot_after_call
//!   if percentile >= L1's raise threshold -> raise (unchanged from L1)
//!   elif percentile >= required_equity    -> call (new: pot-odds widening)
//!   else                                   -> fold

use super::level1::{self, ThresholdConfig as L1ThresholdConfig};
use super::{MathEngineState, RecommendedAction};

/// Reuses L1's config wholesale (raise cutoff, raise size, fold cutoff) --
/// L2 adds pot-odds reasoning ON TOP of L1's thresholds, it doesn't
/// replace them. See module doc: the fold cutoff below is intentionally
/// unused by this level's logic, kept only because L1ThresholdConfig is
/// shared; L2's fold/call boundary is decided by pot odds instead.
pub type ThresholdConfig = L1ThresholdConfig;

/// pot_after_call per the Section 3.3 / betting.rs formula: the pot
/// including this call, before any raise on top of it.
fn pot_after_call(pot_before_action: u64, amount_to_call: u64) -> u64 {
    pot_before_action.saturating_add(amount_to_call)
}

fn required_equity(amount_to_call: u64, pot_after_call: u64) -> f64 {
    if pot_after_call == 0 {
        0.0
    } else {
        amount_to_call as f64 / pot_after_call as f64
    }
}

/// Level 2 recommendation (Section 4.1): L1's percentile thresholds,
/// unchanged for the raise branch; pot-odds reasoning widens the
/// fold/call boundary only.
pub fn recommend(state: &MathEngineState, config: &ThresholdConfig) -> RecommendedAction {
    recommend_capped(state, config, false)
}

pub fn recommend_capped(
    state: &MathEngineState,
    config: &ThresholdConfig,
    facing_raise: bool,
) -> RecommendedAction {
    let percentile = level1::hand_strength_percentile_pub(state);

    if percentile >= config.raise_above_percentile && !facing_raise {
        return RecommendedAction::Raise(config.raise_size);
    }
    if state.bet_to_call == 0 {
        return RecommendedAction::CheckOrCall;
    }
    let pac = pot_after_call(state.pot_size, state.bet_to_call);
    if percentile >= required_equity(state.bet_to_call, pac) {
        RecommendedAction::CheckOrCall
    } else {
        RecommendedAction::Fold
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::Card;
    use crate::game::Street;

    fn c(rank: u8, suit: u8) -> Card {
        Card { rank, suit }
    }

    fn state_with(hole: [Card; 2], pot_size: u64, bet_to_call: u64) -> MathEngineState {
        MathEngineState {
            hole_cards: hole,
            board: Vec::new(),
            street: Street::Preflop,
            pot_size,
            own_stack: 100_000,
            opponent_stack: 100_000,
            bet_to_call,
            is_button: true,
        }
    }

    // ---- required_equity arithmetic ----

    #[test]
    fn required_equity_pot_odds_arithmetic() {
        // pot_before_action=200, amount_to_call=100 -> pot_after_call=300.
        // required_equity = 100/300 = 0.3333...
        let pac = pot_after_call(200, 100);
        assert_eq!(pac, 300);
        let req = required_equity(100, pac);
        assert!((req - (1.0 / 3.0)).abs() < 1e-9);
    }

    #[test]
    fn facing_a_raise_a_premium_hand_calls_instead_of_re_raising() {
        let config = ThresholdConfig::default();
        let state = state_with([c(14, 0), c(14, 1)], 150, 100);
        assert_eq!(recommend_capped(&state, &config, false), RecommendedAction::Raise(config.raise_size));
        assert_eq!(recommend_capped(&state, &config, true), RecommendedAction::CheckOrCall);
    }

    #[test]
    fn required_equity_is_zero_with_nothing_to_call() {
        assert_eq!(required_equity(0, 500), 0.0);
    }

    // ---- raise branch is byte-for-byte identical to L1, pot odds never
    // touch it (PRD author's second confirmed constraint) ----

    #[test]
    fn raise_threshold_is_unaffected_by_pot_odds() {
        // AA: percentile 1.0, comfortably above raise_above_percentile
        // regardless of how large amount_to_call is relative to the pot.
        let config = ThresholdConfig::default();
        let huge_bet_state = state_with([c(14, 0), c(14, 1)], 100, 1_000_000);
        assert_eq!(
            recommend(&huge_bet_state, &config),
            RecommendedAction::Raise(config.raise_size)
        );
    }

    #[test]
    fn raise_cutoff_matches_l1_exactly_at_the_boundary() {
        // Any hand L1 would raise, L2 must also raise -- same cutoff,
        // same config field, no pot-odds override possible at this tier.
        let config = ThresholdConfig::default();
        let hole = [c(14, 0), c(14, 1)];
        let l1_state = state_with(hole, 150, 100);
        assert_eq!(
            level1::recommend(&l1_state, &config),
            recommend(&l1_state, &config)
        );
    }

        fn pct(hole: [Card; 2]) -> f64 {
        level1::preflop_percentile(hole)
    }

    #[test]
    fn weak_hand_folds_under_l1_but_calls_under_l2_with_great_pot_odds() {
        // 93o has Chen score 0, which on the real percentile scale is the
        // mid-rank of the whole zero-score class: above 0, below the fold cutoff.
        let config = ThresholdConfig::default();
        let hole = [c(9, 0), c(3, 1)];
        let p = pct(hole);
        // pot 10_000, bet 1 -> required equity = 1/10_001 ~ 0.0001
        let state = state_with(hole, 10_000, 1);
        assert!(p > 0.001 && p < config.fold_below_percentile, "93o percentile {p}");

        assert_eq!(level1::recommend(&state, &config), RecommendedAction::Fold);
        assert_eq!(recommend(&state, &config), RecommendedAction::CheckOrCall);
    }

    #[test]
    fn hand_below_fold_cutoff_but_above_required_equity_calls() {
        let config = ThresholdConfig::default();
        let hole = [c(7, 0), c(2, 1)]; // 72o
        let p = pct(hole);
        // pot 10_000, bet 100 -> required equity = 100/10_100 ~ 0.0099
        let state = state_with(hole, 10_000, 100);
        assert!(p > 0.02 && p < config.fold_below_percentile, "72o percentile {p}");

        assert_eq!(level1::recommend(&state, &config), RecommendedAction::Fold);
        assert_eq!(recommend(&state, &config), RecommendedAction::CheckOrCall);
    }

    #[test]
    fn hand_below_fold_cutoff_and_below_required_equity_still_folds() {
        let config = ThresholdConfig::default();
        let hole = [c(7, 0), c(2, 1)]; // 72o
        let p = pct(hole);
        // pot 100, bet 1_000 -> required equity = 1000/1100 ~ 0.909
        let state = state_with(hole, 100, 1_000);
        assert!(p < 0.9, "72o percentile {p}");

        assert_eq!(level1::recommend(&state, &config), RecommendedAction::Fold);
        assert_eq!(recommend(&state, &config), RecommendedAction::Fold);
    }

    #[test]
    fn no_bet_to_call_short_circuits_to_check() {
        let config = ThresholdConfig::default();
        let state = state_with([c(9, 0), c(3, 1)], 500, 0);
        assert_eq!(recommend(&state, &config), RecommendedAction::CheckOrCall);
    }
}
