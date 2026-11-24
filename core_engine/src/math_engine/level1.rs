//! Math engine Level 1 (Section 4.1): "Crude heuristics — hand-strength
//! percentile thresholds only, no pot odds."
//!
//! Open design decisions (flagged, not silently assumed):
//!   - "Percentile" at L1 is context-free: preflop uses the Chen formula
//!     over the 169 starting-hand types (no opponent-range modeling,
//!     which only enters at L3+); postflop uses made-hand category alone
//!     (ignores kickers/draws -- PRD-author-confirmed as exactly the
//!     right crudeness to separate L1 from L2's pot-odds and L3's
//!     Monte-Carlo equity).
//!   - Percentile maps to action+size via a tiered cutoff structure
//!     (PRD-author-requested): top tier -> raise at one FIXED size
//!     (no sizing reasoning at L1, by design), middle tier -> check/call,
//!     bottom tier -> fold. Both cutoffs AND the fixed raise size live in
//!     `ThresholdConfig`, tunable without touching this file's logic.
//!   - All percentile thresholds below are placeholders pending Sprint 9
//!     calibration (Section 7).

use super::{MathEngineState, RecommendedAction};
use crate::betting::PotFraction;
use crate::card::Card;
use crate::game::Street;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy)]
pub struct ThresholdConfig {
    /// Hands at or above this percentile (0.0-1.0, higher = stronger)
    /// raise, at the fixed `raise_size`.
    pub raise_above_percentile: f64,
    /// Fixed sizing used for every L1 raise -- deliberately not
    /// hand-strength-dependent; "crude" L1 does no sizing reasoning.
    pub raise_size: PotFraction,
    /// Hands below this percentile fold (if facing a bet) or check (if
    /// not). Hands in [fold_below_percentile, raise_above_percentile)
    /// check/call.
    pub fold_below_percentile: f64,
}

impl Default for ThresholdConfig {
    fn default() -> Self {
        // Placeholders (Sprint 9 calibration target, Section 7): raise
        // the best ~15% of hands at half pot, fold the worst ~50%, check
        // or call the middle tier.
        ThresholdConfig {
            raise_above_percentile: 0.85,
            raise_size: PotFraction::Half,
            fold_below_percentile: 0.50,
        }
    }
}

/// Chen formula: a well-known, deterministic, context-free preflop
/// starting-hand strength heuristic (0-20+ points). Used here only as an
/// ordinal ranking source, not reproduced as poker advice/literature text.
pub(crate) fn chen_score(hole_cards: [Card; 2]) -> f64 {
    let mut ranks = [hole_cards[0].rank, hole_cards[1].rank];
    ranks.sort_unstable();
    let (lo, hi) = (ranks[0], ranks[1]);

    let card_points = |rank: u8| -> f64 {
        match rank {
            14 => 10.0,
            13 => 8.0,
            12 => 7.0,
            11 => 6.0,
            r => (r as f64) / 2.0, // 2-10 -> 1.0-5.0
        }
    };

    let mut score = card_points(hi);
    let pair = lo == hi;
    let suited = hole_cards[0].suit == hole_cards[1].suit;
    let gap = (hi - lo).saturating_sub(1);

    if pair {
        score = (card_points(hi) * 2.0).max(5.0);
    }
    if suited {
        score += 2.0;
    }
    if !pair {
        score -= match gap {
            0 => 0.0,
            1 => 1.0,
            2 => 2.0,
            3 => 4.0,
            _ => 5.0,
        };
        // "Straight-capable" bonus: both cards below a Queen and gap <= 1.
        if gap <= 1 && hi < 12 {
            score += 1.0;
        }
    }

    score.max(0.0)
}

const POSTFLOP_SAMPLES: usize = 60_000;
const NUM_CATEGORIES: usize = 9; // high card .. straight flush

fn full_deck() -> Vec<Card> {
    (0..4u8)
        .flat_map(|suit| (2..=14u8).map(move |rank| Card { rank, suit }))
        .collect()
}

/// Mid-rank percentile of `x` within an ascending-sorted list: the share of
/// entries strictly below plus half the share equal to it.
fn midrank_percentile(sorted: &[f64], x: f64) -> f64 {
    let below = sorted.partition_point(|&v| v < x);
    let at_or_below = sorted.partition_point(|&v| v <= x);
    (below + at_or_below) as f64 / 2.0 / sorted.len() as f64
}

/// Chen scores of all 1,326 starting combos, ascending. Built once.
fn preflop_sorted_scores() -> &'static Vec<f64> {
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let deck = full_deck();
        let mut v = Vec::with_capacity(1326);
        for i in 0..deck.len() {
            for j in (i + 1)..deck.len() {
                v.push(chen_score([deck[i], deck[j]]));
            }
        }
        v.sort_by(|a, b| a.total_cmp(b));
        v
    })
}

/// Real percentile (0.0-1.0) of a starting hand among all starting hands.
pub(crate) fn preflop_percentile(hole_cards: [Card; 2]) -> f64 {
    midrank_percentile(preflop_sorted_scores(), chen_score(hole_cards))
}

fn has_straight(present: &[bool; 15]) -> bool {
    let mut p = *present;
    p[1] = p[14]; // ace plays low
    (1..=10).any(|start| (start..start + 5).all(|r| p[r]))
}

/// Made-hand category of 5-7 cards: 0 high card, 1 pair, 2 two pair,
/// 3 trips, 4 straight, 5 flush, 6 full house, 7 quads, 8 straight flush.
pub(crate) fn made_category(cards: &[Card]) -> u8 {
    let mut rank_counts = [0u8; 15];
    let mut suit_counts = [0u8; 4];
    let mut present = [false; 15];
    for c in cards {
        rank_counts[c.rank as usize] += 1;
        suit_counts[c.suit as usize] += 1;
        present[c.rank as usize] = true;
    }

    let flush_suit = (0..4usize).find(|&s| suit_counts[s] >= 5);
    if let Some(s) = flush_suit {
        let mut in_suit = [false; 15];
        for c in cards.iter().filter(|c| c.suit as usize == s) {
            in_suit[c.rank as usize] = true;
        }
        if has_straight(&in_suit) {
            return 8;
        }
    }

    let quads = rank_counts.iter().filter(|&&n| n == 4).count();
    let trips = rank_counts.iter().filter(|&&n| n == 3).count();
    let pairs = rank_counts.iter().filter(|&&n| n == 2).count();

    if quads >= 1 {
        7
    } else if trips >= 1 && (pairs >= 1 || trips >= 2) {
        6
    } else if flush_suit.is_some() {
        5
    } else if has_straight(&present) {
        4
    } else if trips >= 1 {
        3
    } else if pairs >= 2 {
        2
    } else if pairs == 1 {
        1
    } else {
        0
    }
}

/// Mid-rank percentile of each made-hand category among random hands on a
/// board of `board_len` cards (3, 4 or 5). Deterministic: fixed seed, built once.
fn postflop_category_percentiles(board_len: usize) -> &'static [f64; NUM_CATEGORIES] {
    static TABLES: [OnceLock<[f64; NUM_CATEGORIES]>; 3] =
        [OnceLock::new(), OnceLock::new(), OnceLock::new()];
    TABLES[board_len - 3].get_or_init(|| {
        let mut rng = StdRng::seed_from_u64(0x4C31_0000 + board_len as u64);
        let mut deck = full_deck();
        let mut counts = [0u64; NUM_CATEGORIES];
        for _ in 0..POSTFLOP_SAMPLES {
            deck.shuffle(&mut rng);
            counts[made_category(&deck[..2 + board_len]) as usize] += 1;
        }
        let total = POSTFLOP_SAMPLES as f64;
        let mut out = [0.0; NUM_CATEGORIES];
        let mut below = 0u64;
        for c in 0..NUM_CATEGORIES {
            out[c] = (below as f64 + counts[c] as f64 / 2.0) / total;
            below += counts[c];
        }
        out
    })
}

pub fn hand_strength_percentile_pub(state: &MathEngineState) -> f64 {
    let board_len = state.board.len();
    if state.street == Street::Preflop || !(3..=5).contains(&board_len) {
        return preflop_percentile(state.hole_cards);
    }
    let mut cards = Vec::with_capacity(7);
    cards.extend_from_slice(&state.hole_cards);
    cards.extend_from_slice(&state.board);
    postflop_category_percentiles(board_len)[made_category(&cards) as usize]
}

/// Level 1 recommendation (Section 4.1): tiered percentile thresholds,
/// fixed raise size, no pot odds, no opponent modeling.
pub fn recommend(state: &MathEngineState, config: &ThresholdConfig) -> RecommendedAction {
    recommend_capped(state, config, false)
}

/// Item 3 decision (b): L1 may open the betting, but when the street already
/// holds a raise, the raise branch becomes a call/fold decision (never escalates).
pub fn recommend_capped(
    state: &MathEngineState,
    config: &ThresholdConfig,
    facing_raise: bool,
) -> RecommendedAction {
    let percentile = hand_strength_percentile_pub(state);

    if percentile >= config.raise_above_percentile && !facing_raise {
        RecommendedAction::Raise(config.raise_size)
    } else if percentile < config.fold_below_percentile {
        if state.bet_to_call == 0 {
            RecommendedAction::CheckOrCall
        } else {
            RecommendedAction::Fold
        }
    } else {
        RecommendedAction::CheckOrCall
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hand_eval::evaluate_hand;

    fn c(rank: u8, suit: u8) -> Card {
        Card { rank, suit }
    }

    fn base_state(hole: [Card; 2]) -> MathEngineState {
        MathEngineState {
            hole_cards: hole,
            board: Vec::new(),
            street: Street::Preflop,
            pot_size: 150,
            own_stack: 100_000,
            opponent_stack: 100_000,
            bet_to_call: 100,
            is_button: true,
        }
    }

    #[test]
    fn facing_a_raise_a_premium_hand_calls_instead_of_re_raising() {
        let state = base_state([c(14, 0), c(14, 1)]);
        let config = ThresholdConfig::default();
        assert_eq!(recommend_capped(&state, &config, false), RecommendedAction::Raise(config.raise_size));
        assert_eq!(recommend_capped(&state, &config, true), RecommendedAction::CheckOrCall);
    }

    #[test]
    fn facing_a_raise_weak_hands_still_fold() {
        let state = base_state([c(7, 0), c(2, 1)]);
        assert_eq!(recommend_capped(&state, &ThresholdConfig::default(), true), RecommendedAction::Fold);
    }

    #[test]
    fn pocket_aces_scores_highest_among_pairs() {
        let aa = chen_score([c(14, 0), c(14, 1)]);
        let kk = chen_score([c(13, 0), c(13, 1)]);
        assert!(aa > kk);
    }

    #[test]
    fn suited_connector_beats_offsuit_same_ranks() {
        let suited = chen_score([c(9, 0), c(10, 0)]);
        let offsuit = chen_score([c(9, 0), c(10, 1)]);
        assert!(suited > offsuit);
    }

    #[test]
    fn seven_deuce_offsuit_is_among_the_worst_hands() {
        // The canonical "worst starting hand" in poker literature.
        let worst = chen_score([c(7, 0), c(2, 1)]);
        let premium = chen_score([c(14, 0), c(14, 1)]);
        assert!(worst < premium / 2.0);
    }

    #[test]
    fn pair_score_is_never_negative() {
        let low_pair = chen_score([c(2, 0), c(2, 1)]);
        assert!(low_pair >= 0.0);
    }

    // ---- recommend(): threshold branches, each hand's score/percentile
    // computed explicitly in the comment so a future threshold change
    // (Sprint 9) can't silently invalidate the expectation unnoticed ----

    #[test]
    fn premium_pair_raises() {
        // AA: pair, card_points(14)=10 -> score=max(20,5)=20 -> percentile 1.0.
        let state = base_state([c(14, 0), c(14, 1)]);
        let config = ThresholdConfig::default();
        assert_eq!(
            recommend(&state, &config),
            RecommendedAction::Raise(config.raise_size)
        );
    }

    #[test]
    fn trash_hand_folds_facing_a_bet() {
        // 72o: hi=7 -> 3.5, not suited, gap=(7-2-1)=4 -> deduct 5,
        // gap>1 so no straight bonus -> score=max(0, 3.5-5)=0 -> percentile 0.0.
        let state = base_state([c(7, 0), c(2, 1)]);
        let config = ThresholdConfig::default();
        assert_eq!(recommend(&state, &config), RecommendedAction::Fold);
    }

    #[test]
    fn trash_hand_checks_when_nothing_to_call() {
        let mut state = base_state([c(7, 0), c(2, 1)]);
        state.bet_to_call = 0;
        let config = ThresholdConfig::default();
        assert_eq!(recommend(&state, &config), RecommendedAction::CheckOrCall);
    }

    #[test]
    fn medium_hand_checks_or_calls() {
        // 22 has Chen score 5.0, mid-rank percentile roughly 0.6: between
        // fold_below (0.50) and raise_above (0.85).
        let state = base_state([c(2, 0), c(2, 1)]);
        let config = ThresholdConfig::default();
        assert_eq!(recommend(&state, &config), RecommendedAction::CheckOrCall);
    }

    // ---- postflop: made-hand category drives percentile ----

    #[test]
    fn postflop_quads_raises() {
        let state = MathEngineState {
            hole_cards: [c(9, 0), c(9, 1)],
            board: vec![c(9, 2), c(9, 3), c(2, 0), c(5, 1), c(7, 2)],
            street: Street::River,
            pot_size: 1000,
            own_stack: 100_000,
            opponent_stack: 100_000,
            bet_to_call: 500,
            is_button: true,
        };
        let config = ThresholdConfig::default();
        assert_eq!(
            recommend(&state, &config),
            RecommendedAction::Raise(config.raise_size)
        );
    }

    #[test]
    fn postflop_high_card_folds_facing_a_bet() {
        let state = MathEngineState {
            hole_cards: [c(3, 0), c(4, 1)],
            board: vec![c(9, 2), c(11, 3), c(2, 0), c(13, 1), c(7, 2)],
            street: Street::River,
            pot_size: 1000,
            own_stack: 100_000,
            opponent_stack: 100_000,
            bet_to_call: 500,
            is_button: true,
        };
        let config = ThresholdConfig::default();
        assert_eq!(recommend(&state, &config), RecommendedAction::Fold);
    }

    #[test]
    fn custom_threshold_config_changes_the_decision() {
        let state = base_state([c(10, 0), c(9, 0)]); // suited -> score 8.0, percentile 0.4
        let lenient = ThresholdConfig {
            raise_above_percentile: 0.3, // much lower bar
            raise_size: PotFraction::Half,
            fold_below_percentile: 0.1,
        };
        assert_eq!(
            recommend(&state, &lenient),
            RecommendedAction::Raise(lenient.raise_size)
        );
    }

    #[test]
    fn raise_size_is_configurable_not_hardcoded() {
        // Same premium hand as the default-config test, but a different
        // fixed raise size -- proves recommend() reads raise_size from
        // config rather than hardcoding a literal.
        let state = base_state([c(14, 0), c(14, 1)]);
        let config = ThresholdConfig {
            raise_above_percentile: 0.85,
            raise_size: PotFraction::Full,
            fold_below_percentile: 0.50,
        };
        assert_eq!(
            recommend(&state, &config),
            RecommendedAction::Raise(PotFraction::Full)
        );
    }

    #[test]
    fn thresholds_select_roughly_the_share_of_hands_their_comments_claim() {
        // The old scale raised 0.5% of hands and folded 95.6% facing a bet.
        // Bands are my estimates (Chen scores tie heavily, so shares move in
        // steps), not measured values.
        let deck = full_deck();
        let (mut total, mut raise, mut fold) = (0usize, 0usize, 0usize);
        for i in 0..deck.len() {
            for j in (i + 1)..deck.len() {
                let p = preflop_percentile([deck[i], deck[j]]);
                total += 1;
                if p >= 0.85 { raise += 1; }
                if p < 0.50 { fold += 1; }
            }
        }
        let (r, f) = (raise as f64 / total as f64, fold as f64 / total as f64);
        println!("raise share {r:.3}, fold share {f:.3}");
        assert!((0.08..=0.22).contains(&r), "raise share {r}");
        assert!((0.35..=0.55).contains(&f), "fold share {f}");
    }

    #[test]
    fn preflop_percentile_orders_known_hands() {
        let aa = preflop_percentile([c(14, 0), c(14, 1)]);
        let aks = preflop_percentile([c(14, 0), c(13, 0)]);
        let ako = preflop_percentile([c(14, 0), c(13, 1)]);
        let low_pair = preflop_percentile([c(2, 0), c(2, 1)]);
        let worst = preflop_percentile([c(7, 0), c(2, 1)]);
        assert!(aa > aks && aks > ako && ako > low_pair && low_pair > worst);
        assert!(ako > 0.85, "AKo should now be a raise hand: {ako}");
    }

    #[test]
    fn made_category_known_hands() {
        let wheel = [c(14, 0), c(2, 1), c(3, 2), c(4, 3), c(5, 0)];
        assert_eq!(made_category(&wheel), 4);
        let flush = [c(2, 0), c(5, 0), c(9, 0), c(11, 0), c(13, 0), c(3, 1)];
        assert_eq!(made_category(&flush), 5);
        let boat = [c(9, 0), c(9, 1), c(9, 2), c(4, 0), c(4, 1)];
        assert_eq!(made_category(&boat), 6);
        let straight_flush = [c(5, 2), c(6, 2), c(7, 2), c(8, 2), c(9, 2), c(2, 0)];
        assert_eq!(made_category(&straight_flush), 8);
        let two_pair_not_boat = [c(9, 0), c(9, 1), c(4, 0), c(4, 1), c(13, 2)];
        assert_eq!(made_category(&two_pair_not_boat), 2);
    }

    #[test]
    fn made_category_agrees_with_the_real_evaluator_on_seven_cards() {
        let mut rng = StdRng::seed_from_u64(99);
        let mut deck = full_deck();
        for _ in 0..3_000 {
            deck.shuffle(&mut rng);
            let seven: [Card; 7] = [deck[0], deck[1], deck[2], deck[3], deck[4], deck[5], deck[6]];
            assert_eq!(
                made_category(&seven),
                evaluate_hand(&seven).category as u8,
                "mismatch on {seven:?}"
            );
        }
    }

    #[test]
    fn postflop_percentiles_increase_with_category_and_print_for_review() {
        for len in 3..=5 {
            let t = postflop_category_percentiles(len);
            println!("board {len}: {t:.3?}");
            for w in t.windows(2) {
                assert!(w[0] <= w[1], "not monotone on board {len}: {t:?}");
            }
            assert!(t[0] < 0.5 && t[8] > 0.99);
        }
    }
}
