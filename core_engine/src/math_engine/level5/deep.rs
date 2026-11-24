//! Sprint 15 follow-up, item #1 (option 3): depth-aware L5 solver.
//!
//! The older solver (cfr.rs) solves a game with stacks capped at one pot-
//! fraction unit and no blinds, while the tournament starts 1000 BB deep.
//! This solver models real chips in big-blind units: blinds posted (SB acts
//! first preflop and can fold; BB acts first postflop), Section 3.3 raise
//! sizing with the min-raise rule, raises that cover the stack become all-ins,
//! and the starting stack is sampled per training deal (log-uniform).
//!
//! The info-set key adds a coarse stack-to-pot bucket measured at the START
//! of the street, so one blueprint serves every depth. Like cfr.rs's
//! compressed key it is imperfect-recall (earlier-street bet sizes are
//! forgotten), so CFR's formal convergence guarantee does not strictly apply;
//! real-play strength (scripts/ladder_deep.py) is the measure we trust.
//!
//! Known approximations: no chip denominations; equal effective stacks (the
//! uncalled excess is ignored); live raise tiers are inferred from chip
//! amounts; values are normalized by the sampled starting stack.

use super::abstraction::{
    bucketing_equity_seeded, equity_to_bucket, ActionAbstraction, CFRConfig, PRIOR_RAISES_CAP,
};
use super::cfr::sample_action;
use super::recommend::{Actor, HandActionLogEntry};
use crate::betting::{ActionType, PotFraction};
use crate::card::Card;
use crate::game::Street;
use crate::hand_eval::evaluate_hand;
use crate::math_engine::level3::MonteCarloConfig;
use crate::math_engine::{level4, MathEngineState, ObservedActions, RecommendedAction};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

const SB: f64 = 0.5;
const BB: f64 = 1.0;
const EPS: f64 = 1e-9;
const MIN_DEPTH_BB: f64 = 2.0;
const SPR_BOUNDS: [f64; 6] = [1.0, 3.0, 8.0, 20.0, 60.0, 200.0];
pub const NUM_SPR_BUCKETS: u8 = 7;
/// Generous per-iteration guard; it only exists to turn a pathological
/// blowup into a loud failure instead of a silent hang.
const NODES_PER_ITERATION_BUDGET: u64 = 5_000_000;

/// Coarse stack-to-pot bucket (effective stack / pot at the start of a street).
pub fn spr_bucket(effective_remaining: f64, pot: f64) -> u8 {
    if pot <= 0.0 {
        return NUM_SPR_BUCKETS - 1;
    }
    let spr = (effective_remaining / pot).max(0.0);
    for (i, &bound) in SPR_BOUNDS.iter().enumerate() {
        if spr < bound {
            return i as u8;
        }
    }
    SPR_BOUNDS.len() as u8
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DeepKey {
    pub bucket: u8,
    pub street: Street,
    pub raises_this_street: u8,
    pub facing_bet: bool,
    /// Actions (both players) taken so far on the CURRENT street.
    pub street_actions: Vec<ActionAbstraction>,
    /// Raises/all-ins on earlier streets, capped.
    pub prior_raises: u8,
    pub spr_bucket: u8,
}

fn legal_actions(
    facing_bet: bool,
    raises_this_street: u8,
    max_raises: u8,
    can_raise: bool,
) -> Vec<ActionAbstraction> {
    let mut v = Vec::new();
    if facing_bet {
        v.push(ActionAbstraction::Fold);
    }
    v.push(ActionAbstraction::CheckCall);
    if can_raise {
        if raises_this_street < max_raises {
            v.push(ActionAbstraction::Raise(PotFraction::Quarter));
            v.push(ActionAbstraction::Raise(PotFraction::Half));
            v.push(ActionAbstraction::Raise(PotFraction::ThreeQuarter));
            v.push(ActionAbstraction::Raise(PotFraction::Full));
        }
        v.push(ActionAbstraction::AllIn);
    }
    v
}

/// The legal action set as a pure function of the key (a shove cannot be
/// re-raised).
pub fn legal_for_key(key: &DeepKey, max_raises: u8) -> Vec<ActionAbstraction> {
    legal_actions(
        key.facing_bet,
        key.raises_this_street,
        max_raises,
        key.street_actions.last() != Some(&ActionAbstraction::AllIn),
    )
}

fn fraction_value(f: PotFraction) -> f64 {
    match f {
        PotFraction::Quarter => 0.25,
        PotFraction::Half => 0.5,
        PotFraction::ThreeQuarter => 0.75,
        PotFraction::Full => 1.0,
    }
}

fn street_index(s: Street) -> usize {
    match s {
        Street::Preflop => 0,
        Street::Flop => 1,
        Street::Turn => 2,
        Street::River => 3,
    }
}

fn board_len_for(s: Street) -> usize {
    match s {
        Street::Preflop => 0,
        Street::Flop => 3,
        Street::Turn => 4,
        Street::River => 5,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    A, // small blind / button: first to act preflop
    B, // big blind: first to act postflop
}

impl Role {
    fn other(self) -> Role {
        match self {
            Role::A => Role::B,
            Role::B => Role::A,
        }
    }
}

struct Deal {
    hole_a: [Card; 2],
    hole_b: [Card; 2],
    board: [Card; 5],
    bucket_a: [u8; 4],
    bucket_b: [u8; 4],
    stack: f64,
}

#[derive(Debug, Clone)]
struct Node {
    street: Street,
    acting: Role,
    invested_a: f64,
    invested_b: f64,
    street_a: f64,
    street_b: f64,
    raises: u8,
    last_raise: f64,
    street_actions: Vec<ActionAbstraction>,
    prior_raises: u8,
    /// Pot and effective remaining stack at the START of this street.
    street_pot0: f64,
    street_rem0: f64,
}

impl Node {
    fn root(stack: f64) -> Node {
        Node {
            street: Street::Preflop,
            acting: Role::A,
            invested_a: SB,
            invested_b: BB,
            street_a: SB,
            street_b: BB,
            raises: 0,
            last_raise: BB,
            street_actions: Vec::new(),
            prior_raises: 0,
            street_pot0: SB + BB,
            street_rem0: stack - BB,
        }
    }

    fn invested(&self, r: Role) -> f64 {
        match r {
            Role::A => self.invested_a,
            Role::B => self.invested_b,
        }
    }

    fn street_committed(&self, r: Role) -> f64 {
        match r {
            Role::A => self.street_a,
            Role::B => self.street_b,
        }
    }

    fn pot(&self) -> f64 {
        self.invested_a + self.invested_b
    }

    fn to_call(&self) -> f64 {
        (self.street_committed(self.acting.other()) - self.street_committed(self.acting)).max(0.0)
    }

    fn facing_bet(&self) -> bool {
        self.to_call() > EPS
    }
    
    #[cfg(test)]
    fn can_raise(&self) -> bool {
        self.street_actions.last() != Some(&ActionAbstraction::AllIn)
    }

    fn add_chips(&mut self, r: Role, amount: f64) {
        match r {
            Role::A => {
                self.invested_a += amount;
                self.street_a += amount;
            }
            Role::B => {
                self.invested_b += amount;
                self.street_b += amount;
            }
        }
    }

    fn key(&self, deal: &Deal) -> DeepKey {
        let buckets = match self.acting {
            Role::A => &deal.bucket_a,
            Role::B => &deal.bucket_b,
        };
        DeepKey {
            bucket: buckets[street_index(self.street)],
            street: self.street,
            raises_this_street: self.raises,
            facing_bet: self.facing_bet(),
            street_actions: self.street_actions.clone(),
            prior_raises: self.prior_raises,
            spr_bucket: spr_bucket(self.street_rem0, self.street_pot0),
        }
    }
}

enum StepResult {
    Fold,
    Continue(Node),
    StreetClosed(Node),
}

fn apply_action(node: &Node, action: ActionAbstraction, stack: f64) -> StepResult {
    let acting = node.acting;
    let to_call = node.to_call();
    let remaining = (stack - node.invested(acting)).max(0.0);

    match action {
        ActionAbstraction::Fold => StepResult::Fold,
        ActionAbstraction::CheckCall => {
            let add = to_call.min(remaining).max(0.0);
            let mut next = node.clone();
            next.add_chips(acting, add);
            // A check/call closes the street unless it is the street's first
            // action (the SB's preflop limp, or the first postflop check).
            let closes = !node.street_actions.is_empty();
            next.street_actions.push(ActionAbstraction::CheckCall);
            if closes {
                StepResult::StreetClosed(next)
            } else {
                next.acting = acting.other();
                StepResult::Continue(next)
            }
        }
        ActionAbstraction::Raise(_) | ActionAbstraction::AllIn => {
            let (add, label) = match action {
                ActionAbstraction::Raise(f) => {
                    let pot_after_call = node.pot() + to_call;
                    let increment = (fraction_value(f) * pot_after_call).max(node.last_raise);
                    let total = to_call + increment;
                    if total >= remaining - EPS {
                        (remaining, ActionAbstraction::AllIn)
                    } else {
                        (total, action)
                    }
                }
                _ => (remaining, ActionAbstraction::AllIn),
            };
            let mut next = node.clone();
            next.add_chips(acting, add);
            next.raises = node.raises.saturating_add(1);
            next.last_raise = (add - to_call).max(node.last_raise);
            next.street_actions.push(label);
            next.acting = acting.other();
            StepResult::Continue(next)
        }
    }
}

fn advance_street(closed: &Node, stack: f64) -> Option<Node> {
    let next_street = match closed.street {
        Street::Preflop => Street::Flop,
        Street::Flop => Street::Turn,
        Street::Turn => Street::River,
        Street::River => return None,
    };
    let raises_in_street = closed
        .street_actions
        .iter()
        .filter(|&&a| matches!(a, ActionAbstraction::Raise(_) | ActionAbstraction::AllIn))
        .count() as u8;
    let mut next = closed.clone();
    next.street = next_street;
    next.acting = Role::B;
    next.street_a = 0.0;
    next.street_b = 0.0;
    next.raises = 0;
    next.last_raise = BB;
    next.street_actions = Vec::new();
    next.prior_raises = closed.prior_raises.saturating_add(raises_in_street).min(PRIOR_RAISES_CAP);
    next.street_pot0 = closed.pot();
    next.street_rem0 = (stack - closed.invested_a.max(closed.invested_b)).max(0.0);
    Some(next)
}

/// The next node where anyone can act, or None if the hand goes to showdown
/// (river closed, or a player is all-in and the board just runs out).
fn next_decision_node(closed: &Node, stack: f64) -> Option<Node> {
    let mut current = closed.clone();
    loop {
        let all_in = stack - current.invested_a.max(current.invested_b) <= EPS;
        let next = advance_street(&current, stack)?;
        if !all_in {
            return Some(next);
        }
        current = next;
    }
}

/// Net chips A wins at showdown: +/- the MATCHED amount (any uncalled excess
/// returns to its owner), or 0 on a tie.
fn showdown_value_to_a(deal: &Deal, node: &Node) -> f64 {
    let seven_a: [Card; 7] = [
        deal.hole_a[0], deal.hole_a[1], deal.board[0], deal.board[1], deal.board[2],
        deal.board[3], deal.board[4],
    ];
    let seven_b: [Card; 7] = [
        deal.hole_b[0], deal.hole_b[1], deal.board[0], deal.board[1], deal.board[2],
        deal.board[3], deal.board[4],
    ];
    let matched = node.invested_a.min(node.invested_b);
    match evaluate_hand(&seven_a).cmp(&evaluate_hand(&seven_b)) {
        std::cmp::Ordering::Greater => matched,
        std::cmp::Ordering::Less => -matched,
        std::cmp::Ordering::Equal => 0.0,
    }
}

fn fold_value_to_a(node: &Node, folder: Role) -> f64 {
    match folder {
        Role::A => -node.invested_a,
        Role::B => node.invested_b,
    }
}

fn for_role(role: Role, value_to_a: f64) -> f64 {
    if role == Role::A {
        value_to_a
    } else {
        -value_to_a
    }
}

#[derive(Debug, Clone, PartialEq)]
struct Entry {
    regret_sum: BTreeMap<ActionAbstraction, f64>,
    strategy_sum: BTreeMap<ActionAbstraction, f64>,
}

impl Entry {
    fn new(actions: &[ActionAbstraction]) -> Self {
        let mut regret_sum = BTreeMap::new();
        let mut strategy_sum = BTreeMap::new();
        for &a in actions {
            regret_sum.insert(a, 0.0);
            strategy_sum.insert(a, 0.0);
        }
        Entry { regret_sum, strategy_sum }
    }

    fn actions(&self) -> Vec<ActionAbstraction> {
        self.regret_sum.keys().copied().collect()
    }

    fn current_strategy(&self) -> BTreeMap<ActionAbstraction, f64> {
        let positive: BTreeMap<ActionAbstraction, f64> =
            self.regret_sum.iter().map(|(&a, &r)| (a, r.max(0.0))).collect();
        let total: f64 = positive.values().sum();
        if total > 0.0 {
            positive.into_iter().map(|(a, v)| (a, v / total)).collect()
        } else {
            let n = self.regret_sum.len().max(1) as f64;
            self.regret_sum.keys().map(|&a| (a, 1.0 / n)).collect()
        }
    }

    fn average_strategy(&self) -> BTreeMap<ActionAbstraction, f64> {
        let total: f64 = self.strategy_sum.values().sum();
        if total > 0.0 {
            self.strategy_sum.iter().map(|(&a, &v)| (a, v / total)).collect()
        } else {
            let n = self.strategy_sum.len().max(1) as f64;
            self.strategy_sum.keys().map(|&a| (a, 1.0 / n)).collect()
        }
    }
}

#[derive(Clone, Copy)]
struct Discounts {
    pos: f64,
    neg: f64,
    strat: f64,
}

#[derive(Debug, Clone)]
pub struct DeepStreetSummary {
    pub street: Street,
    pub info_sets: usize,
    /// Info sets whose average strategy has received any update.
    pub trained_info_sets: usize,
    pub mass_weighted_tv_from_uniform: f64,
}

// ---- Live-state reconstruction (inference) ----

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveContext {
    pub street_actions: Vec<ActionAbstraction>,
    pub prior_raises: u8,
    pub raises_this_street: u8,
    pub facing_bet: bool,
    pub spr_bucket: u8,
}

fn nearest_tier(ratio: f64) -> PotFraction {
    let tiers = [
        (0.25, PotFraction::Quarter),
        (0.5, PotFraction::Half),
        (0.75, PotFraction::ThreeQuarter),
        (1.0, PotFraction::Full),
    ];
    let mut best = PotFraction::Full;
    let mut best_dist = f64::INFINITY;
    for (target, frac) in tiers {
        let d = (ratio - target).abs();
        if d < best_dist {
            best_dist = d;
            best = frac;
        }
    }
    best
}

/// Rebuilds the key fields (other than the equity bucket) from the live state
/// and the full both-players action log. Blinds are inferred from the first
/// logged pot (sb ~ pot/3, bb ~ the rest, an approximation when blinds have
/// been rounded); a raise whose actor ends the hand with zero chips behind is
/// labelled AllIn, matching training.
pub fn reconstruct_live(state: &MathEngineState, hand_log: &[HandActionLogEntry]) -> LiveContext {
    let street = state.street;
    let preflop_pot = hand_log.first().map(|e| e.record.pot_size_at_time).unwrap_or(state.pot_size);
    let sb = preflop_pot / 3;
    let bb = preflop_pot - sb;
    let (mut own_commit, mut opp_commit) = if street == Street::Preflop {
        if state.is_button { (sb, bb) } else { (bb, sb) }
    } else {
        (0u64, 0u64)
    };

    let n = hand_log.len();
    let mut later_own = vec![0u64; n + 1];
    let mut later_opp = vec![0u64; n + 1];
    for i in (0..n).rev() {
        let amt = hand_log[i].record.amount;
        let own = hand_log[i].actor == Actor::Own;
        later_own[i] = later_own[i + 1] + if own { amt } else { 0 };
        later_opp[i] = later_opp[i + 1] + if own { 0 } else { amt };
    }

    let mut street_actions = Vec::new();
    let mut prior_raises = 0u8;
    let mut raises_this_street = 0u8;
    let (mut sc_own, mut sc_opp) = (0u64, 0u64);

    for (i, e) in hand_log.iter().enumerate() {
        let rec = &e.record;
        let is_own = e.actor == Actor::Own;
        let aggressive = matches!(rec.action_type, ActionType::Raise | ActionType::AllIn);
        if rec.street != street {
            if aggressive {
                prior_raises = prior_raises.saturating_add(1).min(PRIOR_RAISES_CAP);
            }
            continue;
        }
        let stack_after =
            if is_own { state.own_stack + later_own[i + 1] } else { state.opponent_stack + later_opp[i + 1] };
        let (mine, other) = if is_own { (own_commit, opp_commit) } else { (opp_commit, own_commit) };
        let to_call = other.saturating_sub(mine);
        let label = match rec.action_type {
            ActionType::Fold => ActionAbstraction::Fold,
            ActionType::Check | ActionType::Call => ActionAbstraction::CheckCall,
            ActionType::AllIn => ActionAbstraction::AllIn,
            ActionType::Raise => {
                if stack_after == 0 {
                    ActionAbstraction::AllIn
                } else {
                    let pot_after_call = (rec.pot_size_at_time + to_call).max(1) as f64;
                    let increment = rec.amount.saturating_sub(to_call) as f64;
                    ActionAbstraction::Raise(nearest_tier(increment / pot_after_call))
                }
            }
        };
        if is_own {
            own_commit += rec.amount;
            sc_own += rec.amount;
        } else {
            opp_commit += rec.amount;
            sc_opp += rec.amount;
        }
        if matches!(label, ActionAbstraction::Raise(_) | ActionAbstraction::AllIn) {
            raises_this_street += 1;
        }
        street_actions.push(label);
    }

    let pot0 = state.pot_size.saturating_sub(sc_own + sc_opp) as f64;
    let rem0 = (state.own_stack + sc_own).min(state.opponent_stack + sc_opp) as f64;
    LiveContext {
        street_actions,
        prior_raises,
        raises_this_street,
        facing_bet: state.bet_to_call > 0,
        spr_bucket: spr_bucket(rem0, pot0),
    }
}

fn action_to_recommended(a: ActionAbstraction) -> RecommendedAction {
    match a {
        ActionAbstraction::Fold => RecommendedAction::Fold,
        ActionAbstraction::CheckCall => RecommendedAction::CheckOrCall,
        ActionAbstraction::Raise(f) => RecommendedAction::Raise(f),
        ActionAbstraction::AllIn => RecommendedAction::AllIn,
    }
}

pub struct DeepSolver {
    config: CFRConfig,
    depth_range_bb: (f64, f64),
    regrets: BTreeMap<DeepKey, Entry>,
    rng: StdRng,
    iteration: u32,
    node_visits: u64,
    node_budget: u64,
    lookup_exact: AtomicU64,
    lookup_nearest: AtomicU64,
    lookup_l4: AtomicU64,
}

impl DeepSolver {
    pub fn new(config: CFRConfig, seed: u64, depth_range_bb: (f64, f64)) -> Self {
        assert!(
            depth_range_bb.0 >= MIN_DEPTH_BB && depth_range_bb.1 >= depth_range_bb.0,
            "depth range must satisfy {MIN_DEPTH_BB} <= min <= max"
        );
        DeepSolver {
            config,
            depth_range_bb,
            regrets: BTreeMap::new(),
            rng: StdRng::seed_from_u64(seed),
            iteration: 0,
            node_visits: 0,
            node_budget: u64::MAX,
            lookup_exact: AtomicU64::new(0),
            lookup_nearest: AtomicU64::new(0),
            lookup_l4: AtomicU64::new(0),
        }
    }

    pub fn config(&self) -> &CFRConfig {
        &self.config
    }

    pub fn info_set_count(&self) -> usize {
        self.regrets.len()
    }

    /// (exact hits, nearest-key hits, L4 fallbacks) since construction.
    pub fn lookup_counts(&self) -> (u64, u64, u64) {
        (
            self.lookup_exact.load(Ordering::Relaxed),
            self.lookup_nearest.load(Ordering::Relaxed),
            self.lookup_l4.load(Ordering::Relaxed),
        )
    }

    fn sample_deal(&mut self) -> Deal {
        let (lo, hi) = self.depth_range_bb;
        let stack = if (hi - lo).abs() < 1e-9 {
            lo
        } else {
            self.rng.gen_range(lo.ln()..hi.ln()).exp()
        };

        let mut deck: Vec<Card> = Vec::with_capacity(52);
        for suit in 0..4u8 {
            for rank in 2..=14u8 {
                deck.push(Card { rank, suit });
            }
        }
        deck.shuffle(&mut self.rng);
        let hole_a = [deck[0], deck[1]];
        let hole_b = [deck[2], deck[3]];
        let board: [Card; 5] = [deck[4], deck[5], deck[6], deck[7], deck[8]];

        let bucket_config = self.config.buckets;
        let mut bucket_a = [0u8; 4];
        let mut bucket_b = [0u8; 4];
        for (idx, street) in
            [Street::Preflop, Street::Flop, Street::Turn, Street::River].into_iter().enumerate()
        {
            let n = board_len_for(street);
            let ea = bucketing_equity_seeded(hole_a, &board[0..n], &bucket_config, &mut self.rng);
            let eb = bucketing_equity_seeded(hole_b, &board[0..n], &bucket_config, &mut self.rng);
            bucket_a[idx] = equity_to_bucket(ea, bucket_config.num_buckets);
            bucket_b[idx] = equity_to_bucket(eb, bucket_config.num_buckets);
        }
        Deal { hole_a, hole_b, board, bucket_a, bucket_b, stack }
    }

    /// External-sampling Discounted CFR (alpha=1.5, beta=0.5, gamma=2), same
    /// schedule as cfr.rs.
    pub fn train(&mut self, iterations: u32) {
        self.node_visits = 0;
        self.node_budget = (iterations as u64).saturating_mul(NODES_PER_ITERATION_BUDGET);
        for _ in 0..iterations {
            self.iteration += 1;
            let t = self.iteration as f64;
            let d = Discounts {
                pos: t.powf(1.5) / (t.powf(1.5) + 1.0),
                neg: t.powf(0.5) / (t.powf(0.5) + 1.0),
                strat: (t / (t + 1.0)).powi(2),
            };
            let deal = self.sample_deal();
            for &traverser in &[Role::A, Role::B] {
                let root = Node::root(deal.stack);
                let _ = self.traverse(&deal, &root, traverser, 1.0, d);
            }
        }
    }

    fn traverse(
        &mut self,
        deal: &Deal,
        node: &Node,
        traverser: Role,
        own_reach: f64,
        d: Discounts,
    ) -> f64 {
        self.node_visits += 1;
        assert!(
            self.node_visits < self.node_budget,
            "DeepSolver exceeded its node budget -- likely a tree blowup"
        );

        let key = node.key(deal);
        let legal = legal_for_key(&key, self.config.max_raises_per_street);
        self.regrets.entry(key.clone()).or_insert_with(|| Entry::new(&legal));
        let strategy = self.regrets[&key].current_strategy();

        if node.acting == traverser {
            let mut action_values: BTreeMap<ActionAbstraction, f64> = BTreeMap::new();
            let mut node_value = 0.0;
            for &action in &legal {
                let v = self.step(deal, node, action, traverser, own_reach * strategy[&action], d);
                action_values.insert(action, v);
                node_value += strategy[&action] * v;
            }
            let entry = self.regrets.get_mut(&key).unwrap();
            for &action in &legal {
                let regret = action_values[&action] - node_value;
                let cur = entry.regret_sum[&action];
                let disc = if regret >= 0.0 { d.pos } else { d.neg };
                entry.regret_sum.insert(action, cur * disc + regret);
                let cs = entry.strategy_sum[&action];
                entry.strategy_sum.insert(action, cs * d.strat + own_reach * strategy[&action]);
            }
            node_value
        } else {
            let action = sample_action(&strategy, &legal, &mut self.rng);
            self.step(deal, node, action, traverser, own_reach, d)
        }
    }

    fn step(
        &mut self,
        deal: &Deal,
        node: &Node,
        action: ActionAbstraction,
        traverser: Role,
        own_reach: f64,
        d: Discounts,
    ) -> f64 {
        match apply_action(node, action, deal.stack) {
            StepResult::Fold => for_role(traverser, fold_value_to_a(node, node.acting) / deal.stack),
            StepResult::Continue(next) => self.traverse(deal, &next, traverser, own_reach, d),
            StepResult::StreetClosed(closed) => match next_decision_node(&closed, deal.stack) {
                Some(next) => self.traverse(deal, &next, traverser, own_reach, d),
                None => for_role(traverser, showdown_value_to_a(deal, &closed) / deal.stack),
            },
        }
    }

    pub fn strategy_summary(&self) -> Vec<DeepStreetSummary> {
        let mut by_street: BTreeMap<Street, Vec<(f64, f64)>> = BTreeMap::new();
        for (key, entry) in &self.regrets {
            let mass: f64 = entry.strategy_sum.values().sum();
            let avg = entry.average_strategy();
            let uniform = 1.0 / avg.len().max(1) as f64;
            let tv = 0.5 * avg.values().map(|p| (p - uniform).abs()).sum::<f64>();
            by_street.entry(key.street).or_default().push((mass, tv));
        }
        by_street
            .into_iter()
            .map(|(street, v)| {
                let trained = v.iter().filter(|(m, _)| *m > 0.0).count();
                let total: f64 = v.iter().map(|(m, _)| m).sum();
                let wtv = if total > 0.0 {
                    v.iter().map(|(m, t)| m * t).sum::<f64>() / total
                } else {
                    0.0
                };
                DeepStreetSummary {
                    street,
                    info_sets: v.len(),
                    trained_info_sets: trained,
                    mass_weighted_tv_from_uniform: wtv,
                }
            })
            .collect()
    }

    /// Nearest trained key: same street/history, searching outward in SPR
    /// bucket, then equity bucket.
    fn nearest_entry(&self, key: &DeepKey) -> Option<&Entry> {
        let nb = self.config.buckets.num_buckets as i32;
        let ns = NUM_SPR_BUCKETS as i32;
        let offsets = |r: i32| if r == 0 { vec![0] } else { vec![-r, r] };
        for ds in 0..ns {
            for db in 0..nb {
                for s in offsets(ds) {
                    for b in offsets(db) {
                        let (bb, ss) = (key.bucket as i32 + b, key.spr_bucket as i32 + s);
                        if bb < 0 || bb >= nb || ss < 0 || ss >= ns {
                            continue;
                        }
                        let cand = DeepKey { bucket: bb as u8, spr_bucket: ss as u8, ..key.clone() };
                        if let Some(e) = self.regrets.get(&cand) {
                            return Some(e);
                        }
                    }
                }
            }
        }
        None
    }

    /// Samples from the accumulated AVERAGE strategy (never the current
    /// regret-matching one). The action set comes from the stored entry, so a
    /// live/training mismatch cannot index a missing action. Lookup order:
    /// exact key, nearest key, then L4 (counted separately).
    #[allow(clippy::too_many_arguments)]
    pub fn recommend(
        &self,
        state: &MathEngineState,
        hand_log: &[HandActionLogEntry],
        observed: &ObservedActions,
        rng: &mut StdRng,
        l4_threshold: &level4::ThresholdConfig,
        l4_range: &level4::RangeConfig,
        l4_mc: &MonteCarloConfig,
    ) -> RecommendedAction {
        let cfg = &self.config;
        let equity = bucketing_equity_seeded(state.hole_cards, &state.board, &cfg.buckets, rng);
        let bucket = equity_to_bucket(equity, cfg.buckets.num_buckets);
        let ctx = reconstruct_live(state, hand_log);
        let key = DeepKey {
            bucket,
            street: state.street,
            raises_this_street: ctx.raises_this_street,
            facing_bet: ctx.facing_bet,
            street_actions: ctx.street_actions,
            prior_raises: ctx.prior_raises,
            spr_bucket: ctx.spr_bucket,
        };

        let entry = if let Some(e) = self.regrets.get(&key) {
            self.lookup_exact.fetch_add(1, Ordering::Relaxed);
            e
        } else if let Some(e) = self.nearest_entry(&key) {
            self.lookup_nearest.fetch_add(1, Ordering::Relaxed);
            e
        } else {
            self.lookup_l4.fetch_add(1, Ordering::Relaxed);
            return level4::recommend(state, observed, l4_threshold, l4_range, l4_mc);
        };

        let strategy = entry.average_strategy();
        let legal = entry.actions();
        action_to_recommended(sample_action(&strategy, &legal, rng))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math_engine::ActionRecord;
    use crate::math_engine::level5::abstraction::BucketConfig;

    fn c(rank: u8, suit: u8) -> Card {
        Card { rank, suit }
    }

    fn dummy_deal(stack: f64) -> Deal {
        Deal {
            hole_a: [c(14, 0), c(13, 0)],
            hole_b: [c(2, 1), c(7, 2)],
            board: [c(5, 3), c(9, 0), c(11, 1), c(3, 2), c(12, 3)],
            bucket_a: [0; 4],
            bucket_b: [0; 4],
            stack,
        }
    }

    fn tiny_config() -> CFRConfig {
        CFRConfig {
            buckets: BucketConfig { num_buckets: 4, bucketing_trials: 20 },
            max_raises_per_street: 1,
        }
    }

    fn board_for(street: Street) -> Vec<Card> {
        let all = [c(5, 3), c(9, 0), c(11, 1), c(3, 2), c(12, 3)];
        all[..board_len_for(street)].to_vec()
    }

    fn st(street: Street, pot: u64, own: u64, opp: u64, to_call: u64, is_button: bool) -> MathEngineState {
        MathEngineState {
            hole_cards: [c(14, 0), c(13, 0)],
            board: board_for(street),
            street,
            pot_size: pot,
            own_stack: own,
            opponent_stack: opp,
            bet_to_call: to_call,
            is_button,
        }
    }

    fn rec(street: Street, t: ActionType, amount: u64, pot_before: u64) -> ActionRecord {
        ActionRecord { street, action_type: t, amount, pot_size_at_time: pot_before }
    }

    // ---- SPR buckets ----

    #[test]
    fn spr_bucket_boundaries() {
        assert_eq!(spr_bucket(0.5, 1.0), 0);
        assert_eq!(spr_bucket(1.0, 1.0), 1);
        assert_eq!(spr_bucket(2.9, 1.0), 1);
        assert_eq!(spr_bucket(3.0, 1.0), 2);
        assert_eq!(spr_bucket(8.0, 1.0), 3);
        assert_eq!(spr_bucket(20.0, 1.0), 4);
        assert_eq!(spr_bucket(59.0, 1.0), 4);
        assert_eq!(spr_bucket(60.0, 1.0), 5);
        assert_eq!(spr_bucket(199.0, 1.0), 5);
        assert_eq!(spr_bucket(200.0, 1.0), 6);
        assert_eq!(spr_bucket(5.0, 0.0), 6);
    }

    // ---- Game model ----

    #[test]
    fn small_blind_can_fold_preflop() {
        let deal = dummy_deal(100.0);
        let root = Node::root(100.0);
        assert!((root.to_call() - 0.5).abs() < 1e-9);
        let legal = legal_for_key(&root.key(&deal), 2);
        assert!(legal.contains(&ActionAbstraction::Fold));
        assert!(legal.contains(&ActionAbstraction::CheckCall));
        assert!(legal.contains(&ActionAbstraction::AllIn));
    }

    #[test]
    fn shove_and_call_goes_to_showdown_for_the_whole_stack() {
        let deal = dummy_deal(50.0);
        let root = Node::root(50.0);
        let StepResult::Continue(after_shove) = apply_action(&root, ActionAbstraction::AllIn, 50.0)
        else {
            panic!("a shove should continue the hand");
        };
        assert!((after_shove.invested_a - 50.0).abs() < 1e-9);
        assert_eq!(after_shove.street_actions, vec![ActionAbstraction::AllIn]);
        assert_eq!(
            legal_for_key(&after_shove.key(&deal), 2),
            vec![ActionAbstraction::Fold, ActionAbstraction::CheckCall],
            "a shove cannot be re-raised"
        );
        let StepResult::StreetClosed(closed) = apply_action(&after_shove, ActionAbstraction::CheckCall, 50.0)
        else {
            panic!("calling a shove should close the street");
        };
        assert!(next_decision_node(&closed, 50.0).is_none());
        // dummy_deal: A has A-K high, B has queen-high, so A wins the matched 50.
        assert_eq!(showdown_value_to_a(&deal, &closed), 50.0);
    }

    fn random_path(deal: &Deal, rng: &mut StdRng, max_raises: u8) -> f64 {
        let mut node = Node::root(deal.stack);
        for _ in 0..200 {
            assert!(node.invested_a <= deal.stack + 1e-6 && node.invested_b <= deal.stack + 1e-6);
            let key = node.key(deal);
            let legal = legal_for_key(&key, max_raises);
            assert_eq!(
                legal,
                legal_actions(node.facing_bet(), node.raises, max_raises, node.can_raise()),
                "key-derived legal set must match the node's own"
            );
            let action = legal[rng.gen_range(0..legal.len())];
            match apply_action(&node, action, deal.stack) {
                StepResult::Fold => return fold_value_to_a(&node, node.acting),
                StepResult::Continue(next) => node = next,
                StepResult::StreetClosed(closed) => match next_decision_node(&closed, deal.stack) {
                    Some(next) => node = next,
                    None => return showdown_value_to_a(deal, &closed),
                },
            }
        }
        panic!("hand did not terminate within 200 steps");
    }

    #[test]
    fn random_play_terminates_and_values_stay_within_the_stack() {
        for &depth in &[2.0, 3.5, 10.0, 100.0, 1000.0] {
            let deal = dummy_deal(depth);
            for seed in 0..200u64 {
                let mut rng = StdRng::seed_from_u64(seed);
                let v = random_path(&deal, &mut rng, 2);
                assert!(v.abs() <= depth + 1e-6, "value {v} exceeds stack {depth}");
            }
        }
    }

    // ---- Live-state reconstruction ----

    #[test]
    fn reconstruct_postflop_remembers_earlier_raise_and_measures_spr_at_street_start() {
        // Own is the big blind; opp (SB) raised preflop and own called.
        let log = vec![
            HandActionLogEntry { actor: Actor::Opponent, record: rec(Street::Preflop, ActionType::Raise, 250, 150) },
            HandActionLogEntry { actor: Actor::Own, record: rec(Street::Preflop, ActionType::Call, 200, 400) },
        ];
        let s = st(Street::Flop, 600, 99_700, 99_700, 0, false);
        let ctx = reconstruct_live(&s, &log);
        assert!(ctx.street_actions.is_empty());
        assert_eq!(ctx.prior_raises, 1);
        assert_eq!(ctx.raises_this_street, 0);
        assert!(!ctx.facing_bet);
        assert_eq!(ctx.spr_bucket, spr_bucket(99_700.0, 600.0));
    }

    #[test]
    fn reconstruct_classifies_a_current_street_bet_and_uses_street_start_values() {
        // Own is the SB: raised preflop (pot-sized), opp called, then opp bet half pot on the flop.
        let log = vec![
            HandActionLogEntry { actor: Actor::Own, record: rec(Street::Preflop, ActionType::Raise, 250, 150) },
            HandActionLogEntry { actor: Actor::Opponent, record: rec(Street::Preflop, ActionType::Call, 200, 400) },
            HandActionLogEntry { actor: Actor::Opponent, record: rec(Street::Flop, ActionType::Raise, 300, 600) },
        ];
        let s = st(Street::Flop, 900, 99_700, 99_400, 300, true);
        let ctx = reconstruct_live(&s, &log);
        assert_eq!(ctx.street_actions, vec![ActionAbstraction::Raise(PotFraction::Half)]);
        assert_eq!(ctx.raises_this_street, 1);
        assert_eq!(ctx.prior_raises, 1);
        assert!(ctx.facing_bet);
        // street start: pot 600, effective remaining min(99_700, 99_400 + 300)
        assert_eq!(ctx.spr_bucket, spr_bucket(99_700.0, 600.0));
    }

    #[test]
    fn reconstruct_labels_a_raise_that_empties_the_stack_as_all_in() {
        // Own is the BB; opp (SB) put in its whole remaining stack preflop.
        let log = vec![HandActionLogEntry {
            actor: Actor::Opponent,
            record: rec(Street::Preflop, ActionType::Raise, 99_950, 150),
        }];
        let s = st(Street::Preflop, 100_100, 99_900, 0, 99_900, false);
        let ctx = reconstruct_live(&s, &log);
        assert_eq!(ctx.street_actions, vec![ActionAbstraction::AllIn]);
        assert_eq!(ctx.raises_this_street, 1);
        assert!(ctx.facing_bet);
    }

    // ---- Solver ----

    fn inject_all_buckets(solver: &mut DeepSolver, spr: u8, mass_on: ActionAbstraction) {
        let legal = legal_actions(true, 0, solver.config.max_raises_per_street, true);
        for b in 0..solver.config.buckets.num_buckets {
            let key = DeepKey {
                bucket: b,
                street: Street::Preflop,
                raises_this_street: 0,
                facing_bet: true,
                street_actions: vec![],
                prior_raises: 0,
                spr_bucket: spr,
            };
            let mut e = Entry::new(&legal);
            e.strategy_sum.insert(mass_on, 1.0);
            solver.regrets.insert(key, e);
        }
    }

    fn call_recommend(solver: &DeepSolver, state: &MathEngineState) -> RecommendedAction {
        let mut rng = StdRng::seed_from_u64(5);
        solver.recommend(
            state,
            &[],
            &ObservedActions::default(),
            &mut rng,
            &level4::ThresholdConfig::default(),
            &level4::RangeConfig::default(),
            &MonteCarloConfig { trials: 200, seed: Some(1) },
        )
    }

    #[test]
    fn recommend_uses_the_exact_entry_when_present() {
        let mut solver = DeepSolver::new(tiny_config(), 1, (4.0, 50.0));
        let s = st(Street::Preflop, 150, 99_950, 99_900, 50, true);
        inject_all_buckets(&mut solver, spr_bucket(99_900.0, 150.0), ActionAbstraction::CheckCall);
        assert_eq!(call_recommend(&solver, &s), RecommendedAction::CheckOrCall);
        assert_eq!(solver.lookup_counts(), (1, 0, 0));
    }

    #[test]
    fn recommend_can_return_a_real_all_in() {
        let mut solver = DeepSolver::new(tiny_config(), 1, (4.0, 50.0));
        let s = st(Street::Preflop, 150, 99_950, 99_900, 50, true);
        inject_all_buckets(&mut solver, spr_bucket(99_900.0, 150.0), ActionAbstraction::AllIn);
        assert_eq!(call_recommend(&solver, &s), RecommendedAction::AllIn);
    }

    #[test]
    fn recommend_falls_back_to_a_nearby_bucket_then_to_l4() {
        // Only bucket 0 exists; AK suited maps to a higher bucket, so the exact lookup misses.
        let mut solver = DeepSolver::new(tiny_config(), 1, (4.0, 50.0));
        let s = st(Street::Preflop, 150, 99_950, 99_900, 50, true);
        let spr = spr_bucket(99_900.0, 150.0);
        let legal = legal_actions(true, 0, 1, true);
        let key = DeepKey {
            bucket: 0, street: Street::Preflop, raises_this_street: 0, facing_bet: true,
            street_actions: vec![], prior_raises: 0, spr_bucket: spr,
        };
        let mut e = Entry::new(&legal);
        e.strategy_sum.insert(ActionAbstraction::CheckCall, 1.0);
        solver.regrets.insert(key, e);
        assert_eq!(call_recommend(&solver, &s), RecommendedAction::CheckOrCall);
        assert_eq!(solver.lookup_counts(), (0, 1, 0));

        let empty = DeepSolver::new(tiny_config(), 1, (4.0, 50.0));
        let _ = call_recommend(&empty, &s);
        assert_eq!(empty.lookup_counts(), (0, 0, 1));
    }

    #[test]
    fn training_is_deterministic_and_visits_every_street() {
        let mut a = DeepSolver::new(tiny_config(), 42, (4.0, 100.0));
        let mut b = DeepSolver::new(tiny_config(), 42, (4.0, 100.0));
        a.train(12);
        b.train(12);
        assert_eq!(a.regrets, b.regrets);
        let streets: Vec<Street> = a.strategy_summary().iter().map(|s| s.street).collect();
        assert_eq!(streets.len(), 4, "preflop, flop, turn and river should all have info sets");
    }

    #[test]
    fn every_stored_action_set_matches_the_key_derived_one() {
        let mut solver = DeepSolver::new(tiny_config(), 7, (4.0, 100.0));
        solver.train(12);
        for (key, entry) in &solver.regrets {
            assert_eq!(entry.actions().len(), legal_for_key(key, 1).len());
            for a in legal_for_key(key, 1) {
                assert!(entry.regret_sum.contains_key(&a));
            }
        }
    }

    #[test]
    fn strategy_departs_from_uniform_on_every_street() {
        // Guards against an untrained blueprint (the failure mode that hid in
        // the old solver). 0.03 mass-weighted distance from uniform is my
        // estimate of a conservative floor, not a measured value.
        let mut solver = DeepSolver::new(tiny_config(), 22, (4.0, 100.0));
        solver.train(60);
        for s in solver.strategy_summary() {
            assert!(
                s.mass_weighted_tv_from_uniform > 0.03,
                "{:?}: essentially uniform (TV {:.4}, {} info sets, {} trained)",
                s.street, s.mass_weighted_tv_from_uniform, s.info_sets, s.trained_info_sets
            );
        }
    }
}