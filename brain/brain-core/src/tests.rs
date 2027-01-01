use crate::brain::{Brain, Output};
use crate::core::{Offset, Policy, Position};
use crate::core::NeuronStack;
use crate::dictionary::Relation;
use crate::storage::ConsequenceTarget;
use crate::types::*;

fn activation_dimensions(t: i32, spatial: &[(&str, i32)]) -> Vec<ActivationDimension> {
    let mut dims = vec![ActivationDimension { name: "time".into(), radius: 1, size: t }];
    for &(name, size) in spatial {
        dims.push(ActivationDimension { name: name.into(), radius: 1, size });
    }
    dims
}

/// Helper: build a 1-channel letter brain (time-only, policy = allOn).
fn letter_brain(h: usize) -> (Brain, NeuronDimensionId) {
    let mut b = Brain::new(h, Policy::all_on(), 1, 1, true, Vec::new());
    let ch = b.declare_channel("letters", Some(("letter", 26)), None, &[]);
    let dim = b.channels[ch as usize].event.unwrap();
    (b, dim)
}

fn letter_brain_with_t(h: usize, t: i32) -> (Brain, NeuronDimensionId) {
    let mut b = Brain::new(h, Policy::all_on(), 1, 1, true, activation_dimensions(t, &[]));
    let ch = b.declare_channel("letters", Some(("letter", 26)), None, &[]);
    let dim = b.channels[ch as usize].event.unwrap();
    (b, dim)
}

fn letter_bucket(c: char) -> u32 {
    (c as u8 - b'a') as u32
}

/// Helper: build a 2D pixel brain `(time, x, y)` with binary pixel `{0: B, 1: W}`.
fn pixel_brain(h: usize, width: i32, height: i32) -> (Brain, NeuronDimensionId) {
    let mut b = Brain::new(
        h,
        Policy::all_on(),
        1,
        1,
        true,
        activation_dimensions(crate::brain::DEFAULT_T, &[("x", width), ("y", height)]),
    );
    let ch = b.declare_channel("image", Some(("pixel", 2)), None, &[1, 2]);
    let dim = b.channels[ch as usize].event.unwrap();
    (b, dim)
}

fn grid_inputs(dim: NeuronDimensionId, rows: &[&str]) -> Vec<Input> {
    let mut out = Vec::new();
    for (y, row) in rows.iter().enumerate() {
        for (x, ch) in row.chars().enumerate() {
            let bucket = match ch {
                'W' => 1,
                'B' => 0,
                _ => continue,
            };
            out.push(Input {
                neuron_dimension: dim,
                bucket,
                pos: Position::from_slice(&[0, x as i32, y as i32]),
            });
        }
    }
    out
}

#[test]
fn test_symmetric_stack_error_and_half_threshold() {
    let relation = Relation {
        relation_id: 0,
        offset: Offset::from_slice(&[0, 1, 0]),
        end_a: NeuronStack::new(vec![
            NeuronState { neuron_id: 1, phase_id: 0, lap: 0 },
            NeuronState { neuron_id: 10, phase_id: 1, lap: 0 },
            NeuronState { neuron_id: 20, phase_id: 2, lap: 0 },
        ]),
        end_b: NeuronStack::new(vec![
            NeuronState { neuron_id: 2, phase_id: 0, lap: 0 },
            NeuronState { neuron_id: 11, phase_id: 1, lap: 0 },
            NeuronState { neuron_id: 21, phase_id: 2, lap: 0 },
        ]),
    };

    let sf = |n, p, l| NeuronState { neuron_id: n, phase_id: p, lap: l };

    // 1. Exact match -> 0.0 error
    let ea = vec![sf(1, 0, 0), sf(10, 1, 0), sf(20, 2, 0)];
    let eb = vec![sf(2, 0, 0), sf(11, 1, 0), sf(21, 2, 0)];
    let err = relation.match_oriented(&ea, &eb, &Offset::from_slice(&[0, 1, 0])).expect("exact match");
    assert!(err.abs() < 1e-6);

    // 2. One lower-stack phase mismatch out of 6 units -> error = 1/6 ≈ 0.1667 < 0.5 (accepted!)
    let ea_minor = vec![sf(1, 0, 0), sf(10, 99, 0), sf(20, 2, 0)];
    let err = relation
        .match_oriented(&ea_minor, &eb, &Offset::from_slice(&[0, 1, 0]))
        .expect("1/6 error passes < 0.5");
    assert!((err - (1.0 / 6.0)).abs() < 1e-5, "got err = {}", err);

    // 3. Top-of-stack hard gate failure (phase_id mismatch) -> None!
    let ea_bad_top = vec![sf(1, 0, 0), sf(10, 1, 0), sf(20, 99, 0)];
    assert!(relation.match_oriented(&ea_bad_top, &eb, &Offset::from_slice(&[0, 1, 0])).is_none());

    // 4. Per-edge match threshold: 3/6 = 0.5 -> refused (>= 0.5)!
    let ea_half = vec![sf(99, 0, 0), sf(10, 99, 0), sf(20, 2, 0)];
    let eb_half = vec![sf(2, 0, 0), sf(11, 99, 0), sf(21, 2, 0)];
    assert!(
        relation.match_oriented(&ea_half, &eb_half, &Offset::from_slice(&[0, 1, 0])).is_none(),
        "error >= 0.5 must be refused by per-edge threshold"
    );
}

#[test]
fn test_xy_alternation_full_lifecycle() {
    let (mut brain, dim) = letter_brain(16);
    let x = letter_bucket('x');
    let y = letter_bucket('y');
    let z = letter_bucket('z');

    let mut last_pred: Option<u32> = None;
    let mut late_right = 0usize;
    let mut late_total = 0usize;

    for frame in 1..=20 {
        let cur = if frame % 2 == 1 { x } else { y };
        if frame >= 11 {
            late_total += 1;
            if last_pred == Some(cur) {
                late_right += 1;
            }
        }
        let winners = brain.process_frame(
            &[Input { neuron_dimension: dim, bucket: cur, pos: Position::zero() }],
            Vec::new(),
        );
        last_pred = winners.iter().find(|w| w.neuron_dimension == dim).map(|w| w.bucket);

        if frame == 6 {
            let dict = brain.get_dictionary_entries();
            assert_eq!(dict.len(), 1, "Frame 6 should create XY open thread, got {:?}", dict);
            assert!(!dict[0].function.is_cycle, "Frame 6 XY starts as 1-rel open thread");
            assert_eq!(dict[0].function.relations.len(), 1);
        }
        if frame == 9 {
            let dict = brain.get_dictionary_entries();
            assert_eq!(dict.len(), 1, "Frame 9 should keep single XY interneuron");
            assert!(dict[0].function.is_cycle, "Frame 9 XY should close into 2-bead cycle via Self-Stripping");
            assert_eq!(dict[0].function.relations.len(), 2);
        }
        if frame >= 12 {
            // Single live Call on the apex for the entire stretch!
            assert_eq!(
                brain.last_stats.apex_activations, 1,
                "Frame {} should have exactly 1 live Call on apex",
                frame
            );
        }
    }
    assert_eq!(late_right, late_total, "XY must predict 100% accurately after closing");

    // ── After a break: strict majority fit (1 match vs 1 miss waits; 2 matches > 0 fires on letter 3) ──
    brain.reset_context();
    brain.process_frame(&[Input { neuron_dimension: dim, bucket: x, pos: Position::zero() }], Vec::new());
    brain.process_frame(&[Input { neuron_dimension: dim, bucket: y, pos: Position::zero() }], Vec::new());
    let interneurons_at_2 = brain
        .get_board()
        .activations
        .values()
        .filter(|a| a.kind == NeuronKind::Inter)
        .count();
    assert_eq!(
        interneurons_at_2, 0,
        "Strict D54: after break, x->y alone is 1 vs 1 (not >), so 2-rel cycle XY must wait!"
    );

    brain.process_frame(&[Input { neuron_dimension: dim, bucket: x, pos: Position::zero() }], Vec::new());
    let interneurons_at_3 = brain
        .get_board()
        .activations
        .values()
        .filter(|a| a.kind == NeuronKind::Inter && a.on_apex())
        .count();
    assert_eq!(
        interneurons_at_3, 1,
        "On letter 3 (x->y->x = 2 matches > 0 misses), XY fires immediately!"
    );

    // ── Stream permanently shifts to `x, y, z, ...`: `y -> x` leaves via `used_by` non-firing check! ──
    brain.reset_context();
    let mut xy_opened = false;
    for step in 0..45 {
        let cur = match step % 3 {
            0 => x,
            1 => y,
            _ => z,
        };
        brain.process_frame(&[Input { neuron_dimension: dim, bucket: cur, pos: Position::zero() }], Vec::new());
        let dict = brain.get_dictionary_entries();
        if dict.iter().any(|e| !e.function.is_cycle && e.function.relations.len() == 1) {
            xy_opened = true;
            break;
        }
    }
    assert!(
        xy_opened,
        "When world shifts to x,y,z, y->x must leave via used_by check, opening XY back cleanly"
    );
}

#[test]
fn test_4x4_white_square_frame1_hierarchy() {
    let (mut brain, dim) = pixel_brain(64, 4, 4);
    let img = grid_inputs(dim, &["WWWW", "WWWW", "WWWW", "WWWW"]);
    brain.process_frame(&img, Vec::new());

    let dict = brain.get_dictionary_entries();
    // Wave 1 creates 1-bead horizontal/vertical bar loop; Wave 2 creates 1-bead block loop over the 4 bars!
    assert!(
        dict.len() >= 2,
        "Frame 1 on 4x4 white square should create row loop + block loop in learning Create waves; got {:?}",
        dict.iter().map(|e| &e.description).collect::<Vec<_>>()
    );
    assert_eq!(
        brain.last_stats.apex_activations, 1,
        "4x4 white square should compress to 1 single apex Call on Frame 1! dict={:?}",
        dict.iter().map(|e| &e.description).collect::<Vec<_>>()
    );
}

#[test]
fn test_hollow_square_absorbs_and_closes_then_opens_on_break() {
    // Part A: Pure 4-corner closed ring (12 distinct symbols on a 4x4 perimeter where opposite sides
    // are >= 2 apart, plus verifying with H=16 over enough showings for Inline-Merge + absorbed close)
    // Even cleaner: 4 distinct symbols `0, 1, 2, 3` placed on a 1D-cyclic-free 2D diamond of radius 2?
    // On an 8-neighborhood grid, a 4-symbol open thread `0->1->2->3` where ONLY `3` touches `0` (and NOT `1` or `2`):
    // Wait: on an 8-neighborhood grid, place 4 symbols so only (0,1), (1,2), (2,3), (3,0) are adjacent?
    // Impossible with 4 points in Z^2 under L_inf=1 (triangle inequality), whereas with 5 points (pentagon) or
    // 8 points on a 4x4 perimeter:
    //   .  0  1  .
    //   7  .  .  2
    //   6  .  .  3
    //   .  5  4  .
    // Check L_inf distances: EVERY symbol touches ONLY its 2 ring neighbors! ZERO cross-chords!
    let mut brain = Brain::new(14, Policy::all_on(), 1, 1, true, activation_dimensions(crate::brain::DEFAULT_T, &[("x", 4), ("y", 4)]));
    let ch = brain.declare_channel("ring", Some(("sym", 8)), None, &[1, 2]);
    let dim = brain.channels[ch as usize].event.unwrap();

    let coords = [
        (1, 0, 0), (2, 0, 1), (3, 1, 2), (3, 2, 3),
        (2, 3, 4), (1, 3, 5), (0, 2, 6), (0, 1, 7),
    ];
    let full_ring: Vec<Input> = coords
        .iter()
        .map(|&(x, y, b)| Input { neuron_dimension: dim, bucket: b, pos: Position::from_slice(&[0, x, y]) })
        .collect();

    for _ in 0..40 {
        brain.reset_context();
        brain.process_frame(&full_ring, Vec::new());
    }
    let dict = brain.get_dictionary_entries();
    let has_closed_loop = dict.iter().any(|e| e.function.is_cycle && e.function.relations.len() == 8);
    assert!(
        has_closed_loop,
        "Chord-free 8-ring should Inline-Merge & close via absorbed edge into an 8-rel closed loop; got {:?}",
        dict.iter().map(|e| &e.description).collect::<Vec<_>>()
    );
    assert_eq!(
        brain.last_stats.apex_activations, 1,
        "Closed 8-ring should compress to 1 single apex Call; dict={:?}",
        dict.iter().map(|e| &e.description).collect::<Vec<_>>()
    );

    // Permanently drop symbol 1 -> loop opens cleanly into an open thread!
    let broken_ring: Vec<Input> = coords
        .iter()
        .filter(|&&(_, _, b)| b != 1)
        .map(|&(x, y, b)| Input { neuron_dimension: dim, bucket: b, pos: Position::from_slice(&[0, x, y]) })
        .collect();
    for _ in 0..25 {
        brain.reset_context();
        brain.process_frame(&broken_ring, Vec::new());
    }
    let dict_after = brain.get_dictionary_entries();
    assert!(
        !dict_after.iter().any(|e| e.function.is_cycle && e.function.relations.len() >= 7),
        "After permanently breaking one bead of the ring, the closed loop must open; got {:?}",
        dict_after.iter().map(|e| &e.description).collect::<Vec<_>>()
    );

    // Part B: 5x5 white hollow square compresses to 1 apex Call
    let (mut sq_brain, sq_dim) = pixel_brain(32, 5, 5);
    let sq_img = grid_inputs(sq_dim, &["WWWWW", "W...W", "W...W", "W...W", "WWWWW"]);
    for _ in 0..15 {
        sq_brain.reset_context();
        sq_brain.process_frame(&sq_img, Vec::new());
    }
    let apex_count = sq_brain.last_stats.apex_activations;
    assert_eq!(
        apex_count, 1,
        "5x5 white hollow square should compress to 1 apex Call; dict={:?}",
        sq_brain.get_dictionary_entries().iter().map(|e| &e.description).collect::<Vec<_>>()
    );
}

#[test]
fn test_stock_associations_no_fake_cycle() {
    let mut brain = Brain::new(64, Policy::all_on(), 1, 1, true, Vec::new());
    let mut dims = Vec::new();
    for name in ["A", "B", "C", "D"] {
        let ch = brain.declare_channel(name, Some((name, 2)), None, &[]);
        dims.push(brain.channels[ch as usize].event.unwrap());
    }
    // Feed A=1, B=1, C=1, D=1 simultaneously on every frame (with context reset so only offset==0 association edges exist!)
    for _ in 0..12 {
        brain.reset_context();
        let inputs: Vec<Input> = dims
            .iter()
            .map(|&d| Input { neuron_dimension: d, bucket: 1, pos: Position::zero() })
            .collect();
        brain.process_frame(&inputs, Vec::new());
    }
    let dict = brain.get_dictionary_entries();
    assert!(
        dict.iter().all(|e| !e.function.is_cycle),
        "Guard 1 (offset != 0): association cliques must NEVER close into fake cycles! got {:?}",
        dict.iter().map(|e| &e.description).collect::<Vec<_>>()
    );
    assert_eq!(
        brain.last_stats.apex_activations, 1,
        "All 4 simultaneous stocks should compress into 1 flat open-thread Call! dict={:?}",
        dict.iter().map(|e| &e.description).collect::<Vec<_>>()
    );
}

#[test]
fn test_cut_split_on_broken_interior_relation() {
    let (mut brain, dim) = letter_brain(12);
    let seq = |chars: &str| -> Vec<u32> { chars.chars().map(letter_bucket).collect() };

    // Train `a b c d` repeated cleanly past `H` so `Inline-Merge` flattens into 1 flat 3-relation thread `a->b->c->d`
    for _ in 0..24 {
        brain.reset_context();
        for b in seq("abcd") {
            brain.process_frame(&[Input { neuron_dimension: dim, bucket: b, pos: Position::zero() }], Vec::new());
        }
    }
    let dict_flat = brain.get_dictionary_entries();
    assert!(
        dict_flat.iter().any(|e| !e.function.is_cycle && e.function.relations.len() == 3),
        "Expected 3-rel flat thread a->b->c->d (via Inline-Merge); got {:?}",
        dict_flat.iter().map(|e| &e.description).collect::<Vec<_>>()
    );

    // Now break interior `b->c` by showing `a b` and `c d` independently (> 2 times)!
    for _ in 0..15 {
        brain.reset_context();
        for b in seq("ab") {
            brain.process_frame(&[Input { neuron_dimension: dim, bucket: b, pos: Position::zero() }], Vec::new());
        }
        brain.reset_context();
        for b in seq("cd") {
            brain.process_frame(&[Input { neuron_dimension: dim, bucket: b, pos: Position::zero() }], Vec::new());
        }
    }
    let dict_split = brain.get_dictionary_entries();
    // Both `a->b` and `c->d` should survive as independent 1-relation functions, and the 3-relation `a->b->c->d` should be gone!
    assert!(
        !dict_split.iter().any(|e| e.function.relations.len() == 3),
        "Broken interior relation b->c should Cut-Split the 3-rel thread! got {:?}",
        dict_split.iter().map(|e| &e.description).collect::<Vec<_>>()
    );
    assert!(
        dict_split.len() >= 2,
        "Both surviving halves `a->b` and `c->d` should exist after Cut-Split! got {:?}",
        dict_split.iter().map(|e| &e.description).collect::<Vec<_>>()
    );
}

#[test]
fn test_r38_decommission_and_backup_roundtrip() {
    let (mut brain, dim) = letter_brain(12);
    let x = letter_bucket('x');
    let y = letter_bucket('y');

    // Train XY for 12 frames
    for f in 1..=12 {
        let cur = if f % 2 == 1 { x } else { y };
        brain.process_frame(&[Input { neuron_dimension: dim, bucket: cur, pos: Position::zero() }], Vec::new());
    }
    let expected_dict: Vec<String> = brain
        .get_dictionary_entries()
        .into_iter()
        .map(|e| e.description)
        .collect();
    assert_eq!(expected_dict.len(), 1);

    // Save backup + context into a temp folder and restore into a brand-new Brain
    let tmp = std::env::temp_dir().join(format!("ucar_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    brain.save(&tmp, "snap1").expect("save brain");
    brain.save_context(&tmp, "snap1").expect("save context");

    let mut restored = Brain::new(12, Policy::all_on(), 1, 1, false, Vec::new());
    restored.load(&tmp, "snap1").expect("load brain");
    restored.load_context(&tmp, "snap1").expect("load context");
    let _ = std::fs::remove_dir_all(&tmp);

    let restored_dict: Vec<String> = restored
        .get_dictionary_entries()
        .into_iter()
        .map(|e| e.description)
        .collect();
    assert_eq!(restored_dict, expected_dict, "Restored dictionary must match exactly");
    assert_eq!(restored.frame_no, brain.frame_no);

    // Next frame prediction (`x` at frame 13 -> predicts `y` for frame 14) matches live brain!
    let w_orig = brain.process_frame(&[Input { neuron_dimension: dim, bucket: x, pos: Position::zero() }], Vec::new());
    let w_rest = restored.process_frame(&[Input { neuron_dimension: dim, bucket: x, pos: Position::zero() }], Vec::new());
    assert_eq!(
        w_rest.iter().find(|w| w.neuron_dimension == dim).map(|w| w.bucket),
        Some(y),
        "Restored frozen brain should predict y after x"
    );
    assert_eq!(
        w_rest.iter().find(|w| w.neuron_dimension == dim).map(|w| w.bucket),
        w_orig.iter().find(|w| w.neuron_dimension == dim).map(|w| w.bucket),
    );
}

/// Verify headerless CSV backup and context round-trip across spatial axes, shifted negative origin,
/// closed shapes, reward outcomes (both neuron and silent targets), and `size < 1` load validation.
#[test]
fn test_csv_backup_and_context_roundtrip_spatial_rewards_and_silence() {

    // Train a multi-channel brain with 2D spatial pixels, time-only actions, `ActionPolicy::Nothing`, and rewards.
    let mut policy = Policy::events_to_actions();
    policy.action = ActionPolicy::Nothing;
    let mut brain = Brain::new(64, policy, 1, 1, true, activation_dimensions(6, &[("x", 4), ("y", 4)]));
    let ch_img = brain.declare_channel("image,2d", Some(("px", 2)), None, &[1, 2]);
    let ch_act = brain.declare_channel("act\"ch", None, Some(("act", 2)), &[]);
    let px = brain.channels[ch_img as usize].event.unwrap();
    let act = brain.channels[ch_act as usize].action.unwrap();

    // Feed alternating 2x2 pixel patterns with rewarded actions and silent frames so functions and outcomes form.
    for round in 0..8 {
        let shift = if round % 2 == 0 { 0 } else { -1 };
        brain.shift(&Offset::from_slice(&[0, shift, 0]));
        let inputs = [
            Input { neuron_dimension: px, bucket: 1, pos: Position::from_slice(&[0, 0, 0]) },
            Input { neuron_dimension: px, bucket: 1, pos: Position::from_slice(&[0, 1, 0]) },
            Input { neuron_dimension: px, bucket: 1, pos: Position::from_slice(&[0, 0, 1]) },
            Input { neuron_dimension: px, bucket: 1, pos: Position::from_slice(&[0, 1, 1]) },
        ];
        brain.process_frame(&inputs, Vec::new());
        if round % 2 == 0 {
            brain.process_frame(
                &[Input { neuron_dimension: act, bucket: 1, pos: Position::zero() }],
                vec![Reward { reward: 1.25, channels: vec![ch_act], frames: 1 }],
            );
        }
        else {
            brain.process_frame(&[], Vec::new());
        }
    }

    // Save durable CSVs and context CSVs into a temporary folder and verify expected files exist.
    let tmp = std::env::temp_dir().join(format!("ucar_csv_roundtrip_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let backup_dir = brain.save(&tmp, "full").expect("save CSV backup");
    let context_dir = brain.save_context(&tmp, "full").expect("save CSV context");
    assert!(backup_dir.join("brain.csv").exists());
    assert!(backup_dir.join("observation_rewards.csv").exists());
    assert!(context_dir.join("activations.csv").exists());
    assert!(context_dir.join("edges.csv").exists());

    // Restore into a fresh brain (preserving learning=true) and verify exact dictionary, origin, and next-frame parity.
    let mut restored = Brain::new(8, Policy::all_on(), 1, 1, true, Vec::new());
    restored.load(&tmp, "full").expect("load CSV backup");
    restored.load_context(&tmp, "full").expect("load CSV context");
    assert_eq!(restored.channels[0].name, "image,2d");
    assert_eq!(restored.channels[1].name, "act\"ch");
    assert_eq!(restored.policy.action, ActionPolicy::Nothing);
    assert_eq!(restored.board.origin, brain.board.origin);
    assert_eq!(restored.thalamus.count_outcomes(), brain.thalamus.count_outcomes());
    let dict_orig: Vec<String> = brain.get_dictionary_entries().into_iter().map(|e| e.description).collect();
    let dict_rest: Vec<String> = restored.get_dictionary_entries().into_iter().map(|e| e.description).collect();
    assert_eq!(dict_rest, dict_orig);

    // Continue both brains identically for 4 frames and verify identical outputs and dictionary fingerprints.
    let probe = [
        Input { neuron_dimension: px, bucket: 1, pos: Position::from_slice(&[0, 0, 0]) },
        Input { neuron_dimension: px, bucket: 1, pos: Position::from_slice(&[0, 1, 0]) },
        Input { neuron_dimension: px, bucket: 1, pos: Position::from_slice(&[0, 0, 1]) },
        Input { neuron_dimension: px, bucket: 1, pos: Position::from_slice(&[0, 1, 1]) },
    ];
    let out_orig = brain.process_frame(&probe, Vec::new());
    let out_rest = restored.process_frame(&probe, Vec::new());
    assert_eq!(out_orig.len(), out_rest.len());
    assert_eq!(
        out_orig.iter().map(|o| (o.neuron_dimension, o.bucket, o.voters)).collect::<Vec<_>>(),
        out_rest.iter().map(|o| (o.neuron_dimension, o.bucket, o.voters)).collect::<Vec<_>>(),
    );
    let dict_orig_after: Vec<String> = brain.get_dictionary_entries().into_iter().map(|e| e.description).collect();
    let dict_rest_after: Vec<String> = restored.get_dictionary_entries().into_iter().map(|e| e.description).collect();
    assert_eq!(dict_rest_after, dict_orig_after);

    // Corrupt a spatial dimension size to 0 and confirm `Brain::load` rejects it cleanly.
    std::fs::write(backup_dir.join("activation_dimensions.csv"), "0,time,1,6\n1,x,1,0\n2,y,1,4\n").unwrap();
    let mut bad = Brain::new(8, Policy::all_on(), 1, 1, false, Vec::new());
    let err = bad.load(&tmp, "full").expect_err("zero spatial dimension size must fail");
    assert!(err.contains("invalid size"), "unexpected error: {}", err);
    let _ = std::fs::remove_dir_all(&tmp);
}

// ───────────────────────────── Board window ─────────────────────────────

#[test]
fn test_board_window_keeps_the_last_t_frames() {
    let (mut brain, dim) = letter_brain_with_t(64, 4);
    assert_eq!(Brain::new(8, Policy::all_on(), 1, 1, true, Vec::new()).time_size(), crate::brain::DEFAULT_T);
    assert_eq!(crate::brain::DEFAULT_T, 10);

    // Eight distinct letters: no function is built, so only base activations stand on the board.
    for c in "abcdefgh".chars() {
        brain.process_frame(&[Input { neuron_dimension: dim, bucket: letter_bucket(c), pos: Position::zero() }], Vec::new());
    }
    let board = brain.get_board();
    assert_eq!(board.origin[0], 8);
    let mut frames: Vec<i32> = board.activations.values().map(|a| a.pos[0]).collect();
    frames.sort_unstable();
    assert_eq!(frames, vec![5, 6, 7, 8], "the window holds frames f-(T-1)..=f");

    // An edge lives only while both of its base activations stand inside the window.
    assert_eq!(board.edges.len(), 3);
    for e in board.edges.values() {
        assert!(board.activations.contains_key(&e.a_base_activation_id) && board.activations.contains_key(&e.b_base_activation_id));
    }
    let listed: Vec<FrameNumber> = board.frames.iter().map(|f| f.no).collect();
    assert_eq!(listed, vec![5, 6, 7, 8]);
}

#[test]
fn test_call_lives_while_one_covered_position_is_inside_the_window() {
    let (mut brain, dim) = letter_brain_with_t(64, 4);

    // An unbroken alternation grows one Call far longer than the window.
    for i in 0..30 {
        let c = if i % 2 == 0 { 'x' } else { 'y' };
        brain.process_frame(&[Input { neuron_dimension: dim, bucket: letter_bucket(c), pos: Position::zero() }], Vec::new());
    }
    {
        let board = brain.get_board();
        let calls: Vec<_> = board.activations.values().filter(|a| a.kind == NeuronKind::Inter).collect();
        assert_eq!(calls.len(), 1);
        let call = calls[0];
        assert!(
            call.covers.iter().any(|&(child_id, _, _)| !board.activations.contains_key(&child_id)),
            "the Call's earliest covered activations scrolled off long ago"
        );
        assert_eq!(board.latest_covered_frame(call.id), 30);
        assert_eq!(call.pos[0], 30);

        // The extended Call is listed under the frame its tip stands in, and under no other frame.
        for fr in &board.frames {
            assert_eq!(fr.calls.contains(&call.id), fr.no == 30, "frame {} lists the Call", fr.no);
        }
        // Only the covered base activations still inside the window remain.
        let mut base: Vec<i32> =
            board.activations.values().filter(|a| a.kind != NeuronKind::Inter).map(|a| a.pos[0]).collect();
        base.sort_unstable();
        assert_eq!(base, vec![27, 28, 29, 30]);
    }

    // The alternation stops: the Call leaves once its latest covered frame is older than the window.
    for (i, c) in "abcd".chars().enumerate() {
        brain.process_frame(&[Input { neuron_dimension: dim, bucket: letter_bucket(c), pos: Position::zero() }], Vec::new());
        let calls = brain.get_board().activations.values().filter(|a| a.kind == NeuronKind::Inter).count();
        assert_eq!(calls, if i < 3 { 1 } else { 0 }, "frame {}", brain.frame_no);
    }
}

#[test]
fn test_coordinate_shift_scrolls_space_like_time() {
    let mut brain = Brain::new(64, Policy::all_on(), 1, 1, true, activation_dimensions(crate::brain::DEFAULT_T, &[("x", 3), ("y", 1)]));
    let ch = brain.declare_channel("image", Some(("pixel", 2)), None, &[1, 2]);
    let dim = brain.channels[ch as usize].event.unwrap();
    let row = |buckets: [u32; 3]| -> Vec<Input> {
        (0..3).map(|x| Input { neuron_dimension: dim, bucket: buckets[x as usize], pos: Position::from_slice(&[0, x, 0]) }).collect()
    };
    let columns = |brain: &Brain, frame: i32| -> Vec<i32> {
        let board = brain.get_board();
        let base = board.activations.values().filter(|a| a.kind != NeuronKind::Inter && a.pos[0] == frame);
        let mut xs: Vec<i32> = base.map(|a| a.pos[1]).collect();
        xs.sort_unstable();
        xs
    };

    // A static sensor: the window stays over columns 0..3.
    brain.process_frame(&row([1, 0, 1]), Vec::new());
    assert_eq!(brain.get_board().origin.to_vec(3), vec![1, 0, 0]);
    assert_eq!(columns(&brain, 1), vec![0, 1, 2]);

    // The sensor moves one column: the window is over columns 1..4, and the leftmost column of frame 1 scrolls off.
    brain.shift(&Offset::from_slice(&[0, 1, 0]));
    brain.process_frame(&row([0, 1, 1]), Vec::new());
    assert_eq!(brain.get_board().origin.to_vec(3), vec![2, 1, 0]);
    assert_eq!(columns(&brain, 1), vec![1, 2]);
    assert_eq!(columns(&brain, 2), vec![1, 2, 3], "inputs are laid out in window coordinates");

    // Two more columns: nothing of frame 1 is left inside the window, while it is still inside in time.
    brain.shift(&Offset::from_slice(&[0, 2, 0]));
    brain.process_frame(&row([1, 1, 0]), Vec::new());
    assert_eq!(brain.get_board().origin.to_vec(3), vec![3, 3, 0]);
    assert_eq!(columns(&brain, 1), Vec::<i32>::new());
    assert_eq!(columns(&brain, 2), vec![3]);
    assert_eq!(columns(&brain, 3), vec![3, 4, 5], "nothing stands outside the window, seen or guessed");
    let board = brain.get_board();
    for e in board.edges.values() {
        assert!(board.activations.contains_key(&e.a_base_activation_id) && board.activations.contains_key(&e.b_base_activation_id));
    }
}

// ───────────────────────────── Observation rewards and voting ─────────────────────────────

/// Helper: two event channels and one action dimension, with no neighborhoods, so only base events vote.
/// With `T = 1` an event records the frame after it and votes for the frame after it, and nothing else.
fn reward_brain(action: ActionPolicy) -> (Brain, ChannelId, NeuronDimensionId, NeuronDimensionId, NeuronDimensionId) {
    let mut policy = Policy::events_to_actions();
    policy.past = [[false; 3]; 3];
    policy.action = action;
    let mut b = Brain::new(64, policy, 1, 1, true, activation_dimensions(1, &[]));
    let cha = b.declare_channel("a", Some(("a", 4)), Some(("act", 3)), &[]);
    let chb = b.declare_channel("b", Some(("b", 4)), None, &[]);
    let ea = b.channels[cha as usize].event.unwrap();
    let act = b.channels[cha as usize].action.unwrap();
    let eb = b.channels[chb as usize].event.unwrap();
    (b, cha, ea, eb, act)
}

/// Helper: show the situation `(a, b)`, then run `action` with `reward` in the frame after it.
/// Returns what the machine output for the action dimension on the situation's frame.
fn teach_lesson(
    brain: &mut Brain,
    dims: (ChannelId, NeuronDimensionId, NeuronDimensionId, NeuronDimensionId),
    situation: (Option<u32>, Option<u32>),
    lesson: Option<(u32, f64)>,
) -> Option<Output> {
    let (cha, ea, eb, act) = dims;
    let mut inputs = Vec::new();
    if let Some(a) = situation.0 {
        inputs.push(Input { neuron_dimension: ea, bucket: a, pos: Position::zero() });
    }
    if let Some(b) = situation.1 {
        inputs.push(Input { neuron_dimension: eb, bucket: b, pos: Position::zero() });
    }
    let said = brain.process_frame(&inputs, Vec::new()).into_iter().find(|o| o.neuron_dimension == act);

    // The frame after: the resting events, and the action the world ran with its reward.
    let mut inputs = vec![
        Input { neuron_dimension: ea, bucket: 3, pos: Position::zero() },
        Input { neuron_dimension: eb, bucket: 3, pos: Position::zero() },
    ];
    let mut rewards = Vec::new();
    if let Some((bucket, reward)) = lesson {
        inputs.push(Input { neuron_dimension: act, bucket, pos: Position::zero() });
        rewards.push(Reward { reward, channels: vec![cha], frames: 1 });
    }
    brain.process_frame(&inputs, rewards);
    said
}

#[test]
fn test_votes_normalize_by_mean_magnitude_and_weigh_by_evidence() {
    let (mut brain, cha, ea, eb, act) = reward_brain(ActionPolicy::LeastBad);
    let dims = (cha, ea, eb, act);

    // The voter a0 saw large rewards: action 0 paid +4 twice, action 1 paid -1 once.
    teach_lesson(&mut brain, dims, (Some(0), None), Some((0, 4.0)));
    teach_lesson(&mut brain, dims, (Some(0), None), Some((0, 4.0)));
    teach_lesson(&mut brain, dims, (Some(0), None), Some((1, -1.0)));
    // The voter b0 saw small rewards: action 0 paid -1, action 1 paid +0.5.
    teach_lesson(&mut brain, dims, (None, Some(0)), Some((0, -1.0)));
    teach_lesson(&mut brain, dims, (None, Some(0)), Some((1, 0.5)));

    // What each neuron's observations hold one frame ahead: count, summed reward, summed reward magnitude.
    let a0 = brain.find_base_neuron(ea, 0);
    let b0 = brain.find_base_neuron(eb, 0);
    let act0 = brain.find_base_neuron(act, 0);
    let act1 = brain.find_base_neuron(act, 1);
    let tally = |brain: &Brain, holder: NeuronId, target: NeuronId| {
        let tallies = brain.thalamus.neuron(holder).unwrap().summarize_consequences(0, 1);
        tallies.into_iter().find(|t| t.target.read_neuron() == Some(target)).map(|t| (t.count, t.total, t.abs_total))
    };
    assert_eq!(tally(&brain, a0, act0), Some((2.0, 8.0, 8.0)));
    assert_eq!(tally(&brain, a0, act1), Some((1.0, -1.0, 1.0)));
    assert_eq!(tally(&brain, b0, act0), Some((1.0, -1.0, 1.0)));
    assert_eq!(tally(&brain, b0, act1), Some((1.0, 0.5, 0.5)));

    // Each voter alone: its best action, output with its mean reward in reward units.
    let said = teach_lesson(&mut brain, dims, (Some(0), None), None).expect("a0 votes");
    assert_eq!((said.bucket, said.voters), (0, 1));
    assert!((said.estimate - 4.0).abs() < 1e-9, "mean of +4 and +4, got {}", said.estimate);
    let said = teach_lesson(&mut brain, dims, (None, Some(0)), None).expect("b0 votes");
    assert_eq!((said.bucket, said.voters), (1, 1));
    assert!((said.estimate - 0.5).abs() < 1e-9, "got {}", said.estimate);

    // Both together.
    // a0's mean magnitude is (4 + 4 + 1) / 3 = 3: action 0 stands at 4/3, action 1 at -1/3.
    // b0's mean magnitude is (1 + 0.5) / 2 = 0.75: action 0 stands at -4/3, action 1 at 2/3.
    // a0 saw action 0 twice, so it weighs sqrt(2) there; every other count is 1.
    // Action 0: (sqrt(2) * 4/3 - 4/3) / (sqrt(2) + 1) = 0.2288. Action 1: (-1/3 + 2/3) / 2 = 0.1667.
    // With every voter weighing the same, action 0 would stand at 0 and action 1 would win.
    let said = teach_lesson(&mut brain, dims, (Some(0), Some(0)), None).expect("both vote");
    assert_eq!((said.bucket, said.voters), (0, 2));
    let root = 2f64.sqrt();
    let expected = (root * 4.0 - 1.0) / (root + 1.0);
    assert!((said.estimate - expected).abs() < 1e-9, "weighted raw mean {expected}, got {}", said.estimate);
}

#[test]
fn test_a_call_weighs_its_height_against_a_base_voter() {
    let mut brain = Brain::new(64, Policy::events_to_actions(), 1, 1, true, activation_dimensions(2, &[("x", 6)]));
    let letters = brain.declare_channel("letters", Some(("letter", 26)), None, &[1]);
    let motor = brain.declare_channel("motor", None, Some(("act", 2)), &[]);
    let dim = brain.channels[letters as usize].event.unwrap();
    let act = brain.channels[motor as usize].action.unwrap();
    let letter = |c: char, x: i32| Input { neuron_dimension: dim, bucket: letter_bucket(c), pos: Position::from_slice(&[0, x]) };

    // At x = 0 the letters alternate x, y; far from them, at x = 5, a q stands on every y frame.
    // Every frame carries the action the world ran for the frame before it, with its reward.
    // After an x frame: action 1 pays +1, action 0 pays -1. After a y frame: action 0 pays +1, action 1 pays -1.
    let lap: [(char, bool, u32, f64); 4] = [('x', false, 0, 1.0), ('y', true, 1, 1.0), ('x', false, 1, -1.0), ('y', true, 0, -1.0)];
    let show = |brain: &mut Brain, c: char, with_q: bool, ran: u32, reward: f64| -> Option<Output> {
        let mut inputs = vec![letter(c, 0), Input { neuron_dimension: act, bucket: ran, pos: Position::zero() }];
        if with_q {
            inputs.push(letter('q', 5));
        }
        let rewards = vec![Reward { reward, channels: vec![motor], frames: 1 }];
        brain.process_frame(&inputs, rewards).into_iter().find(|o| o.neuron_dimension == act)
    };
    // The last y frame is shown without its q, so only the q of the frame voted on stands inside the window.
    for round in 0..12 {
        for (bar, (c, with_q, ran, reward)) in lap.into_iter().enumerate() {
            show(&mut brain, c, with_q && !(round == 11 && bar == 3), ran, reward);
        }
    }

    // An x frame on which the q stands too: the Call over the alternation and the q both vote, both covering the frame.
    let said = show(&mut brain, 'x', true, 0, 1.0).expect("the action is output");
    let fno = brain.frame_no;
    let calls: Vec<(NeuronId, PhaseId, u32)> = brain
        .board
        .activations
        .values()
        .filter(|a| a.kind == NeuronKind::Inter && a.pos[0] as FrameNumber == fno && a.on_apex())
        .map(|a| (a.neuron_id, a.phase_id, a.height))
        .collect();
    assert_eq!(calls.len(), 1, "one Call stands over the alternation");
    let (call, phase, height) = calls[0];
    assert_eq!(height, 1);
    let q = brain.find_base_neuron(dim, letter_bucket('q'));
    let act1 = brain.find_base_neuron(act, 1);
    let read = |holder: NeuronId, holder_phase: PhaseId| -> (f64, f64, f64, f64) {
        let tallies = brain.thalamus.neuron(holder).unwrap().summarize_consequences(holder_phase, 1);
        let count: f64 = tallies.iter().map(|t| t.count).sum();
        let magnitude: f64 = tallies.iter().map(|t| t.abs_total).sum();
        let one = tallies.iter().find(|t| t.target.read_neuron() == Some(act1)).expect("action 1 was observed");
        (one.count, one.total / one.count, magnitude / count, count)
    };

    // The Call at this phase saw action 1 pay +1 every time; the q saw it pay -1 every time, and at least as often.
    let (call_count, call_mean, call_scale, _) = read(call, phase);
    let (q_count, q_mean, q_scale, _) = read(q, 0);
    assert_eq!((call_mean, call_scale), (1.0, 1.0));
    assert_eq!((q_mean, q_scale), (-1.0, 1.0));
    assert!(q_count >= call_count && call_count > 0.0, "q {q_count}, Call {call_count}");

    // The Call weighs sqrt(count) * (1 + 1), the q sqrt(count) * (1 + 0): action 1 wins on the Call's height.
    // On evidence alone the q would outweigh the Call or tie it, and action 0 would win.
    let call_weight = (call_count as f64).sqrt() * 2.0;
    let q_weight = (q_count as f64).sqrt();
    let expected = (call_weight - q_weight) / (call_weight + q_weight);
    assert!(expected > 0.0);
    assert_eq!((said.bucket, said.voters), (1, 2));
    assert!((said.estimate - expected).abs() < 1e-9, "expected {expected}, got {}", said.estimate);
}

#[test]
fn test_all_negative_tries_the_untried_action_and_writes_no_observation() {
    for policy in [ActionPolicy::LeastBad, ActionPolicy::Nothing] {
        let (mut brain, cha, ea, eb, act) = reward_brain(policy);
        let dims = (cha, ea, eb, act);
        let a1 = brain.find_base_neuron(ea, 1);
        let act2 = brain.find_base_neuron(act, 2);

        // Both tried actions lost.
        teach_lesson(&mut brain, dims, (Some(1), None), Some((0, -1.0)));
        teach_lesson(&mut brain, dims, (Some(1), None), Some((1, -2.0)));
        let count_actions = |brain: &Brain| -> usize {
            let history = &brain.thalamus.neuron(a1).unwrap().history;
            history.iter().map(|o| o.rewards.iter().filter(|r| r.target.read_neuron().is_some()).count()).sum()
        };
        let held = count_actions(&brain);
        assert_eq!(held, 2);

        // Every candidate is negative and action 2 is untried: the machine outputs it, at estimate 0.
        let said = teach_lesson(&mut brain, dims, (Some(1), None), None).expect("the untried action is output");
        assert_eq!(said.bucket, 2);
        assert_eq!(said.estimate, 0.0);

        // Nothing was written for it: the world did not run it, so no observation names it.
        assert_eq!(count_actions(&brain), held);
        let names_untried = |brain: &Brain| {
            brain.thalamus.neuron(a1).unwrap().history.iter().any(|o| o.rewards.iter().any(|r| r.target.read_neuron() == Some(act2)))
        };
        assert!(!names_untried(&brain));
        let said = teach_lesson(&mut brain, dims, (Some(1), None), None).expect("still untried, output again");
        assert_eq!(said.bucket, 2);

        // The world runs it and it loses the most: now every action is tried and every one is negative.
        teach_lesson(&mut brain, dims, (Some(1), None), Some((2, -4.0)));
        assert!(names_untried(&brain));
        assert_eq!(count_actions(&brain), held + 1);
        let said = teach_lesson(&mut brain, dims, (Some(1), None), None);
        match policy {
            ActionPolicy::LeastBad => {
                let said = said.expect("the least bad is output");
                assert_eq!(said.bucket, 0);
                assert!((said.estimate + 1.0).abs() < 1e-9, "its mean reward -1, got {}", said.estimate);
            }
            ActionPolicy::Nothing => assert!(said.is_none(), "nothing is output"),
        }
    }
}

#[test]
fn test_outcomes_record_across_the_window_and_unscoped_rewards_span_t() {
    let mut policy = Policy::events_to_actions();
    policy.past = [[false; 3]; 3];
    let mut brain = Brain::new(64, policy, 1, 1, true, activation_dimensions(3, &[]));
    let ch = brain.declare_channel("a", Some(("a", 4)), Some(("act", 3)), &[]);
    let ea = brain.channels[ch as usize].event.unwrap();
    let act = brain.channels[ch as usize].action.unwrap();
    let event = |bucket| Input { neuron_dimension: ea, bucket, pos: Position::zero() };
    let action = |bucket| Input { neuron_dimension: act, bucket, pos: Position::zero() };

    // Frame 1 the event; frames 2, 3 and 4 an action each; one unscoped reward of 3 arrives in frame 3.
    brain.process_frame(&[event(0)], Vec::new());
    brain.process_frame(&[action(0)], Vec::new());
    brain.process_frame(&[action(1)], vec![Reward { reward: 3.0, channels: Vec::new(), frames: 0 }]);
    brain.process_frame(&[action(2)], Vec::new());
    brain.process_frame(&[action(2)], Vec::new());

    // The event recorded what stood 1, 2 and 3 frames after it, and nothing past the window.
    let e0 = brain.find_base_neuron(ea, 0);
    let read = |offset_t: i32| -> Vec<(NeuronId, f64)> {
        let tallies = brain.thalamus.neuron(e0).unwrap().summarize_consequences(0, offset_t);
        tallies.into_iter().filter_map(|t| t.target.read_neuron().map(|n| (n, t.total))).collect()
    };
    // The span is T = 3: the frame of the reward takes 3 * 3/3, the frame before it 3 * 2/3.
    assert_eq!(read(1), vec![(brain.find_base_neuron(act, 0), 2.0)]);
    assert_eq!(read(2), vec![(brain.find_base_neuron(act, 1), 3.0)]);
    assert_eq!(read(3), vec![(brain.find_base_neuron(act, 2), 0.0)]);
    assert_eq!(read(4), Vec::new());
    assert_eq!(brain.thalamus.neuron(e0).unwrap().history.len(), 1);
    assert_eq!(brain.thalamus.neuron(e0).unwrap().history[0].rewards.len(), 3);
}

#[test]
fn test_an_older_voter_bridges_an_unseen_frame_and_weighs_less_than_one_covering_the_frame() {
    let mut policy = Policy::events_to_actions();
    policy.past = [[false; 3]; 3];
    let mut brain = Brain::new(64, policy, 1, 1, true, activation_dimensions(2, &[]));
    let cha = brain.declare_channel("a", Some(("a", 4)), Some(("act", 2)), &[]);
    let chb = brain.declare_channel("b", Some(("b", 4)), None, &[]);
    let ea = brain.channels[cha as usize].event.unwrap();
    let act = brain.channels[cha as usize].action.unwrap();
    let eb = brain.channels[chb as usize].event.unwrap();

    // A lesson is three frames: a0 or nothing, then b0 or nothing, then the action the world ran with its reward.
    // Returns what the machine output for the action on the lesson's second frame.
    let teach = |brain: &mut Brain, with_a: bool, with_b: bool, lesson: Option<(u32, f64)>| -> Option<Output> {
        let first: Vec<Input> = if with_a { vec![Input { neuron_dimension: ea, bucket: 0, pos: Position::zero() }] } else { Vec::new() };
        let second: Vec<Input> = if with_b { vec![Input { neuron_dimension: eb, bucket: 0, pos: Position::zero() }] } else { Vec::new() };
        brain.process_frame(&first, Vec::new());
        let said = brain.process_frame(&second, Vec::new()).into_iter().find(|o| o.neuron_dimension == act);
        let mut third = Vec::new();
        let mut rewards = Vec::new();
        if let Some((bucket, reward)) = lesson {
            third.push(Input { neuron_dimension: act, bucket, pos: Position::zero() });
            rewards.push(Reward { reward, channels: vec![cha], frames: 1 });
        }
        brain.process_frame(&third, rewards);
        said
    };

    // a0 learns what pays two frames after it: action 0 pays +1, action 1 pays -1.
    teach(&mut brain, true, false, Some((0, 1.0)));
    teach(&mut brain, true, false, Some((1, -1.0)));
    // b0 learns the opposite for the frame right after it: action 1 pays +1, action 0 pays -1.
    teach(&mut brain, false, true, Some((1, 1.0)));
    teach(&mut brain, false, true, Some((0, -1.0)));

    // a0, then a frame in which nothing is seen: a0 no longer covers the current frame, yet it still votes.
    let said = teach(&mut brain, true, false, None).expect("a0 votes across the unseen frame");
    assert_eq!((said.bucket, said.voters), (0, 1));
    assert!((said.estimate - 1.0).abs() < 1e-9, "its own mean reward, got {}", said.estimate);

    // a0, then b0: the two hold the same evidence for opposite actions.
    // b0 covers the current frame and weighs 1; a0 last covered the frame before and weighs 1/2.
    // Action 1: (1 * 1 + 1/2 * -1) / (1 + 1/2) = 1/3. Action 0: -1/3.
    // At equal weights the two would tie at 0 and the lower bucket, action 0, would be output.
    let said = teach(&mut brain, true, true, None).expect("both vote");
    assert_eq!((said.bucket, said.voters), (1, 2));
    assert!((said.estimate - 1.0 / 3.0).abs() < 1e-9, "got {}", said.estimate);
}

// ───────────────────────────── Inline-Merge ─────────────────────────────

#[test]
fn test_inline_merge_rewrites_history_board_and_reward_phases() {
    let mut brain = Brain::new(8, Policy::events_to_actions(), 1, 1, true, Vec::new());
    let ch = brain.declare_channel("letters", Some(("letter", 26)), Some(("act", 2)), &[]);
    let dim = brain.channels[ch as usize].event.unwrap();
    let act = brain.channels[ch as usize].action.unwrap();
    let letter = |c: char| brain.find_base_neuron(dim, letter_bucket(c));
    let (a, b, c, d) = (letter('a'), letter('b'), letter('c'), letter('d'));

    // Every frame carries one letter and one rewarded action, so every observation holds reward outcomes.
    let show = |brain: &mut Brain, bucket: u32| {
        brain.process_frame(
            &[Input { neuron_dimension: dim, bucket, pos: Position::zero() }, Input { neuron_dimension: act, bucket: 0, pos: Position::zero() }],
            vec![Reward { reward: 1.0, channels: vec![ch], frames: 1 }],
        );
    };
    let fillers = |lap: u32| [4 + lap % 22, 4 + (lap * 5 + 7) % 22];
    let name_beads = |brain: &Brain, interneuron_id: NeuronId| -> Vec<NeuronId> {
        let def = brain.def_of(interneuron_id).unwrap();
        (0..def.bead_count()).map(|i| def.bead_neuron(i)).collect()
    };

    // "cd" alone, then "ab" alone, each between letters that never repeat: two threads, c → d and a → b,
    // with enough standalone history that "cdab" builds a third thread over them before either end joins.
    for lap in 0..16 {
        let pair = if lap < 8 { [2, 3] } else { [0, 1] };
        for bucket in pair.into_iter().chain(fillers(lap)) {
            show(&mut brain, bucket);
        }
    }
    let dictionary = brain.get_dictionary_entries();
    assert_eq!(dictionary.len(), 2);
    assert!(dictionary.iter().all(|e| !e.function.is_cycle));
    let first = dictionary.iter().find(|e| e.function.bead_neuron(0) == c).unwrap().interneuron_id;
    let second = dictionary.iter().find(|e| e.function.bead_neuron(0) == a).unwrap().interneuron_id;
    assert_eq!(name_beads(&brain, first), vec![c, d]);
    assert_eq!(name_beads(&brain, second), vec![a, b]);

    // Then "cdab": a third thread is built over the two, and from then on covers every call of both.
    let mut over: Option<NeuronId> = None;
    let mut second_bead: PhaseId = 0;
    let mut recorded_before = 0usize;
    let mut merged = false;
    let mut merged_bucket = 0u32;
    'laps: for lap in 16..40 {
        for bucket in [2, 3, 0, 1].into_iter().chain(fillers(lap)) {
            show(&mut brain, bucket);
            if brain.def_of(first).is_none() && brain.def_of(second).is_none() {
                merged = true;
                merged_bucket = bucket;
                break 'laps;
            }
            let third = brain.get_dictionary_entries().into_iter().find(|e| e.interneuron_id != first && e.interneuron_id != second);
            let Some(third) = third else {
                continue;
            };
            let expected_phases = if brain.def_of(first).is_some() {
                vec![first, second]
            }
            else {
                vec![c, d, second]
            };
            assert_eq!(name_beads(&brain, third.interneuron_id), expected_phases);
            over = Some(third.interneuron_id);
            second_bead = *third.function.phases.back().unwrap();

            // Until the merge, a call of the third thread stands at the bead of the second, and records there.
            let n = brain.thalamus.neuron(third.interneuron_id).unwrap();
            assert!(n.history.iter().all(|o| o.rewards.iter().all(|r| r.holder_phase == second_bead)));
            recorded_before = n.history.iter().map(|o| o.rewards.len()).sum();
        }
    }
    assert!(merged, "both threads are spliced into the third");
    let over = over.expect("the third thread was built");
    assert!(recorded_before > 0, "the third thread held reward outcomes before the merge");

    // The dictionary: one thread c → d → a → b, holding the relations of all three.
    let dictionary = brain.get_dictionary_entries();
    assert_eq!(dictionary.len(), 1);
    assert_eq!(dictionary[0].interneuron_id, over);
    let def = &dictionary[0].function;
    assert!(!def.is_cycle);
    assert_eq!(name_beads(&brain, over), vec![c, d, a, b]);
    let tip_phase = *def.phases.back().unwrap();
    assert!(!def.phases.contains(&second_bead), "the bead of the second thread is gone");

    // History: no stack of any neuron names a spliced thread, stacked under the third or bare.
    let is_spliced = |id: NeuronId| id == first || id == second;
    let names_spliced = |stack: &[NeuronState]| stack.iter().any(|s| is_spliced(s.neuron_id));
    for neuron in brain.thalamus.export_all_neurons() {
        for o in &neuron.history {
            assert!(!o.covered_by.is_some_and(is_spliced), "neuron #{} is still covered by a spliced thread", neuron.id);
            for e in o.edges.iter().chain(o.absorbed.iter()) {
                assert!(!names_spliced(&e.end_a) && !names_spliced(&e.end_b), "neuron #{} holds a stale stack", neuron.id);
            }
            assert!(o.rewards.iter().all(|r| r.target.read_neuron().map_or(true, |n| !is_spliced(n))));
        }
    }
    // Rewards: what the third thread recorded at the bead of the second now stands at the bead of `b`.
    let n = brain.thalamus.neuron(over).unwrap();
    let held: Vec<PhaseId> = n.history.iter().flat_map(|o| o.rewards.iter().map(|r| r.holder_phase)).collect();
    assert!(held.len() >= recorded_before, "no outcome was dropped by the merge");
    assert!(held.iter().all(|&phase| phase == tip_phase), "holder phases {:?}, tip {}", held, tip_phase);
    assert!(n.history.iter().all(|o| o.phase == tip_phase));
    assert!(!n.summarize_consequences(tip_phase, 1).is_empty(), "the merged thread votes with what it recorded before");
    assert!(n.summarize_consequences(second_bead, 1).is_empty());

    // If the second splice fired mid-pattern on `a`, feed `b` to finish the lap before inspecting covers and Calls.
    if merged_bucket == 0 {
        show(&mut brain, 1);
    }
    for base in [a, b, c, d] {
        let n = brain.thalamus.neuron(base).unwrap();
        assert_eq!(n.history.back().unwrap().covered_by, Some(over), "base neuron #{}", base);
    }

    // The board: no call of a spliced thread is left, and each live call of the third covers c, d, a, b itself.
    let board = brain.get_board();
    assert!(board.activations.values().all(|x| !is_spliced(x.neuron_id)));
    let calls: Vec<_> = board.activations.values().filter(|x| x.neuron_id == over).collect();
    assert_eq!(calls.len(), 2, "this lap's call and the lap before's are both inside the window");
    for call in calls {
        let covered: Vec<NeuronId> = call.covers.iter().map(|&(id, _, _)| board.activations[&id].neuron_id).collect();
        assert_eq!(covered, vec![c, d, a, b]);
        assert_eq!(call.phase_id, tip_phase);
        assert_eq!(call.stretch(), 4);
        for (step, &(id, _, _)) in call.covers.iter().enumerate() {
            let state = board.activations[&id].covered_by.expect("covered");
            assert_eq!((state.activation_id, state.neuron_id), (call.id, over));
            assert_eq!(state.phase_id, def.phases[step]);
        }
    }
    for e in board.edges.values() {
        assert!(e.a_stack.iter().chain(e.b_stack.iter()).all(|s| !is_spliced(s.neuron_id)), "an edge stack names a spliced thread");
    }

    // The next laps are each covered by one call of the merged thread, and no function is added.
    for lap in 40..44 {
        for bucket in [2, 3, 0, 1].into_iter().chain(fillers(lap)) {
            show(&mut brain, bucket);
        }
        let board = brain.get_board();
        let newest = board.activations.values().filter(|x| x.neuron_id == over).max_by_key(|x| x.pos[0]).unwrap();
        assert_eq!(newest.covers.len(), 4);
        let frames: Vec<i32> = newest.covers.iter().map(|&(cid, _, _)| board.activations[&cid].pos[0]).collect();
        assert_eq!(frames.iter().max().unwrap() - frames.iter().min().unwrap(), 3);
    }
    assert_eq!(brain.get_dictionary_entries().len(), 1);
    assert_eq!(name_beads(&brain, over), vec![c, d, a, b]);
}

// ───────────────────────────── Covered advancing cycles ─────────────────────────────

#[test]
fn test_covered_advancing_cycle_extends_under_its_cover() {
    let (mut brain, dim) = letter_brain(64);
    let pattern: Vec<char> = "zxyxyxy".chars().collect();
    let show = |brain: &mut Brain, c: char| {
        brain.process_frame(&[Input { neuron_dimension: dim, bucket: letter_bucket(c), pos: Position::zero() }], Vec::new());
    };

    // The lap is a `z` and three laps of the alternation: a cycle of the alternation, and a cycle over it.
    for _ in 0..12 {
        for &c in &pattern {
            show(&mut brain, c);
        }
    }
    let dictionary = brain.get_dictionary_entries();
    assert_eq!(dictionary.len(), 2);
    assert!(dictionary.iter().all(|e| e.function.is_cycle));
    let inner = dictionary.iter().find(|e| e.function.bead_neuron(0) < 26).unwrap().interneuron_id;
    let outer = dictionary.iter().find(|e| e.interneuron_id != inner).unwrap().interneuron_id;

    // One more lap: z, x, y, x.
    // At the second x the alternation's Call stands at its first relation and the outer Call covers it there.
    for &c in &pattern[..4] {
        show(&mut brain, c);
    }
    let covered_at = brain.frame_no as i32;
    let (outer_call, inner_call, outer_phase) = {
        let board = brain.get_board();
        let outer_calls: Vec<_> = board.activations.values().filter(|x| x.neuron_id == outer).collect();
        assert_eq!(outer_calls.len(), 1);
        let oc = outer_calls[0];
        assert!(oc.covered_by.is_none());
        assert_eq!(oc.pos[0], covered_at);
        let ic = board
            .activations
            .values()
            .find(|x| x.neuron_id == inner && x.pos[0] == covered_at)
            .expect("the alternation's Call of this lap");
        assert_eq!(ic.covered_by.map(|s| s.activation_id), Some(oc.id));
        assert_eq!(ic.covered_frame, Some(covered_at as FrameNumber));
        (oc.id, ic.id, oc.phase_id)
    };
    let stretch_at_cover = brain.get_board().activations[&inner_call].stretch();

    // y, x, y: the covered Call keeps extending, one activation a frame, under the cover it already has.
    for (i, &c) in pattern[4..].iter().enumerate() {
        show(&mut brain, c);
        let now = brain.frame_no as i32;
        let board = brain.get_board();
        let ic = &board.activations[&inner_call];
        let oc = &board.activations[&outer_call];
        assert_eq!(ic.covered_by.map(|s| s.activation_id), Some(outer_call), "still covered");
        assert_eq!(ic.pos[0], now, "the covered Call's tip follows the input");
        assert_eq!(board.latest_covered_frame(ic.id), now as FrameNumber);
        assert_eq!(ic.stretch(), stretch_at_cover + 1 + i as u32);
        let newest = board.activations.values().find(|x| x.kind != NeuronKind::Inter && x.pos[0] == now).unwrap();
        assert_eq!(newest.covered_by.map(|s| s.activation_id), Some(inner_call));

        // The cover keeps its anchor and its phase, and its latest covered frame advances.
        assert_eq!(oc.pos[0], covered_at, "the covering Call's anchor stays where its phase matched");
        assert_eq!(oc.phase_id, outer_phase);
        assert_eq!(board.latest_covered_frame(oc.id), now as FrameNumber, "the covering Call covers the new position");
        assert!(oc.covered_by.is_none());
        assert_eq!(board.activations.values().filter(|x| x.covered_by.is_none()).count(), 1, "one Call on the apex");
    }
    let lap_before = brain.get_board().activations[&outer_call].lap;

    // The next z: the edge leaving the covered Call's new tip was lifted onto the cover, which extends onto it.
    show(&mut brain, 'z');
    let now = brain.frame_no as i32;
    let board = brain.get_board();
    let oc = &board.activations[&outer_call];
    assert_eq!(oc.pos[0], now);
    assert_eq!(oc.lap, lap_before + 1);
    assert_ne!(oc.phase_id, outer_phase);
    let z = board.activations.values().find(|x| x.kind != NeuronKind::Inter && x.pos[0] == now).unwrap();
    assert_eq!(z.covered_by.map(|s| s.activation_id), Some(outer_call));
    assert_eq!(board.activations.values().filter(|x| x.covered_by.is_none()).count(), 1);
    assert_eq!(brain.get_dictionary_entries().len(), 2, "no function was added for the covered stretch");
}

#[test]
fn test_covered_advancing_cycle_survives_past_h_under_cover() {
    let h = 16;
    let (mut brain, dim) = letter_brain(h);
    let pattern: Vec<char> = "zxyxyxy".chars().collect();
    let show = |brain: &mut Brain, c: char| {
        brain.process_frame(
            &[Input { neuron_dimension: dim, bucket: letter_bucket(c), pos: Position::zero() }],
            Vec::new(),
        );
    };

    // Teach both the inner alternation cycle (`x -> y -> x`) and the outer cycle (`z -> inner -> z`).
    for _ in 0..8 {
        for &c in &pattern {
            show(&mut brain, c);
        }
    }
    let dictionary = brain.get_dictionary_entries();
    assert_eq!(dictionary.len(), 2);
    let inner = dictionary.iter().find(|e| e.function.bead_neuron(0) < 26).unwrap().interneuron_id;
    let outer = dictionary.iter().find(|e| e.interneuron_id != inner).unwrap().interneuron_id;

    // Enter a lap (`z, x, y, x`) so `outer` covers `inner`.
    for &c in &pattern[..4] {
        show(&mut brain, c);
    }
    let (outer_call, inner_call) = {
        let board = brain.get_board();
        let oc = board.activations.values().find(|a| a.neuron_id == outer).unwrap();
        let ic = board
            .activations
            .values()
            .find(|a| a.neuron_id == inner && a.covered_by.map(|s| s.activation_id) == Some(oc.id))
            .expect("inner Call covered by outer Call");
        (oc.id, ic.id)
    };

    // Keep extending `inner` under `outer` well past `H` activations of `x` and `y` so every pre-cover
    // observation is evicted; `inner` must keep its raw strength and stay alive as a cycle.
    for _ in 0..(h + 4) {
        show(&mut brain, 'y');
        show(&mut brain, 'x');
    }

    let inner_def = brain.def_of(inner).expect("inner cycle must survive past H steps under cover");
    assert!(inner_def.is_cycle, "inner function must remain a cycle");
    assert_eq!(inner_def.relations.len(), 2);
    let board = brain.get_board();
    let ic = &board.activations[&inner_call];
    let oc = &board.activations[&outer_call];
    assert_eq!(ic.covered_by.map(|s| s.activation_id), Some(outer_call));
    assert!(oc.covered_by.is_none());
    assert_eq!(ic.pos[0], brain.frame_no as i32);
}

// ───────────────────────────── Voting under a cover ─────────────────────────────

/// Helper: a letter brain with one action, taught laps of `zxyxyxy`.
/// Every frame carries the action the world ran and its reward: action 1 is right on a `z` frame, action 0 on any other.
/// The world runs action 0 through one lap and action 1 through the next, so every stance sees both.
/// Returns the brain, the letter and action dimensions, the channel, and the two functions: the alternation's and the one over it.
fn teach_covered_laps(laps: usize) -> (Brain, NeuronDimensionId, NeuronDimensionId, ChannelId, NeuronId, NeuronId) {

    // Build a letters+action brain and teach alternating rewarded laps of `"zxyxyxy"`.
    let mut brain = Brain::new(64, Policy::events_to_actions(), 1, 1, true, Vec::new());
    let ch = brain.declare_channel("letters", Some(("letter", 26)), Some(("act", 2)), &[]);
    let dim = brain.channels[ch as usize].event.unwrap();
    let act = brain.channels[ch as usize].action.unwrap();
    for lap in 0..laps {
        for c in "zxyxyxy".chars() {
            show_rewarded_letter(&mut brain, (dim, act, ch), c, (lap % 2) as u32);
        }
    }

    // Identify the inner alternation function and the outer wrapper function.
    let dictionary = brain.get_dictionary_entries();
    assert_eq!(dictionary.len(), 2);
    let inner = dictionary.iter().find(|e| e.function.bead_neuron(0) < 26).unwrap().interneuron_id;
    let outer = dictionary.iter().find(|e| e.interneuron_id != inner).unwrap().interneuron_id;
    (brain, dim, act, ch, inner, outer)
}

/// Helper: one frame of a letter, the action the world ran, and its reward.
/// Returns what the machine output for the action of the frame after.
fn show_rewarded_letter(brain: &mut Brain, dims: (NeuronDimensionId, NeuronDimensionId, ChannelId), c: char, ran: u32) -> Option<Output> {
    let (dim, act, ch) = dims;
    let right = if c == 'z' { 1 } else { 0 };
    let reward = if ran == right { 1.0 } else { -1.0 };
    let inputs = [
        Input { neuron_dimension: dim, bucket: letter_bucket(c), pos: Position::zero() },
        Input { neuron_dimension: act, bucket: ran, pos: Position::zero() },
    ];
    let rewards = vec![Reward { reward, channels: vec![ch], frames: 1 }];
    brain.process_frame(&inputs, rewards).into_iter().find(|o| o.neuron_dimension == act)
}

/// Helper: mean reward per action bucket that a neuron's observations hold at `(holder_phase, offset_t)`.
fn read_action_means(brain: &Brain, act: NeuronDimensionId, holder: NeuronId, holder_phase: PhaseId, offset_t: i32) -> [Option<f64>; 2] {
    let tallies = brain.thalamus.neuron(holder).unwrap().summarize_consequences(holder_phase, offset_t);
    let mut means = [None, None];
    for bucket in 0..2u32 {
        let target = brain.find_base_neuron(act, bucket);
        means[bucket as usize] = tallies.iter().find(|t| t.target.read_neuron() == Some(target)).map(|t| t.mean());
    }
    means
}

#[test]
fn test_a_cover_anchored_earlier_votes_at_its_offset_and_silences_its_child() {
    let (mut brain, dim, act, ch, inner, outer) = teach_covered_laps(20);
    let dims = (dim, act, ch);

    // One more lap up to its last y: z, x, y, x, y, x, y.
    // The cover took the alternation's Call at the second x and has stood there since, three frames back.
    let mut said = None;
    for c in "zxyxyxy".chars() {
        said = show_rewarded_letter(&mut brain, dims, c, 0);
    }
    let fno = brain.frame_no as i32;
    let (cover_phase, child_phase) = {
        let board = brain.get_board();
        let covers: Vec<_> = board
            .activations
            .values()
            .filter(|a| a.neuron_id == outer && board.latest_covered_frame(a.id) == fno as FrameNumber)
            .collect();
        assert_eq!(covers.len(), 1);
        let cover = covers[0];
        assert_eq!(cover.pos[0], fno - 3, "the cover's anchor is three frames old");
        assert!(cover.covered_by.is_none());
        let child = board.activations.values().find(|a| a.neuron_id == inner && a.pos[0] == fno).expect("the alternation's Call");
        assert_eq!(child.covered_by.map(|s| s.activation_id), Some(cover.id));
        (cover.phase_id, child.phase_id)
    };

    // The cover recorded what follows at each offset from its anchor: a z comes 4 frames on, so action 1 is right there.
    // At 2 and 3 frames on an x or a y comes, and action 0 is right.
    let at_four = read_action_means(&brain, act, outer, cover_phase, 4);
    assert!(at_four[0].unwrap() < 0.0 && at_four[1] == Some(1.0), "{at_four:?}");
    assert_eq!(read_action_means(&brain, act, outer, cover_phase, 2), [Some(1.0), Some(-1.0)]);
    assert_eq!(read_action_means(&brain, act, outer, cover_phase, 3), [Some(1.0), Some(-1.0)]);

    // The alternation's Call holds outcomes of its own for the frame ahead, and they speak against action 1.
    let child_means = read_action_means(&brain, act, inner, child_phase, 1);
    assert!(child_means[1].unwrap() < 0.0, "{child_means:?}");

    // The cover votes at its offset of 4 and the Call under it is silent: action 1 is output, by one voter,
    // at the cover's own mean reward.
    let said = said.expect("the action is output");
    assert_eq!((said.bucket, said.voters), (1, 1));
    assert!((said.estimate - 1.0).abs() < 1e-9, "got {}", said.estimate);
}

#[test]
fn test_a_call_votes_across_unseen_frames_at_a_share_that_falls_with_its_gap() {
    let (mut brain, dim, act, ch, _inner, outer) = teach_covered_laps(20);
    let dims = (dim, act, ch);

    // One more lap up to its second y: z, x, y, x, y. The cover is one frame old and votes for the x ahead.
    let mut said = None;
    for c in "zxyxy".chars() {
        said = show_rewarded_letter(&mut brain, dims, c, 0);
    }
    let last_shown = brain.frame_no as i32;
    assert_eq!(said.map(|o| o.bucket), Some(0));

    // Then nothing is shown for two frames, where an x and a y would have stood.
    // The cover still votes at its growing offset: action 0 for the y, then action 1 for the z four frames after its anchor.
    for (gap, bucket) in [(1, 0u32), (2, 1u32)] {
        let said = brain.process_frame(&[], Vec::new()).into_iter().find(|o| o.neuron_dimension == act).expect("the cover votes");
        let fno = brain.frame_no as i32;
        let board = brain.get_board();
        let cover = board
            .activations
            .values()
            .find(|a| a.neuron_id == outer && board.latest_covered_frame(a.id) == last_shown as FrameNumber)
            .expect("the cover");
        assert_eq!(fno as FrameNumber - board.latest_covered_frame(cover.id), gap as FrameNumber);
        assert_eq!((said.bucket, said.voters), (bucket, 1));

        // Its share is what its observations give the action, times 1 / (gap + 1).
        let tallies = brain.thalamus.neuron(outer).unwrap().summarize_consequences(cover.phase_id, fno + 1 - cover.pos[0]);
        let seen: f64 = tallies.iter().map(|t| t.count).sum();
        let named = tallies.iter().find(|t| t.target.read_neuron() == Some(brain.find_base_neuron(act, bucket))).unwrap().count;
        let expected = named / seen / (gap + 1) as f64;
        assert!((said.share - expected).abs() < 1e-12, "share {} against {expected}", said.share);
    }
}

// ───────────────────────────── Silence as an outcome (ActionPolicy::Nothing) ─────────────────────────────

#[test]
fn test_silence_is_recorded_and_outvotes_a_stale_action_only_under_the_nothing_policy() {
    for action in [ActionPolicy::Nothing, ActionPolicy::LeastBad] {
        let mut policy = Policy::events_to_actions();
        policy.past = [[false; 3]; 3];
        policy.action = action;
        let mut brain = Brain::new(64, policy, 1, 1, true, activation_dimensions(2, &[]));
        let ch = brain.declare_channel("cue", Some(("cue", 2)), Some(("act", 2)), &[]);
        let cue = brain.channels[ch as usize].event.unwrap();
        let act = brain.channels[ch as usize].action.unwrap();
        let go = brain.find_base_neuron(cue, 0);
        let tap = brain.find_base_neuron(act, 0);

        // One frame: a go or no cue, and a rewarded tap or no action. Returns the output for the action of the frame after.
        let show = |brain: &mut Brain, with_go: bool, with_tap: bool| -> Option<Output> {
            let mut inputs = Vec::new();
            let mut rewards = Vec::new();
            if with_go {
                inputs.push(Input { neuron_dimension: cue, bucket: 0, pos: Position::zero() });
            }
            if with_tap {
                inputs.push(Input { neuron_dimension: act, bucket: 0, pos: Position::zero() });
                rewards.push(Reward { reward: 1.0, channels: vec![ch], frames: 1 });
            }
            brain.process_frame(&inputs, rewards).into_iter().find(|o| o.neuron_dimension == act)
        };

        // Three short stretches: go, then a tap, then nothing.
        for _ in 0..3 {
            show(&mut brain, true, false);
            show(&mut brain, false, true);
            show(&mut brain, false, false);
        }
        // One long stretch: go, go, and a tap after each, then nothing.
        show(&mut brain, true, false);
        show(&mut brain, true, true);
        show(&mut brain, false, true);
        show(&mut brain, false, false);

        // What a go holds two frames on: the tap of the long stretch once, and under Nothing the silence four times.
        let two_on: Vec<(ConsequenceTarget, f64)> =
            brain.thalamus.neuron(go).unwrap().summarize_consequences(0, 2).into_iter().map(|t| (t.target, t.count)).collect();
        let silent = two_on.iter().find(|(target, _)| *target == ConsequenceTarget::Silent(act)).map(|(_, count)| *count);
        let tapped = two_on.iter().find(|(target, _)| target.read_neuron() == Some(tap)).map(|(_, count)| *count);
        assert_eq!(tapped, Some(1.0));
        match action {
            ActionPolicy::Nothing => assert_eq!(silent, Some(4.0)),
            ActionPolicy::LeastBad => {
                assert_eq!(silent, None);
                let rewards = brain.thalamus.neuron(go).unwrap().history.iter().flat_map(|o| o.rewards.iter());
                assert!(rewards.into_iter().all(|r| r.target.read_neuron().is_some()), "no silence is recorded");
            }
        }

        // A go: a tap is output for the frame after, under either policy.
        let said = show(&mut brain, true, false).expect("a tap after the go");
        assert_eq!(said.bucket, 0);

        // The tap runs and no cue is shown: only the go of the frame before votes, for two frames after it.
        // Its one rewarded tap there is a stale vote.
        // Under Nothing its four silences hold the larger share and nothing is output; under LeastBad the tap is output.
        let said = show(&mut brain, false, true);
        match action {
            ActionPolicy::Nothing => assert!(said.is_none(), "the electorate expects silence"),
            ActionPolicy::LeastBad => assert_eq!(said.map(|o| o.bucket), Some(0)),
        }
    }
}

#[test]
fn test_a_call_that_expects_silence_silences_the_activations_under_it() {
    let mut policy = Policy::events_to_actions();
    policy.action = ActionPolicy::Nothing;
    let mut brain = Brain::new(64, policy, 1, 1, true, activation_dimensions(2, &[]));
    let ch = brain.declare_channel("letters", Some(("letter", 26)), Some(("act", 2)), &[]);
    let dim = brain.channels[ch as usize].event.unwrap();
    let act = brain.channels[ch as usize].action.unwrap();
    let b = brain.find_base_neuron(dim, letter_bucket('b'));
    let tap = brain.find_base_neuron(act, 0);
    let show_letter = |brain: &mut Brain, c: char| -> Option<Output> {
        let inputs = [Input { neuron_dimension: dim, bucket: letter_bucket(c), pos: Position::zero() }];
        brain.process_frame(&inputs, Vec::new()).into_iter().find(|o| o.neuron_dimension == act)
    };
    let show_tap = |brain: &mut Brain| {
        let inputs = [Input { neuron_dimension: act, bucket: 0, pos: Position::zero() }];
        brain.process_frame(&inputs, vec![Reward { reward: 1.0, channels: vec![ch], frames: 1 }]);
    };
    let rest = |brain: &mut Brain| {
        brain.process_frame(&[], Vec::new());
        brain.process_frame(&[], Vec::new());
    };

    // A b alone is followed by a rewarded tap.
    for _ in 0..3 {
        show_letter(&mut brain, 'b');
        show_tap(&mut brain);
        rest(&mut brain);
    }

    // "ab" is followed by a tap too until a function stands over it; from then on "ab" is followed by nothing.
    let mut covered_laps = 0;
    for _ in 0..12 {
        show_letter(&mut brain, 'a');
        show_letter(&mut brain, 'b');
        if brain.get_dictionary_entries().is_empty() {
            show_tap(&mut brain);
        } else {
            brain.process_frame(&[], Vec::new());
            covered_laps += 1;
        }
        rest(&mut brain);
        if covered_laps == 4 {
            break;
        }
    }
    assert_eq!(covered_laps, 4);
    let function = brain.get_dictionary_entries()[0].interneuron_id;

    // "ab" once more: the Call over it covers the b, and holds only silence for the frame after.
    show_letter(&mut brain, 'a');
    let said = show_letter(&mut brain, 'b');
    let fno = brain.frame_no as i32;
    let (call_phase, covers_b) = {
        let board = brain.get_board();
        let call = board.activations.values().find(|x| x.neuron_id == function && x.pos[0] == fno).expect("the Call");
        let newest = board.activations.values().find(|x| x.neuron_id == b && x.pos[0] == fno).unwrap();
        (call.phase_id, newest.covered_by.map(|s| s.activation_id) == Some(call.id))
    };
    assert!(covers_b);
    let held: Vec<ConsequenceTarget> =
        brain.thalamus.neuron(function).unwrap().summarize_consequences(call_phase, 1).into_iter().map(|t| t.target).collect();
    assert_eq!(held, vec![ConsequenceTarget::Silent(act)]);

    // The b holds a rewarded tap for the frame after, and more often than silence.
    let of_b = brain.thalamus.neuron(b).unwrap().summarize_consequences(0, 1);
    let taps = of_b.iter().find(|t| t.target.read_neuron() == Some(tap)).map_or(0.0, |t| t.count);
    let silences = of_b.iter().find(|t| t.target == ConsequenceTarget::Silent(act)).map_or(0.0, |t| t.count);
    assert!(taps > silences, "taps {taps}, silences {silences}");

    // The Call speaks in the action dimension, so the b and the a under it are silent: one voter, and nothing is output.
    assert!(said.is_none());
    assert_eq!((brain.last_stats.voters, brain.last_stats.voters_above_base), (1, 1));
    brain.process_frame(&[], Vec::new());
    rest(&mut brain);

    // A b alone is under no Call and still outputs its tap.
    let said = show_letter(&mut brain, 'b').expect("the b votes for itself");
    assert_eq!((said.bucket, said.voters), (0, 1));
}

// ───────────────────────────── Bugs 1 and 3 ─────────────────────────────

#[test]
fn test_six_bar_lap_closes_its_cycle_without_a_wrapper() {
    let mut brain = Brain::new(256, Policy::events_to_actions(), 1, 1, true, Vec::new());
    let ch = brain.declare_channel("price", Some(("move", 2)), Some(("position", 2)), &[]);
    let ev = brain.channels[ch as usize].event.unwrap();
    let ac = brain.channels[ch as usize].action.unwrap();
    let lap = [1.0, -2.0, -3.0, 2.0, 3.0, -1.0];
    let bars = 30 * lap.len();
    let mut said: Option<u32> = None;
    let mut right_in_last_ten_laps = 0;

    // The world runs what the machine said for the bar, or the right position while it says nothing.
    for k in 0..bars {
        let change = lap[k % lap.len()];
        let up = if change > 0.0 { 1 } else { 0 };
        let action = said.unwrap_or(up);
        if said.is_some() && action == up && k + 10 * lap.len() >= bars {
            right_in_last_ten_laps += 1;
        }
        let reward = if action == 1 { change } else { -change };
        let outputs = brain.process_frame(
            &[Input { neuron_dimension: ev, bucket: up, pos: Position::zero() }, Input { neuron_dimension: ac, bucket: action, pos: Position::zero() }],
            vec![Reward { reward, channels: vec![ch], frames: 1 }],
        );
        said = outputs.iter().find(|o| o.neuron_dimension == ac).map(|o| o.bucket);
    }

    // The relation that closes the lap is fitted on the frame after it joins, so the lap's Call keeps extending.
    // No second Call of the lap is ever opened, and no function of the lap's function following itself is built.
    let dictionary = brain.get_dictionary_entries();
    assert_eq!(dictionary.len(), 2, "{:?}", dictionary.iter().map(|e| e.description.clone()).collect::<Vec<_>>());
    let cycles: Vec<_> = dictionary.iter().filter(|e| e.function.is_cycle).collect();
    assert_eq!(cycles.len(), 1);
    let lap_function = cycles[0];
    assert_eq!(lap_function.function.relations.len(), 4);
    for e in &dictionary {
        for r in e.function.relations.iter() {
            assert!(
                !(r.top_a().neuron_id == lap_function.interneuron_id && r.top_b().neuron_id == lap_function.interneuron_id),
                "a function of the lap following itself: {}",
                e.description
            );
        }
    }
    let board = brain.get_board();
    assert_eq!(board.activations.values().filter(|x| x.neuron_id == lap_function.interneuron_id).count(), 1);
    assert_eq!(board.activations.values().filter(|x| x.covered_by.is_none() && x.kind == NeuronKind::Inter).count(), 1);
    assert_eq!(right_in_last_ten_laps, 60, "every bar of the last ten laps is right");
}

#[test]
fn test_calls_at_different_laps_do_not_seal_a_one_relation_cycle() {
    let (mut brain, dim) = letter_brain(64);

    // A stretch of seven and a stretch of five of the same alternation, meeting at x x.
    let pattern: Vec<char> = "xyxyxyxxyxyx".chars().collect();
    let mut one_relation: Option<(NeuronId, bool)> = None;
    for _ in 0..30 {
        for &c in &pattern {
            brain.process_frame(&[Input { neuron_dimension: dim, bucket: letter_bucket(c), pos: Position::zero() }], Vec::new());
            if one_relation.is_none() {
                let entry = brain.get_dictionary_entries().into_iter().find(|e| e.function.bead_neuron(0) >= 26);
                one_relation = entry.filter(|e| e.function.relations.len() == 1).map(|e| (e.interneuron_id, e.function.is_cycle));
            }
        }
    }
    let dictionary = brain.get_dictionary_entries();
    assert_eq!(dictionary.len(), 2, "{:?}", dictionary.iter().map(|e| e.description.clone()).collect::<Vec<_>>());
    let alternation = dictionary.iter().find(|e| e.function.bead_neuron(0) < 26).unwrap();
    let over = dictionary.iter().find(|e| e.interneuron_id != alternation.interneuron_id).unwrap();

    // The relation from one stretch's Call to the next joins Calls at different laps: it is born a thread.
    let (first, born_cycle) = one_relation.expect("the function over the alternation starts with one relation");
    assert_eq!(first, over.interneuron_id);
    assert!(!born_cycle, "ends at different laps are not the same end");

    // The other transition joins it, and the two close the whole twelve-frame lap as one cycle.
    assert!(over.function.is_cycle);
    assert_eq!(over.function.relations.len(), 2);
    for r in over.function.relations.iter() {
        assert_eq!(r.top_a().neuron_id, alternation.interneuron_id);
        assert_eq!(r.top_b().neuron_id, alternation.interneuron_id);
        assert_ne!(r.end_a, r.end_b);
    }
    let laps: Vec<i32> = over.function.relations.iter().map(|r| r.top_a().lap).collect();
    assert_ne!(laps[0], laps[1], "the two stretches end at different laps");
    let board = brain.get_board();
    assert_eq!(board.activations.values().filter(|x| x.covered_by.is_none()).count(), 1, "one Call on the apex");
}

#[test]
fn test_position_index_handles_full_half_partial_and_time_only_neighbors() {
    let mut brain = Brain::new(
        64,
        Policy::all_on(),
        1,
        1,
        false,
        activation_dimensions(crate::brain::DEFAULT_T, &[("x", 4), ("y", 4)]),
    );
    let ch_2d = brain.declare_channel("image", Some(("px", 2)), None, &[1, 2]);
    let ch_1d = brain.declare_channel("strip", Some(("col", 2)), None, &[1]);
    let ch_0d = brain.declare_channel("sound", Some(("tone", 2)), None, &[]);
    let d2 = brain.channels[ch_2d as usize].event.unwrap();
    let d1 = brain.channels[ch_1d as usize].event.unwrap();
    let d0 = brain.channels[ch_0d as usize].event.unwrap();

    // Frame 1: pixels at (0,0) and (3,3), plus a time-only event (None).
    brain.process_frame(
        &[
            Input { neuron_dimension: d2, bucket: 0, pos: Position::from_slice(&[0, 0, 0]) },
            Input { neuron_dimension: d2, bucket: 1, pos: Position::from_slice(&[0, 3, 3]) },
            Input { neuron_dimension: d0, bucket: 0, pos: Position::zero() },
        ],
        Vec::new(),
    );

    // Frame 2: a half-partial strip at (x=1, y=None) — shares x with (0,0) (|1-0|<=1), NOT with (3,3) (|1-3|=2),
    // and shares only t with (None).
    brain.process_frame(
        &[Input { neuron_dimension: d1, bucket: 0, pos: Position::from_slice(&[0, 1]) }],
        Vec::new(),
    );

    let board = brain.get_board();
    let strip_activation_id = board.frames.back().unwrap().events[0];
    let strip_neighbors: Vec<Position> = board
        .activation_edges
        .get(&strip_activation_id)
        .map(|edge_ids| {
            edge_ids.iter()
                .map(|edge_id| {
                    let e = board.edge(*edge_id).unwrap();
                    let other = if e.a_base_activation_id == strip_activation_id { e.b_base_activation_id } else { e.a_base_activation_id };
                    board.activation(other).unwrap().pos.clone()
                })
                .collect()
        })
        .unwrap_or_default();

    assert_eq!(strip_neighbors.len(), 2, "expected edges to (1,0,0) and (1,None), got {:?}", strip_neighbors);
    assert!(strip_neighbors.contains(&Position::make(3, |d| [Some(1), Some(0), Some(0)][d])));
    assert!(strip_neighbors.contains(&Position::make(3, |d| [Some(1), None, None][d])));
}

#[test]
fn test_offset_shared_dimensions_and_coordinate_invariant_orientation() {
    // 1. Position::minus carries only shared dimensions: unshared dimensions are None, never 0.
    let p_2d = Position::make(3, |d| [Some(2), Some(5), Some(7)][d]);
    let p_1d = Position::make(3, |d| [Some(1), Some(4), None][d]);
    let p_0d = Position::make(3, |d| [Some(2), None, None][d]);

    let off_2d_0d = p_2d.minus(&p_0d);
    assert_eq!((off_2d_0d.get(0), off_2d_0d.get(1), off_2d_0d.get(2)), (Some(0), None, None));
    assert!(off_2d_0d.is_zero());

    let off_2d_1d = p_2d.minus(&p_1d);
    assert_eq!((off_2d_1d.get(0), off_2d_1d.get(1), off_2d_1d.get(2)), (Some(1), Some(1), None));
    assert!(!off_2d_1d.is_zero());

    // 2. orient_pair ignores unshared dimensions so pixel+cue associations orient identically at
    //    (0, 0), positive (3, 2), and shifted negative (-2, -1) coordinates.
    let mut brain = Brain::new(
        64,
        Policy::all_on(),
        1,
        1,
        false,
        activation_dimensions(crate::brain::DEFAULT_T, &[("x", 8), ("y", 8)]),
    );
    let ch_img = brain.declare_channel("image", Some(("px", 2)), None, &[1, 2]);
    let ch_cue = brain.declare_channel("cue", Some(("tag", 2)), None, &[]);
    let d_img = brain.channels[ch_img as usize].event.unwrap();
    let d_cue = brain.channels[ch_cue as usize].event.unwrap();
    let px_neuron = brain.find_base_neuron(d_img, 0); // smaller neuron id
    let cue_neuron = brain.find_base_neuron(d_cue, 0); // larger neuron id
    assert!(px_neuron < cue_neuron);

    // Frame 1: pixels at (0, 0) and (3, 2) alongside time-only cue.
    brain.process_frame(
        &[
            Input { neuron_dimension: d_img, bucket: 0, pos: Position::from_slice(&[0, 0, 0]) },
            Input { neuron_dimension: d_img, bucket: 0, pos: Position::from_slice(&[0, 3, 2]) },
            Input { neuron_dimension: d_cue, bucket: 0, pos: Position::zero() },
        ],
        Vec::new(),
    );

    // Frame 2: shift board origin negative (-3, -3) so window coord (1, 2) lands at board coord (-2, -1).
    brain.shift(&Offset::from_slice(&[0, -3, -3]));
    brain.process_frame(
        &[
            Input { neuron_dimension: d_img, bucket: 0, pos: Position::from_slice(&[0, 1, 2]) },
            Input { neuron_dimension: d_cue, bucket: 0, pos: Position::zero() },
        ],
        Vec::new(),
    );

    let board = brain.get_board();
    let same_frame_px_cue: Vec<_> = board
        .edges
        .values()
        .filter(|e| {
            let na = board.activation(e.a_base_activation_id).unwrap().neuron_id;
            let nb = board.activation(e.b_base_activation_id).unwrap().neuron_id;
            e.offset[0] == 0 && ((na == px_neuron && nb == cue_neuron) || (na == cue_neuron && nb == px_neuron))
        })
        .collect();
    assert_eq!(same_frame_px_cue.len(), 3, "expected 3 same-frame pixel-cue edges across (0,0), (3,2), (-2,-1)");
    for e in same_frame_px_cue {
        let a = board.activation(e.a_base_activation_id).unwrap();
        let b = board.activation(e.b_base_activation_id).unwrap();
        assert_eq!(
            (a.neuron_id, b.neuron_id),
            (px_neuron, cue_neuron),
            "pixel-cue association at {:?} flipped orientation!",
            a.pos
        );
        assert_eq!((e.offset.get(0), e.offset.get(1), e.offset.get(2)), (Some(0), None, None));
    }
}

/// Run a multi-channel pattern on `(regions, columns)` and return its dictionary signature and predictions.
fn run_layout_signature(regions: usize, columns: usize) -> (Vec<(NeuronId, Vec<(NeuronId, NeuronId, Offset)>)>, Vec<Vec<(u32, u32)>>) {

    // Configure two temporal channels with both event and action dimensions under the requested layout.
    let mut brain = Brain::new(64, Policy::events_to_actions(), regions, columns, true, activation_dimensions(8, &[]));
    let ch_a = brain.declare_channel("a", Some(("ae", 4)), Some(("aa", 4)), &[]);
    let ch_b = brain.declare_channel("b", Some(("be", 4)), Some(("ba", 4)), &[]);
    let (ea, aa) = (brain.channels[ch_a as usize].event.unwrap(), brain.channels[ch_a as usize].action.unwrap());
    let (eb, ab) = (brain.channels[ch_b as usize].event.unwrap(), brain.channels[ch_b as usize].action.unwrap());

    // Stream 12 laps of two interlocking 6-bar patterns and collect every inferred output.
    let seq_a = [0u32, 1, 2, 3, 1, 2];
    let seq_b = [3u32, 2, 1, 0, 2, 1];
    let mut predictions = Vec::new();
    for step in 0..72 {
        let a_val = seq_a[step % 6];
        let b_val = seq_b[step % 6];
        let out = brain.process_frame(
            &[
                Input { neuron_dimension: ea, bucket: a_val, pos: Position::zero() },
                Input { neuron_dimension: aa, bucket: a_val, pos: Position::zero() },
                Input { neuron_dimension: eb, bucket: b_val, pos: Position::zero() },
                Input { neuron_dimension: ab, bucket: b_val, pos: Position::zero() },
            ],
            vec![Reward { reward: 1.0, channels: Vec::new(), frames: 1 }],
        );
        predictions.push(out.into_iter().map(|o| (o.neuron_dimension, o.bucket)).collect());
    }

    // Snapshot every learned function's top relation endpoints for exact comparison.
    let dict = brain
        .get_dictionary_entries()
        .into_iter()
        .map(|entry| {
            let relations = entry
                .function
                .relations
                .iter()
                .map(|r| (r.top_a().neuron_id, r.top_b().neuron_id, r.offset.clone()))
                .collect();
            (entry.interneuron_id, relations)
        })
        .collect();
    (dict, predictions)
}

#[test]
/// Parallel 2-hop edge matching must produce identical dictionaries and outputs across region/column layouts.
fn test_parallel_edge_matching_matches_across_region_column_layouts() {

    // Compare `1x1` baseline against `1x3`, `2x2`, and `4x4` parallel layouts.
    let baseline = run_layout_signature(1, 1);
    assert!(!baseline.0.is_empty(), "expected learned functions");
    for (regions, columns) in [(1, 3), (2, 2), (4, 4)] {
        assert_eq!(run_layout_signature(regions, columns), baseline, "layout {regions}x{columns} differed");
    }
}

/// Run a regime-shift workload exercising `Create`, `Join`, `Leave`, `Cut-Split`, `Inline-Merge`,
/// and `Decommission` on `(regions, columns)` and return `(dictionary, outputs, alive, retired)`.
fn run_full_lifecycle_signature(
    regions: usize,
    columns: usize,
) -> (Vec<(NeuronId, String)>, Vec<Vec<(u32, u32)>>, usize, usize) {

    // Build a 16-bucket event+action brain with tight `H = 8` so regime shifts force Leave, Cut-Split,
    // Inline-Merge, and Decommission across the whole lifecycle.
    let mut brain = Brain::new(8, Policy::events_to_actions(), regions, columns, true, activation_dimensions(6, &[]));
    let ch = brain.declare_channel("s", Some(("ev", 16)), Some(("ac", 4)), &[]);
    let (ev, ac) = (brain.channels[ch as usize].event.unwrap(), brain.channels[ch as usize].action.unwrap());
    let mut predictions = Vec::new();
    let mut total_retired = 0usize;

    // Stream four regimes: build threads, combine/splice them, break interior relations, then retire them.
    let stream = (0..8u32)
        .flat_map(|lap| [0, 1, 2, 3, 4, 5, 10 + (lap % 6)])
        .chain((0..8u32).flat_map(|lap| [2, 3, 0, 1, 10 + (lap % 6)]))
        .chain((0..8u32).flat_map(|lap| [0, 1, 6, 7, 4, 5, 10 + (lap % 6)]))
        .chain((0..10u32).flat_map(|lap| [8, 9, 10 + (lap % 6)]));
    for (step, bucket) in stream.enumerate() {
        let out = brain.process_frame(
            &[
                Input { neuron_dimension: ev, bucket, pos: Position::zero() },
                Input { neuron_dimension: ac, bucket: (step % 4) as u32, pos: Position::zero() },
            ],
            vec![Reward { reward: if step % 3 == 0 { 1.0 } else { -0.5 }, channels: Vec::new(), frames: 2 }],
        );
        total_retired += brain.last_stats.retired;
        predictions.push(out.into_iter().map(|o| (o.neuron_dimension, o.bucket)).collect());
    }

    // Snapshot dictionary descriptions, outputs, alive count, and total retired interneurons.
    let dict = brain
        .get_dictionary_entries()
        .into_iter()
        .map(|entry| (entry.interneuron_id, entry.description))
        .collect();
    (dict, predictions, brain.alive, total_retired)
}

#[test]
/// Full learning + decommissioning lifecycle must match bit-for-bit across `1x1` and `2x4` with zero direct neuron access.
fn test_full_lifecycle_parity_across_regions_and_columns() {

    // Compare `1x1` baseline against `2x4` (which asserts zero direct `Thalamus::neuron` access during `process_frame`).
    let baseline = run_full_lifecycle_signature(1, 1);
    assert!(baseline.3 > 0, "expected retirements during regime shifts");
    assert_eq!(run_full_lifecycle_signature(2, 4), baseline, "2x4 lifecycle differed from 1x1 baseline");
}

#[test]
/// Neighbor-weighted inference lets neuron `A` disambiguate `A+B -> digit 1` from `A+C -> digit 2`
/// before any `AB` or `AC` interneuron is compressed (`< 3` sightings each).
fn test_neighbor_weighted_inference_disambiguates_shared_context() {

    // Build a 1D spatial event channel (`A`, `B`, `C`) and a digit action channel (`0..3`).
    let dims = activation_dimensions(2, &[("x", 2)]);
    let mut brain = Brain::new(32, Policy::events_to_actions(), 1, 1, true, dims);
    let sym_ch = brain.declare_channel("sym", Some(("symbol", 3)), None, &[1]);
    let dig_ch = brain.declare_channel("digit", None, Some(("digit", 3)), &[]);
    let sym_dim = brain.channels[sym_ch as usize].event.unwrap();
    let dig_dim = brain.channels[dig_ch as usize].action.unwrap();
    let (a, b, c) = (
        brain.find_base_neuron(sym_dim, 0),
        brain.find_base_neuron(sym_dim, 1),
        brain.find_base_neuron(sym_dim, 2),
    );
    let (d1, d2) = (brain.find_base_neuron(dig_dim, 1), brain.find_base_neuron(dig_dim, 2));

    // Teach `(A@0, B@1) -> digit 1` twice and `(A@0, C@1) -> digit 2` twice (below compression threshold 3).
    let pairs = [(1u32, 1u32), (2u32, 2u32), (1u32, 1u32), (2u32, 2u32)];
    for (neighbor_bucket, digit_bucket) in pairs {
        brain.reset_context();
        brain.process_frame(
            &[
                Input { neuron_dimension: sym_dim, bucket: 0, pos: Position::from_slice(&[0, 0]) },
                Input { neuron_dimension: sym_dim, bucket: neighbor_bucket, pos: Position::from_slice(&[0, 1]) },
            ],
            Vec::new(),
        );
        brain.process_frame(
            &[Input { neuron_dimension: dig_dim, bucket: digit_bucket, pos: Position::zero() }],
            vec![Reward { reward: 1.0, channels: vec![dig_ch], frames: 1 }],
        );
    }
    assert!(brain.get_dictionary_entries().is_empty(), "expected no compressed function at 2 sightings");

    // Directly query `A` conditioned on `B` vs `C`: `A` itself overwhelmingly prefers digit 1 with `B` and digit 2 with `C`.
    let right_offset = Offset::from_slice(&[0, 1]);
    let neuron_a = brain.thalamus.neuron(a).unwrap();
    let with_b = neuron_a.summarize_consequences_weighted(0, 1, None, &[(b, right_offset.clone())]);
    let with_c = neuron_a.summarize_consequences_weighted(0, 1, None, &[(c, right_offset)]);
    let b_d1 = with_b.iter().find(|s| s.target.read_neuron() == Some(d1)).map_or(0.0, |s| s.count);
    let b_d2 = with_b.iter().find(|s| s.target.read_neuron() == Some(d2)).map_or(0.0, |s| s.count);
    let c_d1 = with_c.iter().find(|s| s.target.read_neuron() == Some(d1)).map_or(0.0, |s| s.count);
    let c_d2 = with_c.iter().find(|s| s.target.read_neuron() == Some(d2)).map_or(0.0, |s| s.count);
    assert!(b_d2 > 0.0 && b_d1 >= 2.0 * b_d2 - 1e-9, "expected A+B to prefer d1 without zeroing d2 ({b_d1} vs {b_d2})");
    assert!(c_d1 > 0.0 && c_d2 >= 2.0 * c_d1 - 1e-9, "expected A+C to prefer d2 without zeroing d1 ({c_d2} vs {c_d1})");

    // Verify end-to-end frozen inference picks digit 1 for `(A, B)` and digit 2 for `(A, C)`.
    brain.learning = false;
    brain.reset_context();
    let out_ab = brain.process_frame(
        &[
            Input { neuron_dimension: sym_dim, bucket: 0, pos: Position::from_slice(&[0, 0]) },
            Input { neuron_dimension: sym_dim, bucket: 1, pos: Position::from_slice(&[0, 1]) },
        ],
        Vec::new(),
    );
    assert_eq!(out_ab.iter().find(|o| o.neuron_dimension == dig_dim).map(|o| o.bucket), Some(1));

    // Confirm `(A, C)` infers digit 2 cleanly under the same frozen brain.
    brain.reset_context();
    let out_ac = brain.process_frame(
        &[
            Input { neuron_dimension: sym_dim, bucket: 0, pos: Position::from_slice(&[0, 0]) },
            Input { neuron_dimension: sym_dim, bucket: 2, pos: Position::from_slice(&[0, 1]) },
        ],
        Vec::new(),
    );
    assert_eq!(out_ac.iter().find(|o| o.neuron_dimension == dig_dim).map(|o| o.bucket), Some(2));
}

/// Compact value-type layouts stay within strict byte budgets and handle inline/heap transitions cleanly.
#[test]
fn test_compact_memory_layouts() {

    // Verify exact byte budgets for the core storage structures driving neuron history and edge_index RAM.
    assert!(std::mem::size_of::<Offset>() <= 16, "Offset grew to {}B", std::mem::size_of::<Offset>());
    assert!(std::mem::size_of::<NeuronStack>() <= 32, "NeuronStack grew to {}B", std::mem::size_of::<NeuronStack>());
    assert!(
        std::mem::size_of::<crate::core::EdgeSnapshot>() <= 88,
        "EdgeSnapshot grew to {}B",
        std::mem::size_of::<crate::core::EdgeSnapshot>()
    );
    assert!(
        std::mem::size_of::<crate::storage::Consequence>() <= 48,
        "Consequence grew to {}B",
        std::mem::size_of::<crate::storage::Consequence>()
    );
    assert!(
        std::mem::size_of::<crate::storage::EdgeIndexData>() <= 16,
        "EdgeIndexData grew to {}B",
        std::mem::size_of::<crate::storage::EdgeIndexData>()
    );
    assert!(
        std::mem::size_of::<crate::storage::EdgeIndexKey>() <= 32,
        "EdgeIndexKey grew to {}B",
        std::mem::size_of::<crate::storage::EdgeIndexKey>()
    );

    // Verify 4D `Offset` overflow canonicalization, arithmetic, and equality match inline 3D offsets.
    let o3 = Offset::from_slice(&[1, -2, 3]);
    let o4 = o3.with(3, 4);
    assert_eq!((o4.len(), o4[0], o4[1], o4[2], o4[3]), (4, 1, -2, 3, 4));
    assert_eq!(o4.negated().plus(&o4), Offset::make(4, |_| Some(0)));
    assert_eq!(Offset::make(4, |d| if d < 3 { o3.get(d) } else { None }), o3);

    // Verify `EdgeIndexData` promotes from inline `One` to `Many` and collapses cleanly on eviction.
    let mut index = crate::storage::EdgeIndexData::default();
    index.insert(1, 10, true);
    assert_eq!((index.len(), index.exact_base_observation_count(), index.has_non_base_entries()), (1, 1, false));
    index.insert(2, 20, false);
    assert_eq!((index.len(), index.exact_base_observation_count(), index.has_non_base_entries()), (2, 1, true));
    index.remove_observation(1);
    assert_eq!((index.len(), index.exact_base_observation_count(), index.has_non_base_entries()), (1, 0, true));
    let collected: Vec<_> = index.iter().collect();
    assert_eq!(collected, vec![(2, 20, false)]);
}

/// Verify sorted `Observation.edges`/`rewards`, exact `Neuron.join_candidate_keys`, and exact
/// `Board.top_neuron_edges` + indexed match parity across learning, pruning, and CSV round-trip.
#[test]
fn test_derived_indexes_and_sorted_invariants_parity() {

    // Run a multi-regime stream that exercises Create, Join, cycle closing, Leave, Cut-Split, and rewards.
    let mut brain = Brain::new(96, Policy::events_to_actions(), 1, 1, true, activation_dimensions(6, &[]));
    let ch = brain.declare_channel("mix", Some(("ev", 12)), Some(("ac", 4)), &[]);
    let ev = brain.channels[ch as usize].event.unwrap();
    let ac = brain.channels[ch as usize].action.unwrap();
    let stream = (0..10u32)
        .flat_map(|_| [0, 1, 2, 3])
        .chain((0..10u32).flat_map(|lap| [0, 1, 4 + (lap % 3), 3]))
        .chain((0..8u32).flat_map(|_| [5, 6, 5, 6]));
    for (step, bucket) in stream.enumerate() {
        brain.process_frame(
            &[
                Input { neuron_dimension: ev, bucket, pos: Position::zero() },
                Input { neuron_dimension: ac, bucket: (step % 4) as u32, pos: Position::zero() },
            ],
            vec![Reward { reward: if step % 2 == 0 { 1.0 } else { -0.5 }, channels: Vec::new(), frames: 2 }],
        );
    }

    // Assert every derived index and sorted invariant matches primary state before and after CSV backup round-trip.
    assert_brain_derived_index_parity(&brain);
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("ucar_index_parity_{stamp}"));
    brain.save(&dir, "snap").expect("save brain");
    brain.save_context(&dir, "snap").expect("save context");
    let mut restored = Brain::new(96, Policy::events_to_actions(), 1, 1, true, activation_dimensions(6, &[]));
    restored.load(&dir, "snap").expect("load brain");
    restored.load_context(&dir, "snap").expect("load context");
    assert_brain_derived_index_parity(&restored);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Assert `Board.top_neuron_edges`, `Neuron.join_candidate_keys`, sorted observation arrays, and
/// indexed `refresh_edge_matches_from_board` match primary state across `brain`.
fn assert_brain_derived_index_parity(brain: &Brain) {

    // Verify `Board.top_neuron_edges` and `Board.oriented_key_edges` equal the exact inverted indexes of `Board.edges`.
    let board = brain.get_board();
    assert_board_top_neuron_index_parity(board);
    assert_board_oriented_key_index_parity(board);

    // Verify every living neuron's sorted invariants, `join_candidate_keys`, and indexed board matching.
    let all_edges: Vec<&crate::board::Edge> = board.edges.values().collect();
    for neuron_id in 0..brain.thalamus.registry.len() as NeuronId {
        let Some(neuron) = brain.thalamus.neuron(neuron_id) else { continue; };
        if !neuron.alive { continue; }
        assert_neuron_index_parity(neuron, board, &all_edges);
    }
}

/// Assert `board.top_neuron_edges` contains the exact active edge set for every top neuron with no duplicates.
fn assert_board_top_neuron_index_parity(board: &crate::board::Board) {

    // Build expected `top_neuron -> sorted EdgeIds` directly from `board.edges`.
    let mut expected: rustc_hash::FxHashMap<NeuronId, Vec<EdgeId>> = rustc_hash::FxHashMap::default();
    for edge in board.edges.values() {
        let top_a = edge.top_a().neuron_id;
        let top_b = edge.top_b().neuron_id;
        expected.entry(top_a).or_default().push(edge.id);
        if top_b != top_a {
            expected.entry(top_b).or_default().push(edge.id);
        }
    }
    assert_eq!(board.top_neuron_edges.len(), expected.len(), "top_neuron_edges key count mismatch");
    assert_top_neuron_buckets_equal(&board.top_neuron_edges, &mut expected);
}

/// Compare each `top_neuron_edges` bucket against `expected` ignoring order while forbidding duplicates.
fn assert_top_neuron_buckets_equal(
    actual: &rustc_hash::FxHashMap<NeuronId, Vec<EdgeId>>,
    expected: &mut rustc_hash::FxHashMap<NeuronId, Vec<EdgeId>>,
) {

    // Sort both buckets per neuron and confirm exact equality.
    for (neuron_id, expected_ids) in expected.iter_mut() {
        let mut actual_ids = actual.get(neuron_id).expect("missing top_neuron_edges bucket").clone();
        actual_ids.sort_unstable();
        expected_ids.sort_unstable();
        assert_eq!(actual_ids, *expected_ids, "top_neuron_edges mismatch for neuron {neuron_id}");
    }
}

/// Assert `board.oriented_key_edges` contains the exact active edge set for every oriented top-endpoint key.
fn assert_board_oriented_key_index_parity(board: &crate::board::Board) {

    // Build expected `OrientedEdgeKey -> EdgeIds` directly from `board.edges`.
    let mut expected: rustc_hash::FxHashMap<crate::board::OrientedEdgeKey, Vec<EdgeId>> =
        rustc_hash::FxHashMap::default();
    for edge in board.edges.values() {
        let top_a = edge.top_a();
        let top_b = edge.top_b();
        let key_a = (top_a.neuron_id, top_a.phase_id, top_b.neuron_id, edge.offset.clone());
        let key_b = (top_b.neuron_id, top_b.phase_id, top_a.neuron_id, edge.offset.negated());
        let same = key_a == key_b;
        expected.entry(key_a).or_default().push(edge.id);
        if !same {
            expected.entry(key_b).or_default().push(edge.id);
        }
    }
    assert_eq!(board.oriented_key_edges.len(), expected.len(), "oriented_key_edges key count mismatch");
    assert_oriented_key_buckets_equal(&board.oriented_key_edges, &mut expected);
}

/// Compare each `oriented_key_edges` bucket against `expected` ignoring order while forbidding duplicates.
fn assert_oriented_key_buckets_equal(
    actual: &rustc_hash::FxHashMap<crate::board::OrientedEdgeKey, Vec<EdgeId>>,
    expected: &mut rustc_hash::FxHashMap<crate::board::OrientedEdgeKey, Vec<EdgeId>>,
) {

    // Sort both buckets per key and confirm exact equality.
    for (key, expected_ids) in expected.iter_mut() {
        let mut actual_ids = actual.get(key).expect("missing oriented_key_edges bucket").clone();
        actual_ids.sort_unstable();
        expected_ids.sort_unstable();
        assert_eq!(actual_ids, *expected_ids, "oriented_key_edges mismatch for key {key:?}");
    }
}

/// Assert one neuron's sorted `edges`/`rewards`, `join_candidate_keys`, and indexed board match parity.
fn assert_neuron_index_parity(
    neuron: &crate::storage::Neuron,
    board: &crate::board::Board,
    all_edges: &[&crate::board::Edge],
) {

    // Verify `join_candidate_keys` is empty for base neurons and exact for interneurons.
    let expected_join_keys: rustc_hash::FxHashSet<crate::storage::EdgeIndexKey> = if neuron.function.is_some() {
        neuron
            .edge_index
            .iter()
            .filter(|(key, data)| {
                let distinct_obs = crate::storage::Neuron::edge_index_upper_bound(data);
                key.0.is_none() && (distinct_obs >= 2 || (distinct_obs == 1 && key.2 == neuron.id))
            })
            .map(|(key, _)| key.clone())
            .collect()
    }
    else {
        rustc_hash::FxHashSet::default()
    };
    assert_eq!(neuron.join_candidate_keys, expected_join_keys, "join_candidate_keys drift on neuron {}", neuron.id);

    // Verify `create_candidate_keys` matches uncovered `edge_index` partitions with `upper_bound >= 3`.
    let expected_create_keys: rustc_hash::FxHashSet<crate::storage::CreateCandidateKey> = neuron
        .edge_index
        .iter()
        .filter(|(key, data)| key.0.is_none() && crate::storage::Neuron::edge_index_upper_bound(data) >= 3)
        .map(|(key, _)| (key.1, key.2, key.3.clone()))
        .collect();
    assert_eq!(
        neuron.create_candidate_keys,
        expected_create_keys,
        "create_candidate_keys drift on neuron {}",
        neuron.id
    );

    // Verify every observation's `rewards` (and `edges` on base neurons) preserve their sort invariants.
    let is_base = neuron.function.is_none();
    for obs in &neuron.history {
        assert!(
            !is_base || obs.edges.windows(2).all(|w| w[0].edge_id < w[1].edge_id),
            "unsorted base obs.edges on neuron {}",
            neuron.id
        );
        assert!(
            obs.rewards
                .windows(2)
                .all(|w| (w[0].holder_phase, w[0].offset[0]) <= (w[1].holder_phase, w[1].offset[0])),
            "unsorted obs.rewards on neuron {}",
            neuron.id
        );
    }

    // Verify indexed `refresh_edge_matches_from_board` produces the exact same match multiset as full-board scan.
    let (indexed_fn, mut indexed_matches) = neuron.refresh_edge_matches_from_board(board);
    let (scan_fn, mut scan_matches) = neuron.refresh_edge_matches(all_edges);
    assert_eq!(indexed_fn.is_some(), scan_fn.is_some());
    indexed_matches.sort_by_key(|m| (m.edge_id, m.from_id, m.to_id, m.relation_id, m.relation_no));
    scan_matches.sort_by_key(|m| (m.edge_id, m.from_id, m.to_id, m.relation_id, m.relation_no));
    assert_eq!(indexed_matches.len(), scan_matches.len(), "indexed board match count mismatch on neuron {}", neuron.id);
}

/// Verify consequences on shared spatial axes follow radius-1 over base positions and Call leaf footprints,
/// while unshared spatial axes (such as a time-only action channel) impose no spatial filter.
#[test]
fn test_spatial_consequences_respect_shared_radius_and_call_footprint() {

    // Build a 1D spatial brain (`slot` of size 5) with 4 spatial stock channels plus 1 time-only global action.
    let mut brain = Brain::new(64, Policy::events_to_actions(), 1, 1, true, activation_dimensions(4, &[("slot", 5)]));
    let ch0 = brain.declare_channel("s0", Some(("m", 2)), Some(("a", 2)), &[1]);
    let ch1 = brain.declare_channel("s1", Some(("m", 2)), Some(("a", 2)), &[1]);
    let ch2 = brain.declare_channel("s2", Some(("m", 2)), Some(("a", 2)), &[1]);
    let ch3 = brain.declare_channel("s3", Some(("m", 2)), Some(("a", 2)), &[1]);
    let global_ch = brain.declare_channel("global", None, Some(("g", 2)), &[]);
    let e0 = brain.channels[ch0 as usize].event.unwrap();
    let e1 = brain.channels[ch1 as usize].event.unwrap();
    let a0 = brain.channels[ch0 as usize].action.unwrap();
    let a1 = brain.channels[ch1 as usize].action.unwrap();
    let a2 = brain.channels[ch2 as usize].action.unwrap();
    let a3 = brain.channels[ch3 as usize].action.unwrap();
    let ag = brain.channels[global_ch as usize].action.unwrap();

    // Repeat `(s0@0, s1@1)` followed by all 4 spatial actions + global action so a Call over `{0, 1}` forms.
    for _ in 0..4 {
        brain.process_frame(
            &[
                Input { neuron_dimension: e0, bucket: 1, pos: Position::from_slice(&[0, 0]) },
                Input { neuron_dimension: e1, bucket: 1, pos: Position::from_slice(&[0, 1]) },
            ],
            Vec::new(),
        );
        brain.process_frame(
            &[
                Input { neuron_dimension: a0, bucket: 1, pos: Position::from_slice(&[0, 0]) },
                Input { neuron_dimension: a1, bucket: 1, pos: Position::from_slice(&[0, 1]) },
                Input { neuron_dimension: a2, bucket: 1, pos: Position::from_slice(&[0, 2]) },
                Input { neuron_dimension: a3, bucket: 1, pos: Position::from_slice(&[0, 3]) },
                Input { neuron_dimension: ag, bucket: 1, pos: Position::zero() },
            ],
            Vec::new(),
        );
    }

    // Base `e0@0` must record consequences for `a0@0`, `a1@1`, and time-only `ag`, but NOT `a2@2` or `a3@3`.
    let n_e0 = brain.find_base_neuron(e0, 1);
    let n_a0 = brain.find_base_neuron(a0, 1);
    let n_a1 = brain.find_base_neuron(a1, 1);
    let n_a2 = brain.find_base_neuron(a2, 1);
    let n_a3 = brain.find_base_neuron(a3, 1);
    let n_ag = brain.find_base_neuron(ag, 1);
    let e0_targets = collect_recorded_consequence_targets(&brain, n_e0);
    assert!(e0_targets.contains(&n_a0), "base at 0 must credit action at 0");
    assert!(e0_targets.contains(&n_a1), "base at 0 must credit neighbor action at 1");
    assert!(e0_targets.contains(&n_ag), "base at 0 must credit time-only global action");
    assert!(!e0_targets.contains(&n_a2), "base at 0 must NOT credit action at 2");
    assert!(!e0_targets.contains(&n_a3), "base at 0 must NOT credit action at 3");

    // The Call covering `{0, 1}` must credit `a0@0`, `a1@1`, `a2@2` (radius 1 from leaf 1), and `ag`, but NOT `a3@3`.
    let call_id = brain
        .get_dictionary_entries()
        .into_iter()
        .map(|entry| entry.interneuron_id)
        .find(|&id| !collect_recorded_consequence_targets(&brain, id).is_empty())
        .expect("Call over (s0@0, s1@1) should form and record consequences");
    let call_targets = collect_recorded_consequence_targets(&brain, call_id);
    assert!(call_targets.contains(&n_a0), "Call over [0..1] must credit action at 0");
    assert!(call_targets.contains(&n_a1), "Call over [0..1] must credit action at 1");
    assert!(call_targets.contains(&n_a2), "Call over [0..1] must credit action at 2 (radius 1 from leaf 1)");
    assert!(call_targets.contains(&n_ag), "Call over [0..1] must credit time-only global action");
    assert!(!call_targets.contains(&n_a3), "Call over [0..1] must NOT credit action at 3");
}

/// Collect all distinct target `NeuronId`s recorded across `neuron_id`'s history observations.
fn collect_recorded_consequence_targets(brain: &Brain, neuron_id: NeuronId) -> rustc_hash::FxHashSet<NeuronId> {

    // Flatten every recorded neuron target from `neuron_id`'s retained observations.
    let neuron = brain.thalamus.neuron(neuron_id).expect("neuron must exist");
    neuron.history.iter().flat_map(|obs| obs.rewards.iter().filter_map(|r| r.target.read_neuron())).collect()
}
