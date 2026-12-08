use crate::brain::Brain;
use crate::core::{Offset, Policy, Position, SnapFrame};
use crate::dictionary::{match_oriented, FuncRelation};
use crate::types::*;

/// Helper: build a 1-channel letter brain (time-only, policy = allOn).
fn letter_brain(h: usize) -> (Brain, DimensionId) {
    let mut b = Brain::new(h, Policy::all_on(), 1, 1, true);
    let ch = b.declare_channel("letters", Some(("letter", 26)), None, &[]);
    let dim = b.channels[ch as usize].event.unwrap();
    (b, dim)
}

fn letter_bucket(c: char) -> u32 {
    (c as u8 - b'a') as u32
}

/// Helper: build a 2D pixel brain `(time, x, y)` with binary pixel `{0: B, 1: W}`.
fn pixel_brain(h: usize) -> (Brain, DimensionId) {
    let mut b = Brain::new(h, Policy::all_on(), 1, 1, true);
    let ax = b.declare_axis("x", 1);
    let ay = b.declare_axis("y", 1);
    let ch = b.declare_channel("image", Some(("pixel", 2)), None, &[ax, ay]);
    let dim = b.channels[ch as usize].event.unwrap();
    (b, dim)
}

fn grid_inputs(dim: DimensionId, rows: &[&str]) -> Vec<Input> {
    let mut out = Vec::new();
    for (y, row) in rows.iter().enumerate() {
        for (x, ch) in row.chars().enumerate() {
            let bucket = match ch {
                'W' => 1,
                'B' => 0,
                _ => continue,
            };
            out.push(Input {
                dim,
                bucket,
                pos: Position::from_slice(&[0, x as i32, y as i32]),
            });
        }
    }
    out
}

#[test]
fn test_symmetric_stack_error_and_half_threshold() {
    let rel = FuncRelation {
        rel_id: 0,
        offset: Offset::from_slice(&[0, 1, 0]),
        end_a: vec![
            RelStackFrame { neuron: 1, phase_id: 0, lap: 0 },
            RelStackFrame { neuron: 10, phase_id: 1, lap: 0 },
            RelStackFrame { neuron: 20, phase_id: 2, lap: 0 },
        ],
        end_b: vec![
            RelStackFrame { neuron: 2, phase_id: 0, lap: 0 },
            RelStackFrame { neuron: 11, phase_id: 1, lap: 0 },
            RelStackFrame { neuron: 21, phase_id: 2, lap: 0 },
        ],
    };

    let sf = |n, p, l| SnapFrame { neuron: n, phase_id: p, lap: l, step: 0, proportion: None };

    // 1. Exact match -> 0.0 error
    let ea = vec![sf(1, 0, 0), sf(10, 1, 0), sf(20, 2, 0)];
    let eb = vec![sf(2, 0, 0), sf(11, 1, 0), sf(21, 2, 0)];
    let err = match_oriented(&rel, &ea, &eb, &Offset::from_slice(&[0, 1, 0])).expect("exact match");
    assert!(err.abs() < 1e-6);

    // 2. One lower-stack phase mismatch out of 6 units -> error = 1/6 ≈ 0.1667 < 0.5 (accepted!)
    let ea_minor = vec![sf(1, 0, 0), sf(10, 99, 0), sf(20, 2, 0)];
    let err = match_oriented(&rel, &ea_minor, &eb, &Offset::from_slice(&[0, 1, 0]))
        .expect("1/6 error passes < 0.5");
    assert!((err - (1.0 / 6.0)).abs() < 1e-5, "got err = {}", err);

    // 3. Top-of-stack hard gate failure (phase_id mismatch) -> None!
    let ea_bad_top = vec![sf(1, 0, 0), sf(10, 1, 0), sf(20, 99, 0)];
    assert!(match_oriented(&rel, &ea_bad_top, &eb, &Offset::from_slice(&[0, 1, 0])).is_none());

    // 4. Per-edge D54 threshold: 3/6 = 0.5 -> refused (>= 0.5)!
    let ea_half = vec![sf(99, 0, 0), sf(10, 99, 0), sf(20, 2, 0)];
    let eb_half = vec![sf(2, 0, 0), sf(11, 99, 0), sf(21, 2, 0)];
    assert!(
        match_oriented(&rel, &ea_half, &eb_half, &Offset::from_slice(&[0, 1, 0])).is_none(),
        "error >= 0.5 must be refused by per-edge D54"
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
            &[Input { dim, bucket: cur, pos: Position::zero() }],
            Vec::new(),
        );
        last_pred = winners.iter().find(|w| w.dim == dim).map(|w| w.bucket);

        if frame == 6 {
            let dict = brain.get_dictionary_entries();
            assert_eq!(dict.len(), 1, "Frame 6 should create XY open thread, got {:?}", dict);
            assert!(!dict[0].def.is_cycle, "Frame 6 XY starts as 1-rel open thread");
            assert_eq!(dict[0].def.rels.len(), 1);
        }
        if frame == 9 {
            let dict = brain.get_dictionary_entries();
            assert_eq!(dict.len(), 1, "Frame 9 should keep single XY interneuron");
            assert!(dict[0].def.is_cycle, "Frame 9 XY should close into 2-bead cycle via Self-Stripping");
            assert_eq!(dict[0].def.rels.len(), 2);
        }
        if frame >= 12 {
            // Single live Call on the apex for the entire stretch!
            assert_eq!(
                brain.last_stats.apex_acts, 1,
                "Frame {} should have exactly 1 live Call on apex",
                frame
            );
        }
    }
    assert_eq!(late_right, late_total, "XY must predict 100% accurately after closing");

    // ── After a break: strict D54 (1 match vs 1 miss waits; 2 matches > 0 fires on letter 3) ──
    brain.reset_context();
    brain.process_frame(&[Input { dim, bucket: x, pos: Position::zero() }], Vec::new());
    brain.process_frame(&[Input { dim, bucket: y, pos: Position::zero() }], Vec::new());
    let inters_at_2 = brain
        .get_board()
        .activations
        .values()
        .filter(|a| a.kind == Kind::Inter)
        .count();
    assert_eq!(
        inters_at_2, 0,
        "Strict D54: after break, x->y alone is 1 vs 1 (not >), so 2-rel cycle XY must wait!"
    );

    brain.process_frame(&[Input { dim, bucket: x, pos: Position::zero() }], Vec::new());
    let inters_at_3 = brain
        .get_board()
        .activations
        .values()
        .filter(|a| a.kind == Kind::Inter && a.on_apex())
        .count();
    assert_eq!(
        inters_at_3, 1,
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
        brain.process_frame(&[Input { dim, bucket: cur, pos: Position::zero() }], Vec::new());
        let dict = brain.get_dictionary_entries();
        if dict.iter().any(|e| !e.def.is_cycle && e.def.rels.len() == 1) {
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
    let (mut brain, dim) = pixel_brain(64);
    let img = grid_inputs(dim, &["WWWW", "WWWW", "WWWW", "WWWW"]);
    brain.process_frame(&img, Vec::new());

    let dict = brain.get_dictionary_entries();
    // Wave 1 creates 1-bead horizontal/vertical bar loop; Wave 2 creates 1-bead block loop over the 4 bars!
    assert!(
        dict.len() >= 2,
        "Frame 1 on 4x4 white square should create row loop + block loop in Step 2b waves; got {:?}",
        dict.iter().map(|e| &e.description).collect::<Vec<_>>()
    );
    assert_eq!(
        brain.last_stats.apex_acts, 1,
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
    let mut brain = Brain::new(14, Policy::all_on(), 1, 1, true);
    let ax = brain.declare_axis("x", 1);
    let ay = brain.declare_axis("y", 1);
    let ch = brain.declare_channel("ring", Some(("sym", 8)), None, &[ax, ay]);
    let dim = brain.channels[ch as usize].event.unwrap();

    let coords = [
        (1, 0, 0), (2, 0, 1), (3, 1, 2), (3, 2, 3),
        (2, 3, 4), (1, 3, 5), (0, 2, 6), (0, 1, 7),
    ];
    let full_ring: Vec<Input> = coords
        .iter()
        .map(|&(x, y, b)| Input { dim, bucket: b, pos: Position::from_slice(&[0, x, y]) })
        .collect();

    for _ in 0..40 {
        brain.reset_context();
        brain.process_frame(&full_ring, Vec::new());
    }
    let dict = brain.get_dictionary_entries();
    let has_closed_loop = dict.iter().any(|e| e.def.is_cycle && e.def.rels.len() == 8);
    assert!(
        has_closed_loop,
        "Chord-free 8-ring should Inline-Merge & close via absorbed edge into an 8-rel closed loop; got {:?}",
        dict.iter().map(|e| &e.description).collect::<Vec<_>>()
    );
    assert_eq!(
        brain.last_stats.apex_acts, 1,
        "Closed 8-ring should compress to 1 single apex Call; dict={:?}",
        dict.iter().map(|e| &e.description).collect::<Vec<_>>()
    );

    // Permanently drop symbol 1 -> loop opens cleanly into an open thread!
    let broken_ring: Vec<Input> = coords
        .iter()
        .filter(|&&(_, _, b)| b != 1)
        .map(|&(x, y, b)| Input { dim, bucket: b, pos: Position::from_slice(&[0, x, y]) })
        .collect();
    for _ in 0..25 {
        brain.reset_context();
        brain.process_frame(&broken_ring, Vec::new());
    }
    let dict_after = brain.get_dictionary_entries();
    assert!(
        !dict_after.iter().any(|e| e.def.is_cycle && e.def.rels.len() >= 7),
        "After permanently breaking one bead of the ring, the closed loop must open; got {:?}",
        dict_after.iter().map(|e| &e.description).collect::<Vec<_>>()
    );

    // Part B: 5x5 white hollow square compresses to 1 apex Call
    let (mut sq_brain, sq_dim) = pixel_brain(32);
    let sq_img = grid_inputs(sq_dim, &["WWWWW", "W...W", "W...W", "W...W", "WWWWW"]);
    for _ in 0..15 {
        sq_brain.reset_context();
        sq_brain.process_frame(&sq_img, Vec::new());
    }
    assert_eq!(
        sq_brain.last_stats.apex_acts, 1,
        "5x5 white hollow square should compress to 1 apex Call; dict={:?}",
        sq_brain.get_dictionary_entries().iter().map(|e| &e.description).collect::<Vec<_>>()
    );
}

#[test]
fn test_stock_associations_no_fake_cycle() {
    let mut brain = Brain::new(64, Policy::all_on(), 1, 1, true);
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
            .map(|&d| Input { dim: d, bucket: 1, pos: Position::zero() })
            .collect();
        brain.process_frame(&inputs, Vec::new());
    }
    let dict = brain.get_dictionary_entries();
    assert!(
        dict.iter().all(|e| !e.def.is_cycle),
        "Guard 1 (offset != 0): association cliques must NEVER close into fake cycles! got {:?}",
        dict.iter().map(|e| &e.description).collect::<Vec<_>>()
    );
    assert_eq!(
        brain.last_stats.apex_acts, 1,
        "All 4 simultaneous stocks should compress into 1 flat open-thread Call! dict={:?}",
        dict.iter().map(|e| &e.description).collect::<Vec<_>>()
    );
}

#[test]
fn test_cut_split_on_broken_interior_relation() {
    let (mut brain, dim) = letter_brain(12);
    let seq = |chars: &str| -> Vec<u32> { chars.chars().map(letter_bucket).collect() };

    // Train `a b c d` repeated cleanly past `H` so `Inline-Merge` (`R54`) flattens into 1 flat 3-rel thread `a->b->c->d`
    for _ in 0..24 {
        brain.reset_context();
        for b in seq("abcd") {
            brain.process_frame(&[Input { dim, bucket: b, pos: Position::zero() }], Vec::new());
        }
    }
    let dict_flat = brain.get_dictionary_entries();
    assert!(
        dict_flat.iter().any(|e| !e.def.is_cycle && e.def.rels.len() == 3),
        "Expected 3-rel flat thread a->b->c->d (via Inline-Merge); got {:?}",
        dict_flat.iter().map(|e| &e.description).collect::<Vec<_>>()
    );

    // Now break interior `b->c` by showing `a b` and `c d` independently (> 2 times)!
    for _ in 0..15 {
        brain.reset_context();
        for b in seq("ab") {
            brain.process_frame(&[Input { dim, bucket: b, pos: Position::zero() }], Vec::new());
        }
        brain.reset_context();
        for b in seq("cd") {
            brain.process_frame(&[Input { dim, bucket: b, pos: Position::zero() }], Vec::new());
        }
    }
    let dict_split = brain.get_dictionary_entries();
    // Both `a->b` and `c->d` should survive as independent 1-relation functions, and the 3-rel `a->b->c->d` should be gone!
    assert!(
        !dict_split.iter().any(|e| e.def.rels.len() == 3),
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
        brain.process_frame(&[Input { dim, bucket: cur, pos: Position::zero() }], Vec::new());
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

    let mut restored = Brain::new(12, Policy::all_on(), 1, 1, false);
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
    let w_orig = brain.process_frame(&[Input { dim, bucket: x, pos: Position::zero() }], Vec::new());
    let w_rest = restored.process_frame(&[Input { dim, bucket: x, pos: Position::zero() }], Vec::new());
    assert_eq!(
        w_rest.iter().find(|w| w.dim == dim).map(|w| w.bucket),
        Some(y),
        "Restored frozen brain should predict y after x"
    );
    assert_eq!(
        w_rest.iter().find(|w| w.dim == dim).map(|w| w.bucket),
        w_orig.iter().find(|w| w.dim == dim).map(|w| w.bucket),
    );
}
