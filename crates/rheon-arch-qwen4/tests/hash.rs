//! The hash of n-gram embeddings against the authors' buffers, recorded by `fixtures/generate.py`: a seed of 7, a prime base of 31,
//! two n-gram layers, rows padded to a multiple of 8.

use rheon_arch_qwen4::{NGramSettings, hash};

const SETTINGS: NGramSettings = NGramSettings {
    layers: Vec::new(),
    embed: 32,
    n: 3,
    tables: 8,
    base: 31,
    divisible: 8,
    seed: 7,
    taps: 4,
    end: 5,
};

/// A layer's multipliers, table sizes and offsets, and its matrix's rows.
type Authors = (Vec<u64>, Vec<u64>, Vec<u64>, usize);

#[test]
fn each_layers_hash_is_the_authors() {
    let authors: [Authors; 2] = [
        (
            vec![
                42_917_992_886_488_129,
                85_710_236_184_368_593,
                33_168_833_300_419_777,
            ],
            vec![
                31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101,
            ],
            vec![
                0, 31, 68, 109, 152, 199, 252, 311, 372, 439, 510, 583, 662, 745, 834, 931,
            ],
            1032,
        ),
        (
            vec![
                97_886_013_503_471_087,
                109_966_809_943_795_323,
                39_918_790_070_470_387,
            ],
            vec![
                103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181,
            ],
            vec![
                0, 103, 210, 319, 432, 559, 690, 827, 966, 1115, 1266, 1423, 1586, 1753, 1926, 2105,
            ],
            2288,
        ),
    ];
    for (at, (multipliers, sizes, offsets, rows)) in authors.into_iter().enumerate() {
        let (ours, padded) = hash(&SETTINGS, 64, at).unwrap();
        assert_eq!(
            (ours.multipliers, ours.sizes, ours.offsets, padded),
            (multipliers, sizes, offsets, rows),
            "{at}"
        );
        assert_eq!(
            (ours.n, ours.tables, ours.fill, ours.stop),
            (3, 8, 5, Some(5))
        );
    }
}

#[test]
fn settings_that_hash_nothing_are_refused() {
    for settings in [
        NGramSettings { n: 1, ..SETTINGS },
        NGramSettings { n: 0, ..SETTINGS },
        NGramSettings {
            divisible: 0,
            ..SETTINGS
        },
        NGramSettings {
            tables: 0,
            ..SETTINGS
        },
    ] {
        assert!(hash(&settings, 64, 0).is_err(), "{settings:?}");
    }
    assert!(hash(&SETTINGS, 64, usize::MAX).is_err());
    let wide = NGramSettings {
        n: 2,
        tables: usize::MAX,
        ..SETTINGS
    };
    assert!(hash(&wide, 64, 0).is_err());
}
