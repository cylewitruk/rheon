//! Dense experts, plain and escaped, routed on the device: the bytes of the same picks routed on the host.

#![cfg(target_os = "macos")]

use std::{assert_matches, borrow::Cow, cell::Cell, io, ops::Range, sync::Arc};

use half::bf16;
use rheon_backend_metal::Backend;
use rheon_core::{
    Backend as _, CombineOrder, Completion as _, DType, Dense, DenseEncoding, DenseLayout, Error,
    ExpertKey, ExpertStore as _, Picks, Priority, Queue as _, RecordLayout, Records, Result,
    RouteRow, Routing, WeightArithmetic::Stored, encode_record,
};
use rheon_experts::{OnDemand, Reader, Resident};
use rheon_layers::{
    ffn::SwigluParams,
    moe::{MoeBlock, MoeEarly, MoeRouted, Normalize, RouterParams, Swiglu, request, swiglu_shapes},
};
use rheon_testing::{
    cause,
    device::output_over as run,
    values::{bytes, rows_view as view},
};

use experts::{ORDERS, choices, key, one_each, params, three_each, written};

mod experts;

/// Failure produced by this test fixture.
#[derive(Debug, thiserror::Error)]
enum FixtureError {
    /// The requested expert is absent.
    #[error("no such expert")]
    Expert,
    /// The requested part is absent.
    #[error("no such part")]
    Part,
}

/// Experts each with a layout of its own: dense `bf16` ones, plain or escaped, their escape counts differing.
#[derive(Clone)]
struct Each {
    layouts: Vec<RecordLayout<DenseLayout>>,
    records: Vec<Vec<u8>>,
}

impl Each {
    /// Four experts of dense `bf16` matrices, as `params` shapes them, escaped if `escaped` (each its own number of rare exponents).
    fn dense(params: &SwigluParams, escaped: bool) -> Self {
        let plain = DenseLayout::Plain(DType::BF16);
        let layout = RecordLayout::new(swiglu_shapes(params).map(|[r, c]| (r, c, plain))).unwrap();
        let (mut layouts, mut records) = (Vec::new(), Vec::new());
        for expert in 0..4_u32 {
            // Each matrix of its own values: gate and up differ.
            let parts: Vec<Vec<u8>> =
                (layout.matrices().iter().flat_map(|m| &m.parts).zip(0_u32..))
                    .map(|(part, matrix)| {
                        let count = u32::try_from(part.desc.numel()).unwrap();
                        (0..count)
                            .flat_map(|at| {
                                let seed = at * 37 + expert * 101 + matrix * 211;
                                let v = f32::from(u16::try_from(seed % 997).unwrap()) / 997.0 - 0.5;
                                let rare = at % (13 + expert) == 2;
                                bf16::from_f32(if rare { v * 1e-9 } else { v }).to_le_bytes()
                            })
                            .collect()
                    })
                    .collect();
            let record = layout.pack(parts.iter().map(Vec::as_slice)).unwrap();
            if escaped {
                let (layout, record) = encode_record(&layout, &record, &DenseEncoding::Escaped)
                    .unwrap()
                    .unwrap();
                layouts.push(layout);
                records.push(record);
            } else {
                layouts.push(layout.clone());
                records.push(record);
            }
        }
        Self { layouts, records }
    }
}

impl Records<DenseLayout> for Each {
    fn of(&self, key: ExpertKey) -> Result<&RecordLayout<DenseLayout>> {
        self.layouts
            .get(usize::from(key.expert))
            .ok_or(Error::request(FixtureError::Expert))
    }

    fn layouts(&self) -> &[RecordLayout<DenseLayout>] {
        &self.layouts
    }
}

impl Reader for Each {
    fn size(&self) -> usize {
        self.records.iter().map(Vec::len).max().unwrap_or(0)
    }

    fn parts(&self, key: ExpertKey) -> Result<Vec<Range<usize>>> {
        Ok(self
            .of(key)?
            .parts()
            .map(|part| part.range.clone())
            .collect())
    }

    fn read(&self, key: ExpertKey, part: usize) -> Result<Cow<'_, [u8]>> {
        let range = self
            .parts(key)?
            .get(part)
            .cloned()
            .ok_or(Error::request(FixtureError::Part))?;
        Ok(Cow::Borrowed(&self.records[usize::from(key.expert)][range]))
    }
}

/// A source that becomes unavailable between lease validation and matrix lookup.
struct Once<'a> {
    /// Valid layouts for the initial check.
    records: &'a Each,
    /// Whether the lookup has already succeeded.
    used: Cell<bool>,
}

impl Records<DenseLayout> for Once<'_> {
    fn of(&self, key: ExpertKey) -> Result<&RecordLayout<DenseLayout>> {
        if self.used.replace(true) {
            return Err(Error::capability(io::Error::from(
                io::ErrorKind::Unsupported,
            )));
        }
        self.records.of(key)
    }

    fn layouts(&self) -> &[RecordLayout<DenseLayout>] {
        self.records.layouts()
    }
}

/// Only an unsupported matrix can decline a table. A later bad record must still fail.
#[test]
fn a_refused_matrix_does_not_hide_record_errors() {
    let backend = Backend::new().unwrap();
    let params = params(DType::BF16, 128, 256, None);
    let mut each = Each::dense(&params, false);
    let single = Resident::load(&backend, &each, [key(0)]).unwrap();
    let lookup = Once {
        records: &each,
        used: Cell::new(false),
    };
    let result = MoeRouted::<Swiglu, Dense>::list(
        &backend,
        &params,
        &lookup,
        1,
        single.stay(0).unwrap(),
        None,
    );
    let error = result.unwrap_err();
    assert_matches!(&error, Error::Capability(_));
    assert_eq!(
        cause::<io::Error>(&error).kind(),
        io::ErrorKind::Unsupported
    );

    // F16 takes the same space as BF16 but cannot be read by the Metal dense kernel.
    each.layouts[0] = RecordLayout::new(
        swiglu_shapes(&params).map(|[r, c]| (r, c, DenseLayout::Plain(DType::F16))),
    )
    .unwrap();
    let store = Resident::load(&backend, &each, (0..2).map(key)).unwrap();
    let list = |records: &Each| {
        MoeRouted::<Swiglu, Dense>::list(
            &backend,
            &params,
            records,
            2,
            store.stay(0).unwrap(),
            None,
        )
    };
    let declined = list(&each).unwrap();
    assert!(!MoeRouted::<Swiglu, Dense>::takes(
        &backend,
        &declined,
        &choices(Stored)
    ));
    drop(declined);

    each.layouts[1] = RecordLayout::new([(1, 1, DenseLayout::Plain(DType::BF16))]).unwrap();
    assert_matches!(list(&each), Err(Error::Mismatch(_)));
}

/// Dense experts, plain and escaped with their own escape counts, routed on the device give the bytes of the same picks routed on the
/// host: an id repeated across rows, several in a row, both combine orders; an early route of an expert that isn't listed gives zeros.
#[test]
fn dense_experts_routed_on_the_device_are_those_of_a_route_on_the_host() {
    let backend = Backend::new().unwrap();
    let params = params(DType::BF16, 128, 256, None);
    for escaped in [false, true] {
        let each = Arc::new(Each::dense(&params, escaped));
        let layouts: Vec<_> = each.layouts.iter().map(RecordLayout::size).collect();
        if escaped {
            assert!(
                layouts.windows(2).any(|pair| pair[0] != pair[1])
                    || each.layouts.windows(2).any(|pair| pair[0] != pair[1])
            );
        }
        let store = Resident::load(&backend, &*each, (0..4).map(key)).unwrap();
        let list = MoeRouted::<Swiglu, Dense>::list(
            &backend,
            &params,
            &*each,
            4,
            store.stay(0).unwrap(),
            None,
        )
        .unwrap();
        let list = Arc::new(list);
        assert!(
            MoeRouted::<Swiglu, Dense>::takes(&backend, &list, &choices(Stored)),
            "escaped {escaped}"
        );
        for rows in [1, 5, 33] {
            let values = (0..rows * params.hidden)
                .map(|at| f32::from(u16::try_from(at * 7919 % 1009).unwrap()) / 1009.0 - 0.5);
            let x = bytes(DType::BF16, &values.collect::<Vec<_>>());
            let x = view(DType::BF16, rows, &x);
            for order in ORDERS {
                let route = three_each(rows, order);
                let (picks, x_) = (written(&backend, &route), backend.upload(&x).unwrap());
                let router = RouterParams {
                    dtype: params.dtype,
                    hidden: params.hidden,
                    experts: 4,
                    top: 3,
                    normalize: Normalize::Several,
                    scale: 1.0,
                    order,
                };
                let got = run(&backend, &params.rows(rows), 0xee, |batch, out| {
                    MoeRouted::<Swiglu, Dense>::moe_routed(
                        &backend,
                        batch,
                        &params,
                        &list,
                        &choices(Stored),
                        &router,
                        &picks,
                        &x_,
                        out,
                    )
                });
                // On the host: the same picks, gathered.
                let host = OnDemand::new(Arc::new(backend.clone()), 4, (*each).clone()).unwrap();
                let experts = request(&host, 0, &Picks::all(&route), Priority::Demand).unwrap();
                let want = run(&backend, &params.rows(rows), 0x11, |batch, out| {
                    MoeBlock::<Swiglu, Dense>::moe_block(
                        &backend,
                        batch,
                        &params,
                        &*each,
                        &choices(Stored),
                        &x_,
                        &route,
                        experts,
                        out,
                    )
                });
                assert_eq!(got, want, "escaped {escaped}, {rows} rows, {order:?}");
            }
        }
    }
}

/// A layer of plain and escaped experts isn't routed on the device, so it lands; a full route picking an expert that isn't listed
/// fails its batch.
#[test]
fn mixed_dense_layers_land_and_a_full_route_needs_every_expert() {
    let backend = Backend::new().unwrap();
    let params = params(DType::BF16, 128, 256, None);
    let (plain, escaped) = (Each::dense(&params, false), Each::dense(&params, true));
    let mixed = Each {
        layouts: [&plain.layouts[..2], &escaped.layouts[2..]].concat(),
        records: [&plain.records[..2], &escaped.records[2..]].concat(),
    };
    let store = Resident::load(&backend, &mixed, (0..4).map(key)).unwrap();
    let list = MoeRouted::<Swiglu, Dense>::list(
        &backend,
        &params,
        &mixed,
        4,
        store.stay(0).unwrap(),
        None,
    )
    .unwrap();
    assert!(!MoeRouted::<Swiglu, Dense>::takes(
        &backend,
        &list,
        &choices(Stored)
    ));
    // Experts 0 to 2 listed, a route that picks 3.
    let store = Resident::load(&backend, &escaped, (0..3).map(key)).unwrap();
    let list = Arc::new(
        MoeRouted::<Swiglu, Dense>::list(
            &backend,
            &params,
            &escaped,
            4,
            store.stay(0).unwrap(),
            None,
        )
        .unwrap(),
    );
    let route = one_each(&[3]);
    let picks = written(&backend, &route);
    let x = backend
        .upload(&view(DType::BF16, 1, &vec![0; params.hidden * 2]))
        .unwrap();
    let router = RouterParams {
        dtype: params.dtype,
        hidden: params.hidden,
        experts: 4,
        top: 1,
        normalize: Normalize::Several,
        scale: 1.0,
        order: CombineOrder::Pick,
    };
    let queue = backend.new_queue().unwrap();
    let mut out = backend.alloc(&params.rows(1)).unwrap();
    let mut batch = queue.batch();
    MoeRouted::<Swiglu, Dense>::moe_routed(
        &backend,
        &mut batch,
        &params,
        &list,
        &choices(Stored),
        &router,
        &picks,
        &x,
        &mut out,
    )
    .unwrap();
    assert!(queue.commit(batch).wait_host().is_err());
}

/// An early route's picks of an expert that isn't listed give exact zeros, and those of listed ones their outputs, for plain and
/// escaped dense experts and a plain width that leaves a partial tile of outputs.
#[test]
fn an_early_route_of_dense_experts_gives_zeros_for_absent_ones() {
    let backend = Backend::new().unwrap();
    for (params, escaped) in [
        (params(DType::BF16, 128, 256, None), false),
        (params(DType::BF16, 128, 256, None), true),
        (params(DType::BF16, 128, 200, None), false),
    ] {
        let each = Each::dense(&params, escaped);
        let early = |listed: u16| {
            let store = Resident::load(&backend, &each, (0..listed).map(key)).unwrap();
            let list = MoeRouted::<Swiglu, Dense>::list(
                &backend,
                &params,
                &each,
                4,
                store.stay(0).unwrap(),
                None,
            )
            .unwrap();
            let list = Arc::new(list);
            let route = Routing {
                rows: vec![
                    RouteRow {
                        ids: vec![0, 3],
                        weights: vec![0.5, 0.5]
                    };
                    2
                ],
                order: CombineOrder::Pick,
            };
            let picks = written(&backend, &route);
            let values: Vec<f32> = (0..2 * params.hidden)
                .map(|at| f32::from(u16::try_from(at % 97).unwrap()) / 97.0 - 0.5)
                .collect();
            let x = backend
                .upload(&view(DType::BF16, 2, &bytes(DType::BF16, &values)))
                .unwrap();
            let router = RouterParams {
                dtype: params.dtype,
                hidden: params.hidden,
                experts: 4,
                top: 2,
                normalize: Normalize::Several,
                scale: 1.0,
                order: CombineOrder::Pick,
            };
            run(&backend, &params.rows(4), 0xee, |batch, out| {
                MoeEarly::<Swiglu, Dense>::moe_early(
                    &backend,
                    batch,
                    &params,
                    &list,
                    &choices(Stored),
                    &router,
                    &picks,
                    &x,
                    out,
                )
            })
        };
        let (some, all) = (early(3), early(4));
        let row = params.hidden * 2;
        for pick in 0..4 {
            let got = &some[pick * row..][..row];
            if pick % 2 == 0 {
                assert_eq!(got, &all[pick * row..][..row], "{escaped}, pick {pick}");
            } else {
                assert!(got.iter().all(|&b| b == 0), "{escaped}, pick {pick}");
            }
        }
    }
}
