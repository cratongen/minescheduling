//! Block-major realization sources streamed in chunks of consecutive units.

use minescheduling_core::Result;
use minescheduling_core::error::{check_len, invalid};
use rayon::prelude::*;

/// Realizations of a run of consecutive units. Per-scenario arrays are block-major:
/// the value of local unit `u` in scenario `s` sits at `u * num_scenarios + s`.
#[derive(Clone, Copy, Debug)]
pub struct RealizationChunkView<'a> {
    pub first_unit: usize,
    pub num_units: usize,
    pub num_scenarios: usize,
    /// Length `num_units` (the same tonnes in every scenario) or `num_units * S`.
    pub tonnes: &'a [f64],
    /// One slice per attribute of the source, in the source's attribute order.
    pub attributes: &'a [&'a [f64]],
    /// Categorical domain codes, length `num_units * S`; -1 is missing.
    pub domains: Option<&'a [i32]>,
    /// Set when the material of each unit was routed below the unit (reblocked SMUs). The
    /// scheduler then reads tonnes, attribute mass and value from here, and `tonnes` and
    /// `attributes` hold the unit totals and mean grades.
    pub routed: Option<RoutedView<'a>>,
}

/// Units already routed per SMU and scenario: one unit can feed several destinations.
#[derive(Clone, Copy, Debug)]
pub struct RoutedView<'a> {
    /// Tonnes to destination `d`, at `(u * S + s) * D + d`.
    pub tonnes: &'a [f64],
    /// Tonnes times attribute `a` (in the source's attribute order) to destination `d`, at
    /// `((u * S + s) * D + d) * A + a`.
    pub metal: &'a [f64],
    /// Undiscounted value, at `u * S + s`.
    pub value: &'a [f64],
}

impl RealizationChunkView<'_> {
    pub fn tonnes(&self, u: usize, s: usize) -> f64 {
        if self.tonnes.len() == self.num_units {
            self.tonnes[u]
        } else {
            self.tonnes[u * self.num_scenarios + s]
        }
    }
}

/// A source of equally indexed realizations that the scheduler reads in one sequential pass
/// per use, so no more than one chunk of realizations needs to be in memory at a time.
pub trait ChunkedRealizationSource: Sync {
    fn num_units(&self) -> usize;
    fn num_scenarios(&self) -> usize;
    fn attribute_names(&self) -> &[String];
    /// Calls `f` on consecutive chunks that cover units `0..num_units` in order. A source may
    /// ignore `chunk_units` and choose its own chunk sizes.
    fn for_each_chunk(
        &self,
        chunk_units: usize,
        f: &mut dyn FnMut(RealizationChunkView<'_>) -> Result<()>,
    ) -> Result<()>;
}

/// Realizations held in caller-owned block-major arrays.
pub struct DenseRealizations<'a> {
    num_units: usize,
    num_scenarios: usize,
    tonnes: &'a [f64],
    names: Vec<String>,
    attributes: Vec<&'a [f64]>,
    domains: Option<&'a [i32]>,
}

impl<'a> DenseRealizations<'a> {
    pub fn new(
        num_units: usize,
        num_scenarios: usize,
        tonnes: &'a [f64],
        attributes: Vec<(String, &'a [f64])>,
        domains: Option<&'a [i32]>,
    ) -> Result<Self> {
        let cells = num_units
            .checked_mul(num_scenarios)
            .ok_or_else(|| invalid("num_units * num_scenarios overflows"))?;
        if tonnes.len() != num_units && tonnes.len() != cells {
            return Err(invalid(format!(
                "tonnes has {} values; pass {num_units} (one per unit) or {cells} (units x scenarios)",
                tonnes.len()
            )));
        }
        for (name, values) in &attributes {
            check_len(
                values.len(),
                cells,
                &format!(
                    "realizations of {name:?} ({num_units} units x {num_scenarios} scenarios)"
                ),
            )?;
        }
        if let Some(d) = domains {
            check_len(
                d.len(),
                cells,
                &format!("domains ({num_units} units x {num_scenarios} scenarios)"),
            )?;
        }
        let (names, attributes) = attributes.into_iter().unzip();
        Ok(Self {
            num_units,
            num_scenarios,
            tonnes,
            names,
            attributes,
            domains,
        })
    }
}

impl ChunkedRealizationSource for DenseRealizations<'_> {
    fn num_units(&self) -> usize {
        self.num_units
    }

    fn num_scenarios(&self) -> usize {
        self.num_scenarios
    }

    fn attribute_names(&self) -> &[String] {
        &self.names
    }

    fn for_each_chunk(
        &self,
        chunk_units: usize,
        f: &mut dyn FnMut(RealizationChunkView<'_>) -> Result<()>,
    ) -> Result<()> {
        let (n, s) = (self.num_units, self.num_scenarios);
        let step = chunk_units.max(1);
        let per_scenario_tonnes = self.tonnes.len() != n;
        let mut slices: Vec<&[f64]> = Vec::with_capacity(self.attributes.len());
        let mut first = 0;
        while first < n {
            let end = (first + step).min(n);
            slices.clear();
            slices.extend(self.attributes.iter().map(|a| &a[first * s..end * s]));
            let tonnes = if per_scenario_tonnes {
                &self.tonnes[first * s..end * s]
            } else {
                &self.tonnes[first..end]
            };
            f(RealizationChunkView {
                first_unit: first,
                num_units: end - first,
                num_scenarios: s,
                tonnes,
                attributes: &slices,
                domains: self.domains.map(|d| &d[first * s..end * s]),
                routed: None,
            })?;
            first = end;
        }
        Ok(())
    }
}

/// The scenarios `keep` of another source, in that order.
pub struct ScenarioSubset<'a> {
    inner: &'a dyn ChunkedRealizationSource,
    keep: Vec<usize>,
}

impl<'a> ScenarioSubset<'a> {
    /// Fails on an empty, repeated, or out-of-range scenario index.
    pub fn new(inner: &'a dyn ChunkedRealizationSource, keep: Vec<usize>) -> Result<Self> {
        let s = inner.num_scenarios();
        if keep.is_empty() {
            return Err(invalid("scenarios needs at least one scenario index"));
        }
        for (i, &k) in keep.iter().enumerate() {
            if k >= s {
                return Err(invalid(format!("scenarios[{i}] = {k} is outside [0, {s})")));
            }
            if keep[..i].contains(&k) {
                return Err(invalid(format!("scenarios names scenario {k} twice")));
            }
        }
        Ok(Self { inner, keep })
    }
}

impl ChunkedRealizationSource for ScenarioSubset<'_> {
    fn num_units(&self) -> usize {
        self.inner.num_units()
    }

    fn num_scenarios(&self) -> usize {
        self.keep.len()
    }

    fn attribute_names(&self) -> &[String] {
        self.inner.attribute_names()
    }

    fn for_each_chunk(
        &self,
        chunk_units: usize,
        f: &mut dyn FnMut(RealizationChunkView<'_>) -> Result<()>,
    ) -> Result<()> {
        let s_in = self.inner.num_scenarios();
        let keep = &self.keep;
        let k_len = keep.len();
        let na = self.attribute_names().len();
        let mut tonnes = Vec::new();
        let mut attrs: Vec<Vec<f64>> = vec![Vec::new(); na];
        let mut domains = Vec::new();
        // `stream` checks the lengths of the inner chunks before they are indexed here.
        stream(self.inner, chunk_units, &mut |view| {
            if view.routed.is_some() {
                return Err(invalid(
                    "scenario subsets of reblocked units are not supported",
                ));
            }
            let n = view.num_units;
            fn pick<T: Copy + Send + Sync>(
                src: &[T],
                n: usize,
                s_in: usize,
                keep: &[usize],
                out: &mut Vec<T>,
                default_val: T,
            ) {
                let k_len = keep.len();
                let need = n * k_len;
                if out.len() < need {
                    out.resize(need, default_val);
                } else {
                    out.truncate(need);
                }
                if need >= 4096 {
                    out.par_chunks_exact_mut(k_len)
                        .enumerate()
                        .for_each(|(u, dst)| {
                            let row = &src[u * s_in..];
                            for (dst_slot, &k) in dst.iter_mut().zip(keep) {
                                *dst_slot = row[k];
                            }
                        });
                } else {
                    for (u, dst) in out.chunks_exact_mut(k_len).enumerate() {
                        let row = &src[u * s_in..];
                        for (dst_slot, &k) in dst.iter_mut().zip(keep) {
                            *dst_slot = row[k];
                        }
                    }
                }
            }
            let per_scenario = view.tonnes.len() != n;
            if per_scenario {
                pick(view.tonnes, n, s_in, keep, &mut tonnes, 0.0);
            }
            for (out, src) in attrs.iter_mut().zip(view.attributes) {
                pick(src, n, s_in, keep, out, 0.0);
            }
            if let Some(d) = view.domains {
                pick(d, n, s_in, keep, &mut domains, 0);
            }
            let mut slices_stack = [&[][..]; 8];
            let slices_heap: Vec<&[f64]>;
            let slices: &[&[f64]] = if na <= 8 {
                for (dst, src) in slices_stack.iter_mut().zip(&attrs) {
                    *dst = src.as_slice();
                }
                &slices_stack[..na]
            } else {
                slices_heap = attrs.iter().map(Vec::as_slice).collect();
                &slices_heap
            };
            f(RealizationChunkView {
                first_unit: view.first_unit,
                num_units: n,
                num_scenarios: k_len,
                tonnes: if per_scenario { &tonnes } else { view.tonnes },
                attributes: slices,
                domains: view.domains.map(|_| domains.as_slice()),
                routed: None,
            })
        })
    }
}

/// Streams `source`, checking that its chunks are consecutive, cover every unit once, and have
/// consistent array lengths before `f` sees them.
pub fn stream(
    source: &dyn ChunkedRealizationSource,
    chunk_units: usize,
    f: &mut dyn FnMut(RealizationChunkView<'_>) -> Result<()>,
) -> Result<()> {
    let (n, s) = (source.num_units(), source.num_scenarios());
    let na = source.attribute_names().len();
    let mut next = 0usize;
    let mut domains_seen: Option<bool> = None;
    source.for_each_chunk(chunk_units, &mut |view| {
        let bad = |m: String| Err(invalid(m));
        if view.first_unit != next {
            return bad(format!(
                "a realization chunk starts at unit {}; the next unit is {next}",
                view.first_unit
            ));
        }
        if view.num_scenarios != s {
            return bad(format!(
                "a realization chunk has {} scenarios; the run has {s}",
                view.num_scenarios
            ));
        }
        let cells = view.num_units * s;
        if view.num_units == 0 || view.first_unit + view.num_units > n {
            return bad(format!(
                "a realization chunk covers units {}..{}; the run has {n} units",
                view.first_unit,
                view.first_unit + view.num_units
            ));
        }
        if view.tonnes.len() != view.num_units && view.tonnes.len() != cells {
            return bad(format!(
                "chunk at unit {} has {} tonnes for {} units and {s} scenarios",
                view.first_unit,
                view.tonnes.len(),
                view.num_units
            ));
        }
        if view.attributes.len() != na || view.attributes.iter().any(|a| a.len() != cells) {
            return bad(format!(
                "chunk at unit {} needs {na} attribute arrays of {cells} values",
                view.first_unit
            ));
        }
        if let Some(d) = view.domains {
            check_len(
                d.len(),
                cells,
                &format!("chunk at unit {} domain codes", view.first_unit),
            )?;
        }
        let has = view.domains.is_some();
        if *domains_seen.get_or_insert(has) != has {
            return bad("some realization chunks carry domains and others do not".into());
        }
        next += view.num_units;
        f(view)
    })?;
    if next != n {
        return Err(invalid(format!(
            "the realization chunks cover {next} of {n} units"
        )));
    }
    Ok(())
}
