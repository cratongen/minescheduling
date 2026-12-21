//! Shared NumPy and PyO3 FFI conversions.

use std::collections::BTreeMap;

use minescheduling_openpit::BlockInput;
use numpy::ndarray::Dimension;
use numpy::{
    Element, PyArray, PyArray1, PyArray2, PyArrayDyn, PyArrayMethods, PyReadonlyArray,
    PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::{invalid, to_py};

pub(crate) fn wrap<T, W: From<T>>(res: minescheduling_core::Result<T>) -> PyResult<W> {
    res.map(W::from).map_err(to_py)
}

fn freeze<'py, T: Element, D: Dimension>(
    array: Bound<'py, PyArray<T, D>>,
) -> PyResult<Bound<'py, PyArray<T, D>>> {
    // SAFETY: `array` is a freshly created owned NumPy array (or view of one we just created);
    // clearing NPY_ARRAY_WRITEABLE matches NumPy's PyArray_CLEARFLAGS macro.
    unsafe {
        (*array.as_array_ptr()).flags &= !numpy::npyffi::NPY_ARRAY_WRITEABLE;
    }
    Ok(array)
}

pub(crate) fn frozen1<'py, T: Element>(
    py: Python<'py>,
    v: Vec<T>,
) -> PyResult<Bound<'py, PyArray1<T>>> {
    freeze(PyArray1::from_vec(py, v))
}

pub(crate) fn frozen2<'py, T: Element>(
    py: Python<'py>,
    v: Vec<T>,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<T>>> {
    let rows = v.len().checked_div(cols).unwrap_or(0);
    let base = freeze(PyArray1::from_vec(py, v))?;
    freeze(base.reshape([rows, cols])?)
}

pub(crate) fn frozen_nd<'py, T: Element>(
    py: Python<'py>,
    v: Vec<T>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    let base = freeze(PyArray1::from_vec(py, v))?;
    freeze(base.reshape(shape.to_vec())?)
}

pub(crate) fn frozen_coords<'py>(
    py: Python<'py>,
    c: &[[f64; 3]],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    frozen2(py, c.iter().flatten().copied().collect(), 3)
}

pub(crate) fn frozen_pairs<'py, T: Element + From<u32>>(
    py: Python<'py>,
    pairs: &[(u32, u32)],
) -> PyResult<Bound<'py, PyArray2<T>>> {
    frozen2(
        py,
        pairs
            .iter()
            .flat_map(|&(a, b)| [T::from(a), T::from(b)])
            .collect(),
        2,
    )
}

pub(crate) fn frozen_vec1<'py, T: Element + Clone>(
    py: Python<'py>,
    vecs: &[Vec<T>],
) -> PyResult<Vec<Bound<'py, PyArray1<T>>>> {
    vecs.iter().map(|v| frozen1(py, v.clone())).collect()
}

pub(crate) fn frozen_opt_f64<'py, T: Into<f64> + Copy>(
    py: Python<'py>,
    v: &[Option<T>],
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    frozen1(
        py,
        v.iter().map(|x| x.map_or(f64::NAN, Into::into)).collect(),
    )
}

pub(crate) fn set_frozen<'py, T: Element>(
    py: Python<'py>,
    out: &Bound<'py, PyDict>,
    items: impl IntoIterator<Item = (&'static str, Vec<T>)>,
) -> PyResult<()> {
    for (name, values) in items {
        out.set_item(name, frozen1(py, values)?)?;
    }
    Ok(())
}

/// Reads an `(E, 2)` integer array into typed `(T, T)` pairs, optionally validating `< n`.
pub(crate) fn read_arcs<T: TryFrom<i64>>(
    arcs: &PyReadonlyArray2<i64>,
    what: &str,
    bound: Option<usize>,
) -> PyResult<Vec<(T, T)>> {
    let shape = arcs.shape();
    let (rows, cols) = (shape[0], shape[1]);
    if cols != 2 {
        return Err(invalid(format!(
            "{what} must have shape (E, 2); got ({rows}, {cols})"
        )));
    }
    let mut out = Vec::with_capacity(rows);
    let mut push = |r: usize, a: i64, b: i64| -> PyResult<()> {
        if let Some(n) = bound
            && (a < 0 || b < 0 || a as usize >= n || b as usize >= n)
        {
            return Err(invalid(format!(
                "{what} arc {r} = ({a}, {b}) is outside [0, {n})"
            )));
        }
        match (T::try_from(a), T::try_from(b)) {
            (Ok(x), Ok(y)) => {
                out.push((x, y));
                Ok(())
            }
            _ => Err(invalid(format!(
                "{what} arc {r} = ({a}, {b}) is out of range"
            ))),
        }
    };
    if let Ok(slice) = arcs.as_slice() {
        for (r, pair) in slice.chunks_exact(2).enumerate() {
            push(r, pair[0], pair[1])?;
        }
    } else {
        let arr = arcs.as_array();
        for (r, row) in arr.rows().into_iter().enumerate() {
            push(r, row[0], row[1])?;
        }
    }
    Ok(out)
}

pub(crate) fn read_ints_slice<T: TryFrom<i64>>(values: &[i64], what: &str) -> PyResult<Vec<T>> {
    values
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            T::try_from(v).map_err(|_| invalid(format!("{what}[{i}] = {v} is out of range")))
        })
        .collect()
}

pub(crate) fn read_ints<T: TryFrom<i64>>(
    arr: &PyReadonlyArray1<i64>,
    what: &str,
) -> PyResult<Vec<T>> {
    read_ints_slice(arr.as_slice()?, what)
}

pub(crate) fn read_opt_ints<T: TryFrom<i64>>(
    arr: Option<&PyReadonlyArray1<i64>>,
    what: &str,
) -> PyResult<Option<Vec<T>>> {
    arr.map(|a| read_ints(a, what)).transpose()
}

pub(crate) fn opt_vec<T: Element + Clone, D: Dimension>(
    arr: Option<&PyReadonlyArray<'_, T, D>>,
) -> PyResult<Option<Vec<T>>> {
    arr.map(|a| Ok(a.as_slice()?.to_vec())).transpose()
}

pub(crate) fn opt_slice<'a, T: Element, D: Dimension>(
    arr: &'a Option<PyReadonlyArray<'_, T, D>>,
) -> PyResult<Option<&'a [T]>> {
    arr.as_ref().map(|a| Ok(a.as_slice()?)).transpose()
}

pub(crate) fn read_attr_map(
    attributes: &BTreeMap<String, PyReadonlyArray1<f64>>,
) -> PyResult<BTreeMap<String, Vec<f64>>> {
    attributes
        .iter()
        .map(|(k, v)| Ok((k.clone(), v.as_slice()?.to_vec())))
        .collect()
}

pub(crate) fn read_blocks(
    coords: &PyReadonlyArray2<f64>,
    tonnes: &PyReadonlyArray1<f64>,
    attributes: &BTreeMap<String, PyReadonlyArray1<f64>>,
) -> PyResult<BlockInput> {
    let shape = coords.shape();
    if shape[1] != 3 {
        return Err(invalid(format!(
            "coords must have shape (N, 3); got ({}, {})",
            shape[0], shape[1]
        )));
    }
    Ok(BlockInput {
        coords: coords
            .as_slice()?
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect(),
        tonnes: tonnes.as_slice()?.to_vec(),
        attributes: read_attr_map(attributes)?,
    })
}

pub(crate) fn get_attribute<'py>(
    py: Python<'py>,
    attrs: &BTreeMap<String, Vec<f64>>,
    name: &str,
    kind: &str,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    match attrs.get(name) {
        Some(v) => frozen1(py, v.clone()),
        None => Err(crate::raise(
            "MissingColumn",
            format!("the schedule has no {kind} {name:?}"),
        )),
    }
}

pub(crate) trait UnwrapInner: pyo3::PyClass {
    type Inner;
    fn inner(&self) -> &Self::Inner;
}

pub(crate) fn clone_inners<T: UnwrapInner>(items: &[PyRef<'_, T>]) -> Vec<T::Inner>
where
    T::Inner: Clone,
{
    items.iter().map(|x| x.inner().clone()).collect()
}

pub(crate) fn clone_opt_inner<T: UnwrapInner>(item: Option<PyRef<'_, T>>) -> Option<T::Inner>
where
    T::Inner: Clone,
{
    item.map(|x| x.inner().clone())
}
