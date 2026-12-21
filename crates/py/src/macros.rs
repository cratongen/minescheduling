//! Declarative macros for PyO3 wrapper classes, getters, and module registration.

macro_rules! register_module {
    (classes: [$($c:ty),* $(,)?], fns: [$($f:ident),* $(,)?]) => {
        pub fn register(m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
            $(m.add_class::<$c>()?;)*
            $(m.add_function(pyo3::wrap_pyfunction!($f, m)?)?;)*
            Ok(())
        }
    };
}

macro_rules! py_class {
    ($py:ident, $name:literal, $inner:ty, { $($body:tt)* }) => {
        #[pyo3::pyclass(module = "minescheduling", name = $name, frozen)]
        pub struct $py {
            pub(crate) inner: $inner,
        }
        py_methods!($py ($inner) { $($body)* });
    };
}

macro_rules! py_methods {
    ($py:ident ($inner:ty) { $($body:tt)* }) => {
        impl From<$inner> for $py {
            fn from(inner: $inner) -> Self { Self { inner } }
        }
        impl crate::convert::UnwrapInner for $py {
            type Inner = $inner;
            fn inner(&self) -> &Self::Inner { &self.inner }
        }
        __py_acc! { @clauses $py, $inner, [] $($body)* }
    };
}

macro_rules! __py_acc {
    (@clauses $py:ident, $inner:ty, [$($acc:tt)*]) => {
        #[pyo3::pymethods]
        impl $py { $($acc)* }
    };
    (@clauses $py:ident, $inner:ty, [$($acc:tt)*] getters { $($g:tt)* } $($rest:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)*], ($($rest)*) $($g)* }
    };
    (@clauses $py:ident, $inner:ty, [$($acc:tt)*] attr($($p:ident).+, $kind:literal); $($rest:tt)*) => {
        __py_acc! { @clauses $py, $inner, [$($acc)*
            fn attribute<'py>(&self, py: pyo3::Python<'py>, name: &str) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray1<f64>>> {
                crate::convert::get_attribute(py, &self.inner.$($p).+, name, $kind)
            }
        ] $($rest)* }
    };
    (@clauses $py:ident, $inner:ty, [$($acc:tt)*] verify($m:ident); $($rest:tt)*) => {
        __py_acc! { @clauses $py, $inner, [$($acc)* fn $m(&self, py: pyo3::Python<'_>) -> pyo3::PyResult<f64> { py.detach(|| self.inner.$m()).map_err(crate::to_py) }] $($rest)* }
    };
    (@clauses $py:ident, $inner:ty, [$($acc:tt)*] std($json:ident, $eq:ident); $($rest:tt)*) => {
        __py_acc! { @clauses $py, $inner, [$($acc)*] json($json); eq($eq); $($rest)* }
    };
    (@clauses $py:ident, $inner:ty, [$($acc:tt)*] json(inner); $($rest:tt)*) => {
        __py_acc! { @clauses $py, $inner, [$($acc)*] json(inner, data); $($rest)* }
    };
    (@clauses $py:ident, $inner:ty, [$($acc:tt)*] json(inner_text); $($rest:tt)*) => {
        __py_acc! { @clauses $py, $inner, [$($acc)*] json(inner, text); $($rest)* }
    };
    (@clauses $py:ident, $inner:ty, [$($acc:tt)*] json(inner, $p:ident); $($rest:tt)*) => {
        __py_acc! { @clauses $py, $inner, [$($acc)*
            fn to_json(&self, py: pyo3::Python<'_>) -> pyo3::PyResult<String> { py.detach(|| self.inner.to_json()).map_err(crate::to_py) }
            #[staticmethod]
            fn from_json(py: pyo3::Python<'_>, $p: &str) -> pyo3::PyResult<Self> { crate::convert::wrap(py.detach(|| <$inner>::from_json($p))) }
        ] $($rest)* }
    };
    (@clauses $py:ident, $inner:ty, [$($acc:tt)*] json(serde_validate); $($rest:tt)*) => {
        __py_acc! { @clauses $py, $inner, [$($acc)*
            fn to_json(&self, py: pyo3::Python<'_>) -> pyo3::PyResult<String> { py.detach(|| serde_json::to_string(&self.inner)).map_err(crate::invalid) }
            #[staticmethod]
            fn from_json(py: pyo3::Python<'_>, data: &str) -> pyo3::PyResult<Self> {
                let inner: $inner = py.detach(|| serde_json::from_str(data)).map_err(crate::invalid)?;
                py.detach(|| inner.validate()).map_err(crate::to_py)?;
                Ok(Self { inner })
            }
        ] $($rest)* }
    };
    (@clauses $py:ident, $inner:ty, [$($acc:tt)*] eq(direct); $($rest:tt)*) => {
        __py_acc! { @clauses $py, $inner, [$($acc)*
            fn __eq__(&self, other: &pyo3::Bound<'_, pyo3::PyAny>) -> bool { other.cast::<Self>().is_ok_and(|o| o.get().inner == self.inner) }
        ] $($rest)* }
    };
    (@clauses $py:ident, $inner:ty, [$($acc:tt)*] eq(json); $($rest:tt)*) => {
        __py_acc! { @clauses $py, $inner, [$($acc)*
            fn __eq__(&self, other: &pyo3::Bound<'_, pyo3::PyAny>) -> bool {
                other.cast::<Self>().is_ok_and(|o| matches!((o.get().inner.to_json(), self.inner.to_json()), (Ok(a), Ok(b)) if a == b))
            }
        ] $($rest)* }
    };
    (@clauses $py:ident, $inner:ty, [$($acc:tt)*] eq(or_json); $($rest:tt)*) => {
        __py_acc! { @clauses $py, $inner, [$($acc)*
            fn __eq__(&self, other: &pyo3::Bound<'_, pyo3::PyAny>) -> bool {
                other.cast::<Self>().is_ok_and(|o| {
                    let o = o.get();
                    o.inner == self.inner
                        || matches!((o.inner.to_json(), self.inner.to_json()), (Ok(a), Ok(b)) if a == b)
                })
            }
        ] $($rest)* }
    };
    (@clauses $py:ident, $inner:ty, [$($acc:tt)*] extra { $($items:tt)* } $($rest:tt)*) => {
        __py_acc! { @clauses $py, $inner, [$($acc)* $($items)*] $($rest)* }
    };

    // ---- Getter muncher ----
    (@g $py:ident, $inner:ty, [$($acc:tt)*], ($($rest:tt)*)) => { __py_acc! { @clauses $py, $inner, [$($acc)*] $($rest)* } };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt copy $n:ident ($($p:ident).+) -> $t:ty; $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n(&self) -> $t { self.inner.$($p).+ }], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt copy $t:ty { $($n:ident),+ $(,)? } $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* $(#[getter] fn $n(&self) -> $t { self.inner.$n })*], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt call $t:ty { $($n:ident),+ $(,)? } $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* $(#[getter] fn $n(&self) -> $t { self.inner.$n() })*], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt clone $n:ident ($($p:ident).+) -> $t:ty; $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n(&self) -> $t { self.inner.$($p).+.clone() }], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt clone $t:ty { $($n:ident),+ $(,)? } $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* $(#[getter] fn $n(&self) -> $t { self.inner.$n.clone() })*], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt into $n:ident ($($p:ident).+) -> $t:ty; $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n(&self) -> $t { self.inner.$($p).+.into() }], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt into $t:ty { $($n:ident),+ $(,)? } $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* $(#[getter] fn $n(&self) -> $t { self.inner.$n.into() })*], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt opt_nan $n:ident ($($p:ident).+); $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n(&self) -> f64 { self.inner.$($p).+.unwrap_or(f64::NAN) }], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt opt_nan { $($n:ident),+ $(,)? } $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* $(#[getter] fn $n(&self) -> f64 { self.inner.$n.unwrap_or(f64::NAN) })*], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt opt_nan_call $n:ident ($($p:ident).+); $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n(&self) -> f64 { self.inner.$($p).+().unwrap_or(f64::NAN) }], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt str_ref { $($n:ident),+ $(,)? } $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* $(#[getter] fn $n(&self) -> &'static str { self.inner.$n.as_str() })*], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt wrap $n:ident ($o:ident); $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n(&self) -> $o { $o { inner: self.inner.$n.clone() } }], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt wrap $n:ident ($o:ident, $($p:ident).+); $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n(&self) -> $o { $o { inner: self.inner.$($p).+.clone() } }], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt wrap_opt $n:ident ($o:ident); $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n(&self) -> Option<$o> { self.inner.$n.clone().map(Into::into) }], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt wrap_opt $n:ident ($o:ident, $($p:ident).+); $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n(&self) -> Option<$o> { self.inner.$($p).+.clone().map(Into::into) }], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt wrap_vec $n:ident ($o:ident); $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n(&self) -> Vec<$o> { self.inner.$n.iter().cloned().map(Into::into).collect() }], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt wrap_vec $n:ident ($o:ident, $($p:ident).+); $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n(&self) -> Vec<$o> { self.inner.$($p).+.iter().cloned().map(Into::into).collect() }], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt arr1 $n:ident ($($p:ident).+) -> $t:ty; $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n<'py>(&self, py: pyo3::Python<'py>) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray1<$t>>> { crate::convert::frozen1(py, self.inner.$($p).+.clone()) }], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt arr1 $t:ty { $($n:ident),+ $(,)? } $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* $(#[getter] fn $n<'py>(&self, py: pyo3::Python<'py>) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray1<$t>>> { crate::convert::frozen1(py, self.inner.$n.clone()) })*], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt arr1_call $t:ty { $($n:ident),+ $(,)? } $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* $(#[getter] fn $n<'py>(&self, py: pyo3::Python<'py>) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray1<$t>>> { crate::convert::frozen1(py, self.inner.$n()) })*], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt arr1_map $n:ident (|$s:ident| $e:expr) -> $t:ty; $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n<'py>(&self, py: pyo3::Python<'py>) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray1<$t>>> { let $s = &self.inner; crate::convert::frozen1(py, $e) }], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt arr1_nan { $($n:ident),+ $(,)? } $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* $(#[getter] fn $n<'py>(&self, py: pyo3::Python<'py>) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray1<f64>>> { crate::convert::frozen_opt_f64(py, &self.inner.$n) })*], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt arr_vec1 $t:ty { $($n:ident),+ $(,)? } $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* $(#[getter] fn $n<'py>(&self, py: pyo3::Python<'py>) -> pyo3::PyResult<Vec<pyo3::Bound<'py, numpy::PyArray1<$t>>>> { crate::convert::frozen_vec1(py, &self.inner.$n) })*], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt coords $n:ident ($($p:ident).+); $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n<'py>(&self, py: pyo3::Python<'py>) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray2<f64>>> { crate::convert::frozen_coords(py, &self.inner.$($p).+) }], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt pairs $n:ident ($($p:ident).+) -> $t:ty; $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n<'py>(&self, py: pyo3::Python<'py>) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray2<$t>>> { crate::convert::frozen_pairs::<$t>(py, &self.inner.$($p).+) }], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt arr2 $n:ident (|$s:ident| $e:expr, $c:expr) -> $t:ty; $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n<'py>(&self, py: pyo3::Python<'py>) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArray2<$t>>> { let $s = &self.inner; crate::convert::frozen2(py, $e, $c) }], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt arr_nd $n:ident (|$s:ident| $e:expr, $sh:expr) -> $t:ty; $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n<'py>(&self, py: pyo3::Python<'py>) -> pyo3::PyResult<pyo3::Bound<'py, numpy::PyArrayDyn<$t>>> { let $s = &self.inner; crate::convert::frozen_nd(py, $e, &$sh) }], $r $($g)* }
    };
    (@g $py:ident, $inner:ty, [$($acc:tt)*], $r:tt custom $n:ident (|$s:ident| $e:expr) -> $t:ty; $($g:tt)*) => {
        __py_acc! { @g $py, $inner, [$($acc)* #[getter] fn $n(&self) -> $t { let $s = &self.inner; $e }], $r $($g)* }
    };
}
