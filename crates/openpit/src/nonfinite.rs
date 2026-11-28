//! JSON for floats that may be NaN or infinite: finite values stay numbers, the others
//! become the strings `"NaN"`, `"inf"`, and `"-inf"`, so `from_json(to_json(x))` is exact.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

pub(crate) trait NonFinite: Sized {
    fn to_value(&self) -> Value;
    fn from_value(v: Value) -> Result<Self, String>;
}

impl NonFinite for f64 {
    fn to_value(&self) -> Value {
        if self.is_nan() {
            Value::from("NaN")
        } else if *self == f64::INFINITY {
            Value::from("inf")
        } else if *self == f64::NEG_INFINITY {
            Value::from("-inf")
        } else {
            Value::from(*self)
        }
    }

    fn from_value(v: Value) -> Result<Self, String> {
        match v {
            Value::Number(n) => n.as_f64().ok_or_else(|| format!("{n} is not an f64")),
            Value::String(s) => match s.as_str() {
                "NaN" => Ok(f64::NAN),
                "inf" => Ok(f64::INFINITY),
                "-inf" => Ok(f64::NEG_INFINITY),
                _ => Err(format!("expected a number, NaN, inf, or -inf; got {s:?}")),
            },
            other => Err(format!("expected a number; got {other}")),
        }
    }
}

impl NonFinite for Option<f64> {
    fn to_value(&self) -> Value {
        self.map_or(Value::Null, |x| x.to_value())
    }

    fn from_value(v: Value) -> Result<Self, String> {
        match v {
            Value::Null => Ok(None),
            v => f64::from_value(v).map(Some),
        }
    }
}

impl<T: NonFinite> NonFinite for Vec<T> {
    fn to_value(&self) -> Value {
        Value::Array(self.iter().map(T::to_value).collect())
    }

    fn from_value(v: Value) -> Result<Self, String> {
        match v {
            Value::Array(a) => a.into_iter().map(T::from_value).collect(),
            other => Err(format!("expected an array; got {other}")),
        }
    }
}

impl<T: NonFinite, const N: usize> NonFinite for [T; N] {
    fn to_value(&self) -> Value {
        Value::Array(self.iter().map(T::to_value).collect())
    }

    fn from_value(v: Value) -> Result<Self, String> {
        let items: Vec<T> = Vec::from_value(v)?;
        let len = items.len();
        items
            .try_into()
            .map_err(|_| format!("expected {N} items; got {len}"))
    }
}

pub(crate) fn serialize<T: NonFinite, S: Serializer>(x: &T, s: S) -> Result<S::Ok, S::Error> {
    x.to_value().serialize(s)
}

pub(crate) fn deserialize<'de, T: NonFinite, D: Deserializer<'de>>(d: D) -> Result<T, D::Error> {
    T::from_value(Value::deserialize(d)?).map_err(serde::de::Error::custom)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Serialize, Deserialize)]
    struct Probe {
        #[serde(with = "super")]
        x: Vec<f64>,
        #[serde(with = "super")]
        y: [Vec<f64>; 2],
        #[serde(with = "super")]
        z: Option<f64>,
    }

    #[test]
    fn round_trip_keeps_every_bit() {
        let p = Probe {
            x: vec![
                1.5,
                f64::NAN,
                f64::INFINITY,
                f64::NEG_INFINITY,
                -0.0,
                1e-300,
            ],
            y: [vec![f64::NAN], vec![]],
            z: Some(f64::INFINITY),
        };
        let q: Probe = serde_json::from_str(&serde_json::to_string(&p).unwrap()).unwrap();
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&p.x), bits(&q.x));
        assert!(q.y[0][0].is_nan() && q.y[1].is_empty());
        assert_eq!(q.z, Some(f64::INFINITY));
    }
}
