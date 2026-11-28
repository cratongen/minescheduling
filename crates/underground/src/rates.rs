//! First-match advance and production rate table.
//!
//! A filter is a small boolean expression over the fields `kind` (`decline`, `access`,
//! `drive`, `stope`, `backfill`), `level`, `id` (external segment or stope id), and
//! `quantity`, with `==`, `!=`, `<`, `<=`, `>`, `>=`, `and`, `or`, `not`, parentheses,
//! and `true`. For example `kind == 'stope' and level <= -300`.

use minescheduling_core::{Horizon, Result, SchedulingError};
use serde::{Deserialize, Serialize};

use crate::activity::{ActivityKind, ActivityNode, invalid};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl Op {
    fn flip(self) -> Self {
        match self {
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
            other => other,
        }
    }

    fn apply(self, a: f64, b: f64) -> bool {
        match self {
            Self::Eq => a == b,
            Self::Ne => a != b,
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Field {
    Level,
    Id,
    Quantity,
}

#[derive(Clone, Debug, PartialEq)]
enum Expr {
    True,
    Not(Box<Expr>),
    And(Box<Expr>, Box<Expr>),
    Or(Box<Expr>, Box<Expr>),
    Kind { equal: bool, kind: ActivityKind },
    Num { field: Field, op: Op, value: f64 },
}

impl Expr {
    fn eval(&self, n: &ActivityNode) -> bool {
        match self {
            Self::True => true,
            Self::Not(e) => !e.eval(n),
            Self::And(a, b) => a.eval(n) && b.eval(n),
            Self::Or(a, b) => a.eval(n) || b.eval(n),
            Self::Kind { equal, kind } => (n.kind == *kind) == *equal,
            Self::Num { field, op, value } => {
                let x = match field {
                    Field::Level => n.level as f64,
                    Field::Id => n.external_id as f64,
                    Field::Quantity => n.quantity,
                };
                op.apply(x, *value)
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Num(f64),
    Str(String),
    Op(Op),
    Open,
    Close,
}

fn lex(src: &str) -> Result<Vec<Tok>> {
    let bad = |what: String| invalid(format!("rate filter {src:?}: {what}"));
    let chars: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        match c {
            ' ' | '\t' | '\n' | '\r' => i += 1,
            '(' => {
                out.push(Tok::Open);
                i += 1;
            }
            ')' => {
                out.push(Tok::Close);
                i += 1;
            }
            '=' | '!' if next == Some('=') => {
                out.push(Tok::Op(if c == '=' { Op::Eq } else { Op::Ne }));
                i += 2;
            }
            '<' | '>' => {
                let eq = next == Some('=');
                out.push(Tok::Op(match (c, eq) {
                    ('<', false) => Op::Lt,
                    ('<', true) => Op::Le,
                    ('>', false) => Op::Gt,
                    _ => Op::Ge,
                }));
                i += 1 + eq as usize;
            }
            '\'' | '"' => {
                let end = chars[i + 1..]
                    .iter()
                    .position(|&x| x == c)
                    .ok_or_else(|| bad("unterminated string".into()))?;
                out.push(Tok::Str(chars[i + 1..i + 1 + end].iter().collect()));
                i += end + 2;
            }
            c if c.is_ascii_digit() || c == '-' || c == '+' || c == '.' => {
                let start = i;
                i += 1;
                while i < chars.len()
                    && (chars[i].is_ascii_alphanumeric()
                        || chars[i] == '.'
                        || ((chars[i] == '-' || chars[i] == '+')
                            && matches!(chars[i - 1], 'e' | 'E')))
                {
                    i += 1;
                }
                let text: String = chars[start..i].iter().collect();
                let v: f64 = text
                    .parse()
                    .map_err(|_| bad(format!("{text:?} is not a number")))?;
                out.push(Tok::Num(v));
            }
            c if c.is_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                out.push(Tok::Ident(chars[start..i].iter().collect()));
            }
            other => return Err(bad(format!("unexpected character {other:?}"))),
        }
    }
    Ok(out)
}

struct Parser<'a> {
    toks: Vec<Tok>,
    pos: usize,
    src: &'a str,
}

impl Parser<'_> {
    fn bad(&self, what: impl std::fmt::Display) -> SchedulingError {
        invalid(format!("rate filter {:?}: {what}", self.src))
    }

    fn peek_word(&self, word: &str) -> bool {
        matches!(self.toks.get(self.pos), Some(Tok::Ident(w)) if w == word)
    }

    fn or(&mut self) -> Result<Expr> {
        let mut left = self.and()?;
        while self.peek_word("or") {
            self.pos += 1;
            left = Expr::Or(Box::new(left), Box::new(self.and()?));
        }
        Ok(left)
    }

    fn and(&mut self) -> Result<Expr> {
        let mut left = self.not()?;
        while self.peek_word("and") {
            self.pos += 1;
            left = Expr::And(Box::new(left), Box::new(self.not()?));
        }
        Ok(left)
    }

    fn not(&mut self) -> Result<Expr> {
        if self.peek_word("not") {
            self.pos += 1;
            return Ok(Expr::Not(Box::new(self.not()?)));
        }
        self.atom()
    }

    fn next(&mut self) -> Result<Tok> {
        let tok = self
            .toks
            .get(self.pos)
            .cloned()
            .ok_or_else(|| self.bad("ends early"))?;
        self.pos += 1;
        Ok(tok)
    }

    fn atom(&mut self) -> Result<Expr> {
        let first = self.next()?;
        match first {
            Tok::Open => {
                let e = self.or()?;
                match self.next()? {
                    Tok::Close => Ok(e),
                    other => Err(self.bad(format!("expected ')', found {other:?}"))),
                }
            }
            Tok::Ident(ref w) if w == "true" => Ok(Expr::True),
            left => {
                let op = match self.next()? {
                    Tok::Op(op) => op,
                    other => {
                        return Err(self.bad(format!("expected a comparison, found {other:?}")));
                    }
                };
                let right = self.next()?;
                match (left, right) {
                    (Tok::Ident(f), lit) => self.compare(&f, op, lit),
                    (lit, Tok::Ident(f)) => self.compare(&f, op.flip(), lit),
                    _ => Err(self.bad("a comparison needs a field on one side")),
                }
            }
        }
    }

    fn compare(&self, field: &str, op: Op, lit: Tok) -> Result<Expr> {
        let field = match field {
            "kind" => {
                let Tok::Str(name) = lit else {
                    return Err(self.bad("kind compares with a quoted name"));
                };
                let kind = ActivityKind::from_name(&name).ok_or_else(|| {
                    self.bad(format!(
                        "unknown kind {name:?}; kinds are decline, access, drive, stope, backfill"
                    ))
                })?;
                let equal = match op {
                    Op::Eq => true,
                    Op::Ne => false,
                    _ => return Err(self.bad("kind supports only == and !=")),
                };
                return Ok(Expr::Kind { equal, kind });
            }
            "level" => Field::Level,
            "id" => Field::Id,
            "quantity" => Field::Quantity,
            other => {
                return Err(self.bad(format!(
                    "unknown field {other:?}; fields are kind, level, id, quantity"
                )));
            }
        };
        match lit {
            Tok::Num(value) => Ok(Expr::Num { field, op, value }),
            other => Err(self.bad(format!(
                "compare a number field with a number, not {other:?}"
            ))),
        }
    }
}

fn parse(src: &str) -> Result<Expr> {
    let mut p = Parser {
        toks: lex(src)?,
        pos: 0,
        src,
    };
    let e = p.or()?;
    if p.pos != p.toks.len() {
        return Err(p.bad(format!("unexpected {:?}", p.toks[p.pos])));
    }
    Ok(e)
}

/// One row of the rate table: activities matching `filter_expr` advance at
/// `rate_per_year` units per year (times the period length) or `rate_per_period` units per
/// period. Exactly one of the two is set.
#[derive(Clone, Debug, PartialEq)]
pub struct RateEntry {
    pub filter_expr: String,
    pub rate_per_year: Option<f64>,
    pub rate_per_period: Option<f64>,
    expr: Expr,
}

#[derive(Serialize, Deserialize)]
struct RateEntryDto {
    filter_expr: String,
    rate_per_year: Option<f64>,
    rate_per_period: Option<f64>,
}

impl RateEntry {
    pub fn new(
        filter_expr: impl Into<String>,
        rate_per_year: Option<f64>,
        rate_per_period: Option<f64>,
    ) -> Result<Self> {
        let filter_expr = filter_expr.into();
        let rate = match (rate_per_year, rate_per_period) {
            (Some(r), None) | (None, Some(r)) => r,
            _ => {
                return Err(invalid(format!(
                    "rate entry {filter_expr:?} needs exactly one of rate_per_year and rate_per_period"
                )));
            }
        };
        if !(rate.is_finite() && rate > 0.0) {
            return Err(invalid(format!(
                "rate entry {filter_expr:?} needs a finite rate > 0; got {rate}"
            )));
        }
        let expr = parse(&filter_expr)?;
        Ok(Self {
            filter_expr,
            rate_per_year,
            rate_per_period,
            expr,
        })
    }

    pub fn matches(&self, node: &ActivityNode) -> bool {
        self.expr.eval(node)
    }

    /// Units per period of length `years`.
    pub fn per_period(&self, years: f64) -> f64 {
        self.rate_per_period
            .unwrap_or_else(|| self.rate_per_year.unwrap_or(0.0) * years)
    }

    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(&RateEntryDto {
            filter_expr: self.filter_expr.clone(),
            rate_per_year: self.rate_per_year,
            rate_per_period: self.rate_per_period,
        })
        .map_err(|e| invalid(format!("RateEntry to_json: {e}")))
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let d: RateEntryDto =
            serde_json::from_str(text).map_err(|e| invalid(format!("RateEntry from_json: {e}")))?;
        Self::new(d.filter_expr, d.rate_per_year, d.rate_per_period)
    }
}

/// Maximum progress fraction `rho[a * T + t] = min(1, R_{a,t} / q_a)` of every activity in
/// every period from its first matching rate entry (1 for zero quantity). An activity no
/// entry matches is `MissingColumn`.
pub fn period_rates(
    table: &[RateEntry],
    nodes: &[ActivityNode],
    horizon: &Horizon,
) -> Result<Vec<f64>> {
    let tt = horizon.num_periods();
    let mut rho = Vec::with_capacity(nodes.len() * tt);
    for n in nodes {
        let entry = table.iter().find(|e| e.matches(n)).ok_or_else(|| {
            SchedulingError::MissingColumn(format!(
                "no rate_table entry matches {} {} (level {}); add an entry or a catch-all 'true'",
                n.kind.name(),
                n.external_id,
                n.level
            ))
        })?;
        for &years in &horizon.period_years {
            let r = entry.per_period(years);
            rho.push(if n.quantity > 0.0 {
                (r / n.quantity).min(1.0)
            } else {
                1.0
            });
        }
    }
    Ok(rho)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(kind: ActivityKind, level: i32) -> ActivityNode {
        ActivityNode {
            id: 0,
            external_id: 7,
            kind,
            level,
            quantity: 100.0,
            net_value: 0.0,
            primary: None,
        }
    }

    #[test]
    fn filters_match() {
        let e = RateEntry::new("kind == 'stope' and level <= -300", None, Some(1.0)).unwrap();
        assert!(e.matches(&node(ActivityKind::StopeProduction, -300)));
        assert!(!e.matches(&node(ActivityKind::StopeProduction, -200)));
        assert!(!e.matches(&node(ActivityKind::Decline, -400)));
        let e = RateEntry::new(
            "not (kind == \"drive\" or -1e2 > level) or id == 9",
            Some(1.0),
            None,
        )
        .unwrap();
        assert!(e.matches(&node(ActivityKind::Decline, -50)));
        assert!(!e.matches(&node(ActivityKind::OreDrive, -50)));
        assert!(!e.matches(&node(ActivityKind::Decline, -150)));
        assert!(
            RateEntry::new("true", None, Some(1.0))
                .unwrap()
                .matches(&node(ActivityKind::Backfill, 0))
        );
    }

    #[test]
    fn bad_filters_fail() {
        for bad in [
            "kind == 'shaft'",
            "kind < 'stope'",
            "depth > 3",
            "level >",
            "(true",
            "level == 'a'",
        ] {
            assert!(RateEntry::new(bad, None, Some(1.0)).is_err(), "{bad}");
        }
        assert!(RateEntry::new("true", None, None).is_err());
        assert!(RateEntry::new("true", Some(1.0), Some(1.0)).is_err());
        assert!(RateEntry::new("true", Some(0.0), None).is_err());
    }
}
