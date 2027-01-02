//! Model length units: what one unit of a script's coordinates means in the real world.

use std::fmt;

/// Length unit of a model's coordinates. Scenes default to metres.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[derive(serde::Serialize, serde::Deserialize)]
pub enum Unit {
    Micrometer,
    Millimeter,
    Centimeter,
    #[default]
    Meter,
    Inch,
    Foot,
}

impl Unit {
    /// Parse a symbol or an English unit name, ignoring case and surrounding whitespace.
    pub fn parse(s: &str) -> Result<Self, String> {
        let name = s.trim().to_lowercase();
        Ok(match name.as_str() {
            "um" | "micron" | "microns" | "micrometer" | "micrometers" | "micrometre"
            | "micrometres" => Self::Micrometer,
            "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => Self::Millimeter,
            "cm" | "centimeter" | "centimeters" | "centimetre" | "centimetres" => Self::Centimeter,
            "m" | "meter" | "meters" | "metre" | "metres" => Self::Meter,
            "in" | "inch" | "inches" => Self::Inch,
            "ft" | "foot" | "feet" => Self::Foot,
            _ => {
                return Err(format!(
                    "unknown unit '{name}' (valid: m, cm, mm, um, in, ft)"
                ))
            }
        })
    }

    /// Length of one unit in metres.
    #[must_use]
    pub fn meters_per_unit(self) -> f64 {
        match self {
            Self::Micrometer => 1e-6,
            Self::Millimeter => 1e-3,
            Self::Centimeter => 1e-2,
            Self::Meter => 1.0,
            Self::Inch => 0.0254,
            Self::Foot => 0.3048,
        }
    }

    /// Short symbol, as accepted by [`Unit::parse`].
    #[must_use]
    pub fn symbol(self) -> &'static str {
        match self {
            Self::Micrometer => "um",
            Self::Millimeter => "mm",
            Self::Centimeter => "cm",
            Self::Meter => "m",
            Self::Inch => "in",
            Self::Foot => "ft",
        }
    }

    /// Value of the `unit` attribute of a 3MF `<model>`.
    #[must_use]
    pub fn threemf_name(self) -> &'static str {
        match self {
            Self::Micrometer => "micron",
            Self::Millimeter => "millimeter",
            Self::Centimeter => "centimeter",
            Self::Meter => "meter",
            Self::Inch => "inch",
            Self::Foot => "foot",
        }
    }
}

impl fmt::Display for Unit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.symbol())
    }
}

#[cfg(test)]
mod tests {
    use super::Unit;

    #[test]
    fn names_parse_in_any_case_and_default_is_the_metre() {
        for (text, unit) in [
            ("MM", Unit::Millimeter),
            ("metres", Unit::Meter),
            (" inches ", Unit::Inch),
            ("micron", Unit::Micrometer),
        ] {
            assert_eq!(Unit::parse(text), Ok(unit), "{text}");
        }
        assert_eq!(
            Unit::parse("Parsec").unwrap_err(),
            "unknown unit 'parsec' (valid: m, cm, mm, um, in, ft)"
        );
        assert_eq!(Unit::default(), Unit::Meter);
        assert_eq!(Unit::default().meters_per_unit(), 1.0);
    }

    #[test]
    fn symbols_and_3mf_names_parse_back() {
        for unit in [
            Unit::Micrometer,
            Unit::Millimeter,
            Unit::Centimeter,
            Unit::Meter,
            Unit::Inch,
            Unit::Foot,
        ] {
            assert_eq!(Unit::parse(&unit.to_string()), Ok(unit));
            assert_eq!(Unit::parse(unit.threemf_name()), Ok(unit));
        }
    }
}
