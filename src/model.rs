use serde::Deserialize;

/// Deserialized output from predict_classifier_json.py.
/// Note: `model_prediction` and `mae_current` are legacy fields preserved for
/// UI layout stability — the classifier doesn't emit a scalar price forecast
/// (`model_prediction` equals `current_price`, `mae_current` is 0).
/// Directional bias comes from `best_opportunity().side`, not from a
/// predicted-price comparison.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelOutput {
    pub timestamp: String,
    pub current_price: f64,
    pub model_prediction: f64,
    pub mae_current: f64,
    pub mins_to_expiry: f64,
    pub indicators: Indicators,
    pub opportunities: Vec<Opportunity>,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
pub struct Indicators {
    pub rsi: f64,
    pub volatility: f64,
    pub momentum: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Opportunity {
    pub strike: f64,
    pub market_yes: f64,
    pub model_prob: f64,
    pub edge: f64,
    pub stake_pct: f64,
    pub side: String,
}

/// Three-way consensus signal between model direction and market sentiment
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConsensusSignal {
    StrongBuy,
    StrongSell,
    Divergence,
    Unknown,
}

impl ModelOutput {
    /// Model directional bias from the classifier's highest-edge opportunity:
    /// true = bullish (best edge is a YES bet), false = bearish (best edge is NO).
    /// Returns None if there are no opportunities.
    pub fn model_bullish_opt(&self) -> Option<bool> {
        self.best_opportunity().map(|o| o.side == "YES")
    }

    /// Legacy bool-returning variant kept for callers that don't handle None.
    /// Defaults to false (bearish) when no opportunities exist — caller should
    /// prefer `model_bullish_opt()` when "no signal" needs to be distinguished.
    pub fn model_bullish(&self) -> bool {
        self.model_bullish_opt().unwrap_or(false)
    }

    /// Market-implied direction: look at the opportunity closest to current price.
    /// If the market prices YES > 50% at that strike, market is bullish.
    pub fn market_bullish(&self) -> Option<bool> {
        let closest = self
            .opportunities
            .iter()
            .min_by(|a, b| {
                (a.strike - self.current_price)
                    .abs()
                    .total_cmp(&(b.strike - self.current_price).abs())
            })?;
        Some(closest.market_yes > 0.50)
    }

    pub fn consensus(&self) -> ConsensusSignal {
        match (self.model_bullish_opt(), self.market_bullish()) {
            (Some(model_up), Some(mkt_up)) => match (model_up, mkt_up) {
                (true, true)   => ConsensusSignal::StrongBuy,
                (false, false) => ConsensusSignal::StrongSell,
                _              => ConsensusSignal::Divergence,
            },
            _ => ConsensusSignal::Unknown,
        }
    }

    /// Return the opportunity with the largest absolute edge
    pub fn best_opportunity(&self) -> Option<&Opportunity> {
        self.opportunities
            .iter()
            .max_by(|a, b| a.edge.abs().total_cmp(&b.edge.abs()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_output(side: &str, market_yes: f64) -> ModelOutput {
        ModelOutput {
            timestamp: "2026-06-02T12:00:00".into(),
            current_price: 85000.0,
            model_prediction: 85000.0,
            mae_current: 0.0,
            mins_to_expiry: 35.0,
            indicators: Indicators {
                rsi: 54.0,
                volatility: 42.0,
                momentum: 120.0,
            },
            opportunities: vec![Opportunity {
                strike: 85250.0,
                market_yes,
                model_prob: 0.72,
                edge: 0.14,
                stake_pct: 0.05,
                side: side.into(),
            }],
        }
    }

    #[test]
    fn consensus_detects_strong_buy_sell_and_divergence() {
        assert_eq!(sample_output("YES", 0.60).consensus(), ConsensusSignal::StrongBuy);
        assert_eq!(sample_output("NO", 0.40).consensus(), ConsensusSignal::StrongSell);
        assert_eq!(sample_output("YES", 0.40).consensus(), ConsensusSignal::Divergence);
    }

    #[test]
    fn deserializes_predict_json_shape() {
        let raw = r#"{
            "timestamp": "2026-06-02T12:00:00",
            "current_price": 85000.0,
            "model_prediction": 85000.0,
            "mae_current": 0.0,
            "mins_to_expiry": 30.0,
            "model_type": "classifier",
            "indicators": {"rsi": 50.0, "volatility": 25.0, "momentum": 10.0},
            "opportunities": []
        }"#;
        let parsed: ModelOutput = serde_json::from_str(raw).unwrap();
        assert_eq!(parsed.consensus(), ConsensusSignal::Unknown);
        assert!(parsed.best_opportunity().is_none());
    }
}
