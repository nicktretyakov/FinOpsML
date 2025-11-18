use std::sync::Arc;

use datafusion::prelude::*;
use ndarray::{Array1, Array2};
use polars::prelude::*;
use rand::distributions::{Distribution, Normal};
use rand::thread_rng;
use rocket::serde::json::Json;
use rocket::{State, get, launch, routes};
use serde::{Deserialize, Serialize};
use tch::{Device, IndexOp, Tensor, kind::Kind, nn, nn::Module, nn::OptimizerConfig};

#[derive(Serialize, Deserialize)]
struct OptionParams {
    s: f64,
    k: f64,
    t: f64,
    r: f64,
    sigma: f64,
}

#[derive(Serialize)]
struct OptionPrice {
    method: String,
    price: f64,
}

#[derive(Serialize)]
struct Prediction {
    symbol: String,
    predicted_price: f64,
}

#[derive(Serialize)]
struct AvgClose {
    symbol: String,
    avg: f64,
}

#[derive(Serialize)]
struct Transaction {
    id: i32,
    amount: f64,
    description: String,
}

// Normal CDF approximation
fn normal_cdf(x: f64) -> f64 {
    let a1 = 0.254829592;
    let a2 = -0.284496736;
    let a3 = 1.421413741;
    let a4 = -1.453152027;
    let a5 = 1.061405429;
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * (-x * x / 2.0).exp();
    if x >= 0.0 { y } else { 1.0 - y }
}

// Black-Scholes for call
fn black_scholes_call(s: f64, k: f64, t: f64, r: f64, sigma: f64) -> f64 {
    let d1 = ((s / k).ln() + (r + sigma * sigma / 2.0) * t) / (sigma * t.sqrt());
    let d2 = d1 - sigma * t.sqrt();
    s * normal_cdf(d1) - k * (-r * t).exp() * normal_cdf(d2)
}

// Monte-Carlo for call
fn monte_carlo_call(
    s: f64,
    k: f64,
    t: f64,
    r: f64,
    sigma: f64,
    num_sim: usize,
    num_steps: usize,
) -> f64 {
    let dt = t / num_steps as f64;
    let normal = Normal::new(0.0, 1.0);
    let mut rng = thread_rng();
    let mut paths = Array1::zeros(num_sim);
    for i in 0..num_sim {
        let mut price = s;
        for _ in 0..num_steps {
            let z = normal.sample(&mut rng);
            price *= ((r - sigma * sigma / 2.0) * dt + sigma * dt.sqrt() * z).exp();
        }
        paths[i] = (price - k).max(0.0);
    }
    paths.mean().unwrap() * (-r * t).exp()
}

// Binomial tree for European call
fn binomial_call(s: f64, k: f64, t: f64, r: f64, sigma: f64, n: usize) -> f64 {
    let dt = t / n as f64;
    let u = (sigma * dt.sqrt()).exp();
    let d = 1.0 / u;
    let p = ((r * dt).exp() - d) / (u - d);
    let mut option_values: Vec<f64> = (0..=n)
        .map(|j| {
            let stock = s * u.powi(j as i32) * d.powi((n - j) as i32);
            (stock - k).max(0.0)
        })
        .collect();
    for step in (0..n).rev() {
        for j in 0..=step {
            option_values[j] =
                (p * option_values[j] + (1.0 - p) * option_values[j + 1]) * (-r * dt).exp();
        }
    }
    option_values[0]
}

// NN for prediction
fn train_nn(closes: &Series) -> nn::Sequential {
    let device = if tch::Cuda::is_available() {
        Device::Cuda(0)
    } else {
        Device::Cpu
    };
    let vs = nn::VarStore::new(device);
    let root = vs.root();
    let mut net = nn::seq();
    net = net.add(nn::linear(&root / "fc1", 30, 64, Default::default()));
    net = net.add_fn(|xs| xs.relu());
    net = net.add(nn::linear(&root / "fc2", 64, 1, Default::default()));
    // Simple FF for demo, can add LSTM
    // let lstm = nn::lstm(&root / "lstm", 1, 32, Default::default());
    // net = net.add(lstm);

    // Training stub
    let mut opt = nn::Adam::default().build(&vs, 1e-3).unwrap();
    let data: Vec<f64> = closes
        .f64()
        .unwrap()
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    let min = *data
        .iter()
        .min_by(|a, b| a.partial_cmp(b).unwrap())
        .unwrap();
    let max = *data
        .iter()
        .max_by(|a, b| a.partial_cmp(b).unwrap())
        .unwrap();
    let normalized = data
        .iter()
        .map(|&x| (x - min) / (max - min))
        .collect::<Vec<_>>();
    let inputs = Tensor::of_slice(&normalized[0..normalized.len() - 1]).view([-1i64, 1]);
    let targets = Tensor::of_slice(&normalized[1..]).view([-1i64, 1]);
    for _ in 0..100 {
        let pred = net.forward(&inputs);
        let loss = pred.mse_loss(&targets, tch::Reduction::Mean);
        opt.backward_step(&loss);
    }
    net
}

fn predict(net: &nn::Sequential, last_closes: &[f64]) -> f64 {
    let input = Tensor::of_slice(last_closes).view([1i64, -1i64]);
    let pred = net.forward(&input);
    pred.double_value(&[0, 0])
}

struct AppState {
    df: Arc<DataFrame>,
    net: Arc<nn::Sequential>,
}

#[get("/avg_close")]
async fn avg_close(state: &State<AppState>) -> Json<Vec<AvgClose>> {
    let df = state.df.clone();
    let avg = df
        .group_by(["Symbol"])
        .unwrap()
        .agg(&[col("Close").mean().alias("avg")])
        .unwrap();
    let symbols = avg.column("Symbol").unwrap().utf8().unwrap();
    let avgs = avg.column("avg").unwrap().f64().unwrap();
    let mut res = vec![];
    for i in 0..symbols.len() {
        if let (Some(sym), Some(a)) = (symbols.get(i), avgs.get(i)) {
            res.push(AvgClose {
                symbol: sym.to_string(),
                avg: a,
            });
        }
    }
    Json(res)
}

#[get("/predict/<symbol>")]
fn predict_price(symbol: &str, state: &State<AppState>) -> Json<Prediction> {
    let df = state.df.clone();
    let closes = df
        .filter(&col("Symbol").eq(lit(symbol)))
        .unwrap()
        .select([col("Close")])
        .unwrap()
        .column("Close")
        .unwrap();
    let last_30: Vec<f64> = closes
        .f64()
        .unwrap()
        .into_iter()
        .rev()
        .take(30)
        .flatten()
        .collect();
    let pred = predict(&state.net, &last_30);
    Json(Prediction {
        symbol: symbol.to_string(),
        predicted_price: pred,
    })
}

#[get("/option_price?<method>")]
fn option_price(method: &str, params: OptionParams) -> Json<OptionPrice> {
    let price = match method {
        "black_scholes" => black_scholes_call(params.s, params.k, params.t, params.r, params.sigma),
        "monte_carlo" => monte_carlo_call(
            params.s,
            params.k,
            params.t,
            params.r,
            params.sigma,
            10000,
            252,
        ),
        "binomial" => binomial_call(params.s, params.k, params.t, params.r, params.sigma, 100),
        _ => 0.0,
    };
    Json(OptionPrice {
        method: method.to_string(),
        price,
    })
}

#[get("/transactions")]
fn transactions() -> Json<Vec<Transaction>> {
    Json(vec![
        Transaction {
            id: 1,
            amount: 100.0,
            description: "Buy stock".to_string(),
        },
        Transaction {
            id: 2,
            amount: 200.0,
            description: "Sell option".to_string(),
        },
    ])
}

#[get("/datafusion_query")]
async fn datafusion_query() -> String {
    let ctx = SessionContext::new();
    ctx.register_csv("stocks", "stocks.csv", CsvReadOptions::new())
        .await
        .unwrap();
    let res = ctx
        .sql("SELECT Symbol, AVG(Close) as avg_close FROM stocks GROUP BY Symbol")
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    format!("{:?}", res)
}

#[launch]
async fn rocket() -> _ {
    let df = CsvReader::from_path("stocks.csv")
        .unwrap()
        .has_header(true)
        .finish()
        .unwrap();
    let closes = df.column("Close").unwrap().clone(); // For all, but for simplicity
    let net = train_nn(&closes);
    let state = AppState {
        df: Arc::new(df),
        net: Arc::new(net),
    };
    rocket::build().manage(state).mount(
        "/",
        routes![
            avg_close,
            predict_price,
            option_price,
            transactions,
            datafusion_query
        ],
    )
}
