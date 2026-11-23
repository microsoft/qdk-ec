use deq_runtime::simulator::DeterministicRng;
use deq_runtime::simulator::common::{PhysicalSampler, load_stim_circuit};
use deq_runtime::simulator::css_simulator::CssCircuit;
use rand::SeedableRng;
use std::time::Instant;

fn main() {
    let path = std::env::args().nth(1).unwrap();
    let mode = std::env::args().nth(2).unwrap_or_default();
    let start = Instant::now();
    let text = std::fs::read_to_string(&path).unwrap();
    println!("read {:.2}s", start.elapsed().as_secs_f64());
    if mode == "parts" {
        let start = Instant::now();
        let circuit: CssCircuit = text.parse().unwrap();
        println!("parse {:.2}s qubits {} measurements {}", start.elapsed().as_secs_f64(), circuit.num_qubits(), circuit.num_measurements());
        let mut rng = DeterministicRng::seed_from_u64(42);
        for shot in 0..3 {
            let start = Instant::now();
            let record = circuit.sample(&mut rng);
            let ones = record.data.iter().map(|byte| byte.count_ones()).sum::<u32>();
            println!("shot {shot} {:.3}s ones {ones}", start.elapsed().as_secs_f64());
        }
        return;
    }
    drop(text);
    let sampler = if mode == "stim" { PhysicalSampler::Stim } else { PhysicalSampler::Css };
    let start = Instant::now();
    let (sampler, delays, _) = load_stim_circuit(&path, sampler, 42, 0, true);
    println!("load_stim_circuit({mode}) {:.2}s delays {}", start.elapsed().as_secs_f64(), delays.len());
    let mut rng = DeterministicRng::seed_from_u64(42);
    for shot in 0..2 {
        let start = Instant::now();
        let sample = sampler.sample(&mut rng);
        println!("shot {shot} {:.3}s measurements {}", start.elapsed().as_secs_f64(), sample.measurements.size);
    }
}
