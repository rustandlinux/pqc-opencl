use crate::opencl::{self, BufferWithFlags, OpenCLWrapper};
use std::fs;

#[derive(Debug, Clone, Copy)]
pub struct BenchConfig {
    pub batch_size: usize,
    pub warmup_iters: usize,
    pub bench_iters: usize,
    pub local_size_override: Option<usize>,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            batch_size: 8192,
            warmup_iters: 1,
            bench_iters: 5,
            local_size_override: None,
        }
    }
}

pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
}

#[allow(dead_code)]
pub fn bytes_to_u32_padded(bytes: &[u8], u32_len: usize) -> Vec<u32> {
    let mut out = vec![0u32; u32_len];
    for (i, chunk) in bytes.chunks(4).enumerate() {
        let mut b = [0u8; 4];
        b[..chunk.len()].copy_from_slice(chunk);
        out[i] = u32::from_le_bytes(b);
    }
    out
}

#[allow(dead_code)]
pub fn u32_to_bytes_exact(words: &[u32], byte_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.truncate(byte_len);
    out
}

#[allow(dead_code)]
pub const fn align_u32(byte_len: usize) -> usize {
    (byte_len + 3) / 4
}

fn strip_includes(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("#include ")
            || trimmed.starts_with("#include\"")
            || trimmed.starts_with("#include<")
        {
            out.push_str("// ");
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

pub fn assemble_sources(files: &[&str]) -> Result<String, String> {
    let mut combined = String::with_capacity(128 * 1024);
    for path in files {
        let content = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read kernel source '{}': {}", path, e))?;
        combined.push_str(&format!("\n/* ===== {} ===== */\n", path));
        combined.push_str(&strip_includes(&content));
    }
    Ok(combined)
}

pub fn run_sweep(
    wrapper: &mut OpenCLWrapper,
    buffers: &mut [BufferWithFlags],
    buffer_user: &mut [&mut [u32]],
    cfg: BenchConfig,
) {
    let max_wg = wrapper.max_work_group_size();
    let candidates: Vec<usize> = match cfg.local_size_override {
        Some(v) if v > 0 && v <= max_wg && cfg.batch_size % v == 0 => vec![v],
        Some(v) => {
            eprintln!(
                "Warning: requested local_size {} invalid for max_wg={} / batch={}; falling back to sweep.",
                v, max_wg, cfg.batch_size
            );
            vec![32, 64, 128, 256]
        }
        None => vec![32, 64, 128, 256],
    };

    println!(
        "Batch: {} ops/iter | Warmup: {} iters | Timed: {} iters | Device max WG: {}",
        cfg.batch_size, cfg.warmup_iters, cfg.bench_iters, max_wg
    );
    println!(
        "{:<10} | {:>12} | {:>14} | {:>10} | {:>10} | {:>12} | {:>14}",
        "local_size", "Kernel (us)", "Kernel (ops/s)", "H2D (us)", "D2H (us)", "E2E (us)", "E2E (ops/s)"
    );
    println!("{}", "-".repeat(98));

    let (mut best_ops, mut best_wg) = (0.0_f64, 0usize);
    for &local_size in &candidates {
        if local_size > max_wg || cfg.batch_size % local_size != 0 {
            continue;
        }
        let timings = opencl::benchmark_opencl_kernel(
            wrapper,
            buffers,
            buffer_user,
            cfg.batch_size,
            local_size,
            cfg.warmup_iters,
            cfg.bench_iters,
        )
        .expect("Failed to benchmark kernel");

        let n = timings.len() as f64;
        let avg_kernel = timings.iter().map(|t| t.kernel_us as f64).sum::<f64>() / n;
        let min_kernel = timings.iter().map(|t| t.kernel_us).min().unwrap_or(0);
        let max_kernel = timings.iter().map(|t| t.kernel_us).max().unwrap_or(0);
        let avg_h2d = timings.iter().map(|t| t.h2d_us as f64).sum::<f64>() / n;
        let avg_d2h = timings.iter().map(|t| t.d2h_us as f64).sum::<f64>() / n;
        let avg_e2e = timings.iter().map(|t| t.end_to_end_us as f64).sum::<f64>() / n;

        let kernel_ops = (cfg.batch_size as f64) / (avg_kernel / 1_000_000.0);
        let e2e_ops = (cfg.batch_size as f64) / (avg_e2e / 1_000_000.0);
        println!(
            "{:<10} | {:>12.1} | {:>14.0} | {:>10.1} | {:>10.1} | {:>12.1} | {:>14.0}  (min/max: {}/{} us)",
            local_size, avg_kernel, kernel_ops, avg_h2d, avg_d2h, avg_e2e, e2e_ops, min_kernel, max_kernel
        );
        if kernel_ops > best_ops {
            best_ops = kernel_ops;
            best_wg = local_size;
        }
    }
    println!("{}", "-".repeat(98));
    println!(
        "Best pure-kernel config: local_size = {} ({:.0} ops/s)",
        best_wg, best_ops
    );
}
