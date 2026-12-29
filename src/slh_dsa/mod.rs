use crate::bench::{self, BenchConfig, SplitMix64};
use crate::opencl::{BufferWithFlags, OpenCLWrapper, RunTiming};
use std::collections::HashSet;

#[cfg(test)]
mod tests;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlhDsaVariant {
    Shake128f,
}

#[derive(Debug, Clone, Copy)]
pub struct SlhDsaParams {
    pub name: &'static str,
    #[allow(dead_code)]
    pub n_bytes: usize,
    pub d_layers: usize,
    pub pk_bytes: usize,
    pub sk_bytes: usize,
    pub sig_bytes: usize,
    pub seed_bytes: usize,
    pub optrand_bytes: usize,
    pub msg_bytes: usize,
}

impl SlhDsaParams {
    pub const fn keypair_bytes(&self) -> usize {
        self.pk_bytes + self.sk_bytes
    }

    pub const fn pk_u32(&self) -> usize {
        self.pk_bytes / 4
    }

    pub const fn sk_u32(&self) -> usize {
        self.sk_bytes / 4
    }

    pub const fn keypair_u32(&self) -> usize {
        self.keypair_bytes() / 4
    }

    pub const fn sig_u32(&self) -> usize {
        self.sig_bytes / 4
    }

    pub const fn seed_u32(&self) -> usize {
        self.seed_bytes / 4
    }

    pub const fn optrand_u32(&self) -> usize {
        self.optrand_bytes / 4
    }

    pub const fn msg_u32(&self) -> usize {
        self.msg_bytes / 4
    }
}

impl SlhDsaVariant {
    pub const fn params(self) -> SlhDsaParams {
        match self {
            SlhDsaVariant::Shake128f => SlhDsaParams {
                name: "SLH-DSA-SHAKE-128f",
                n_bytes: 16,
                d_layers: 22,
                pk_bytes: 32,
                sk_bytes: 64,
                sig_bytes: 17088,
                seed_bytes: 48,
                optrand_bytes: 16,
                msg_bytes: 32,
            },
        }
    }

    pub fn build_options(self) -> String {
        "-cl-std=CL1.2 -DSLH_DSA_HASH_MODE_NAMESPACE=shake_128f -DTHASH=simple".to_string()
    }
}

pub fn assemble_kernel_source() -> Result<String, String> {
    const FILES: &[&str] = &[
        "./kernels/common/opencl_compat.h",
        "./kernels/common/keccak/fips202.h",
        "./kernels/slh_dsa/ref/config.h",
        "./kernels/slh_dsa/ref/shake_offsets.h",
        "./kernels/slh_dsa/ref/params.h",
        "./kernels/slh_dsa/ref/context.h",
        "./kernels/slh_dsa/ref/address.h",
        "./kernels/slh_dsa/ref/hash.h",
        "./kernels/slh_dsa/ref/thash.h",
        "./kernels/slh_dsa/ref/utils.h",
        "./kernels/slh_dsa/ref/utilsx1.h",
        "./kernels/slh_dsa/ref/wots.h",
        "./kernels/slh_dsa/ref/wotsx1.h",
        "./kernels/slh_dsa/ref/merkle.h",
        "./kernels/slh_dsa/ref/fors.h",
        "./kernels/slh_dsa/ref/api.h",
        "./kernels/common/keccak/fips202.c",
        "./kernels/slh_dsa/ref/address.c",
        "./kernels/slh_dsa/ref/hash_shake.c",
        "./kernels/slh_dsa/ref/thash_shake_simple.c",
        "./kernels/slh_dsa/ref/utils.c",
        "./kernels/slh_dsa/ref/wots.c",
        "./kernels/slh_dsa/ref/wotsx1.c",
        "./kernels/slh_dsa/ref/fors.c",
        "./kernels/slh_dsa/ref/utilsx1.c",
        "./kernels/slh_dsa/ref/merkle.c",
        "./kernels/slh_dsa/ref/sign.c",
        "./kernels/slh_dsa/slh_dsa_kernels.cl",
    ];
    bench::assemble_sources(FILES)
}

pub fn run_sign_multipass(
    wrapper: &mut OpenCLWrapper,
    bufs: &mut [BufferWithFlags],
    sks: &[u32],
    msgs: &[u32],
    optrands: &[u32],
    sigs: &mut [u32],
    d_layers: usize,
    global_size: usize,
    local_size: usize,
) -> Result<RunTiming, String> {
    let start_time = std::time::Instant::now();
    let mut h2d_ns = 0u64;
    h2d_ns = h2d_ns.saturating_add(wrapper.write_buffer(&mut bufs[0], sks)?);
    h2d_ns = h2d_ns.saturating_add(wrapper.write_buffer(&mut bufs[1], msgs)?);
    h2d_ns = h2d_ns.saturating_add(wrapper.write_buffer(&mut bufs[2], optrands)?);

    let mut kernel_ns = 0u64;
    wrapper.set_kernel("compute_sign_init")?;
    kernel_ns = kernel_ns.saturating_add(wrapper.run_kernel_only(
        &[&bufs[0], &bufs[1], &bufs[2], &bufs[3], &bufs[4]],
        global_size,
        local_size,
    )?);

    wrapper.set_kernel("compute_sign_layer")?;
    for _ in 0..d_layers {
        kernel_ns = kernel_ns.saturating_add(wrapper.run_kernel_only(
            &[&bufs[0], &bufs[3], &bufs[4]],
            global_size,
            local_size,
        )?);
    }

    let d2h_ns = wrapper.read_buffer(&mut bufs[3], sigs)?;
    Ok(RunTiming {
        end_to_end_us: start_time.elapsed().as_micros(),
        h2d_us: (h2d_ns as u128 + 500) / 1000,
        kernel_us: (kernel_ns as u128 + 500) / 1000,
        d2h_us: (d2h_ns as u128 + 500) / 1000,
    })
}

fn verify_keypairs_closed_loop(
    variant: SlhDsaVariant,
    wrapper: &mut OpenCLWrapper,
    keypairs: &[u32],
    num_keys: usize,
) -> Result<(), String> {
    let p = variant.params();
    let mut seen_pks: HashSet<[u32; 8]> = HashSet::with_capacity(num_keys);
    for k in 0..num_keys {
        let pk = &keypairs[k * p.keypair_u32()..k * p.keypair_u32() + p.pk_u32()];
        let mut fp = [0u32; 8];
        fp.copy_from_slice(&pk[0..8]);
        if !seen_pks.insert(fp) {
            return Err(format!("{} Keypair {} produced duplicate pk!", p.name, k));
        }
    }

    let sample = 32.min(num_keys);
    let mut pks: Vec<u32> = Vec::with_capacity(sample * p.pk_u32());
    let mut sks: Vec<u32> = Vec::with_capacity(sample * p.sk_u32());
    for idx in 0..sample {
        let kp = &keypairs[idx * p.keypair_u32()..(idx + 1) * p.keypair_u32()];
        pks.extend_from_slice(&kp[..p.pk_u32()]);
        sks.extend_from_slice(&kp[p.pk_u32()..]);
    }

    let mut rng = SplitMix64::new(0x534C_4844_5341_5645u64);
    let mut msgs: Vec<u32> = (0..sample * p.msg_u32()).map(|_| rng.next_u32()).collect();
    let optrands: Vec<u32> = (0..sample * p.optrand_u32()).map(|_| rng.next_u32()).collect();
    let mut sigs: Vec<u32> = vec![0u32; sample * p.sig_u32()];
    let mut res_ok: Vec<u32> = vec![0u32; sample];
    let mut res_bad: Vec<u32> = vec![0u32; sample];

    let wg = 32.min(wrapper.max_work_group_size()).min(sample);
    let mut sign_bufs = wrapper.initialize_buffers(
        &[sks.len(), msgs.len(), optrands.len(), sigs.len(), sample * 8],
        &[
            opencl3::memory::CL_MEM_READ_ONLY,
            opencl3::memory::CL_MEM_READ_ONLY,
            opencl3::memory::CL_MEM_READ_ONLY,
            opencl3::memory::CL_MEM_READ_WRITE,
            opencl3::memory::CL_MEM_READ_WRITE,
        ],
    )?;
    run_sign_multipass(
        wrapper,
        &mut sign_bufs,
        &sks,
        &msgs,
        &optrands,
        &mut sigs,
        p.d_layers,
        sample,
        wg,
    )?;

    wrapper.set_kernel("compute_verify")?;
    let mut ver_bufs = wrapper.initialize_buffers(
        &[pks.len(), msgs.len(), sigs.len(), res_ok.len()],
        &[
            opencl3::memory::CL_MEM_READ_ONLY,
            opencl3::memory::CL_MEM_READ_ONLY,
            opencl3::memory::CL_MEM_READ_ONLY,
            opencl3::memory::CL_MEM_WRITE_ONLY,
        ],
    )?;
    wrapper.run_profiled(
        &mut ver_bufs,
        &mut [&mut pks, &mut msgs, &mut sigs, &mut res_ok],
        sample,
        wg,
    )?;

    let mut sigs_bad = sigs.clone();
    for idx in 0..sample {
        sigs_bad[idx * p.sig_u32()] ^= 0x0000_0001;
    }
    wrapper.run_profiled(
        &mut ver_bufs,
        &mut [&mut pks, &mut msgs, &mut sigs_bad, &mut res_bad],
        sample,
        wg,
    )?;

    let ok_cnt = res_ok.iter().filter(|&&r| r == 1).count();
    let rej_cnt = res_bad.iter().filter(|&&r| r == 0).count();
    if ok_cnt != sample || rej_cnt != sample {
        return Err(format!(
            "{} closed-loop verify failed: valid={}/{}, tamper_reject={}/{}",
            p.name, ok_cnt, sample, rej_cnt, sample
        ));
    }

    println!(
        "[VERIFY PASS] {} | {} keypairs unique; {}/{} Sign/Verify + {}/{} tamper-reject passed.",
        p.name, num_keys, ok_cnt, sample, rej_cnt, sample
    );
    Ok(())
}

pub fn bench_keygen(variant: SlhDsaVariant, cfg: BenchConfig) {
    let p = variant.params();
    println!("\n>>> {} KeyGen benchmark", p.name);
    let source = assemble_kernel_source().expect("Failed to assemble SLH-DSA kernel source");
    let build_opts = variant.build_options();
    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "compute_keygen", &build_opts)
        .expect("Failed to initialize OpenCL wrapper");

    let mut rng = SplitMix64::new(0x534C_4831_3238_0001u64);
    let mut seeds: Vec<u32> = (0..cfg.batch_size * p.seed_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut keypairs: Vec<u32> = vec![0u32; cfg.batch_size * p.keypair_u32()];

    let mut buffers = wrapper
        .initialize_buffers(
            &[seeds.len(), keypairs.len()],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("Failed to initialize KeyGen buffers");

    bench::run_sweep(&mut wrapper, &mut buffers, &mut [&mut seeds, &mut keypairs], cfg);

    if let Err(e) = verify_keypairs_closed_loop(variant, &mut wrapper, &keypairs, cfg.batch_size) {
        eprintln!("[VERIFY FAIL] {}", e);
        std::process::exit(1);
    }
}

pub fn bench_sign(variant: SlhDsaVariant, cfg: BenchConfig) {
    let p = variant.params();
    println!("\n>>> {} Sign benchmark", p.name);
    let source = assemble_kernel_source().expect("Failed to assemble SLH-DSA kernel source");
    let build_opts = variant.build_options();
    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "compute_keygen", &build_opts)
        .expect("Failed to initialize OpenCL wrapper");

    let init_wg = 32.min(wrapper.max_work_group_size()).min(cfg.batch_size);
    let mut rng = SplitMix64::new(0x534C_4831_3238_0002u64);
    let mut seeds: Vec<u32> = (0..cfg.batch_size * p.seed_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut keypairs: Vec<u32> = vec![0u32; cfg.batch_size * p.keypair_u32()];
    let mut kg_bufs = wrapper
        .initialize_buffers(
            &[seeds.len(), keypairs.len()],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("Failed to initialize KeyGen buffers");
    wrapper
        .run_profiled(&mut kg_bufs, &mut [&mut seeds, &mut keypairs], cfg.batch_size, init_wg)
        .expect("KeyGen setup failed");

    let sks: Vec<u32> = keypairs
        .chunks_exact(p.keypair_u32())
        .flat_map(|kp| kp[p.pk_u32()..].iter().copied())
        .collect();
    let msgs: Vec<u32> = (0..cfg.batch_size * p.msg_u32())
        .map(|_| rng.next_u32())
        .collect();
    let optrands: Vec<u32> = (0..cfg.batch_size * p.optrand_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut sigs: Vec<u32> = vec![0u32; cfg.batch_size * p.sig_u32()];

    let mut sign_bufs = wrapper
        .initialize_buffers(
            &[sks.len(), msgs.len(), optrands.len(), sigs.len(), cfg.batch_size * 8],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_WRITE,
                opencl3::memory::CL_MEM_READ_WRITE,
            ],
        )
        .expect("Failed to initialize Sign buffers");

    let dev_max_wg = wrapper.max_work_group_size();
    let wg_list: Vec<usize> = match cfg.local_size_override {
        Some(wg) => vec![wg.min(dev_max_wg).min(cfg.batch_size)],
        None => [32usize, 64, 128, 256]
            .into_iter()
            .filter(|&wg| wg <= dev_max_wg && wg <= cfg.batch_size && cfg.batch_size % wg == 0)
            .collect(),
    };

    println!(
        "Batch: {} ops/iter | Warmup: {} iters | Timed: {} iters | Device max WG: {} | Multi-pass: 1 + {} layers",
        cfg.batch_size, cfg.warmup_iters, cfg.bench_iters, dev_max_wg, p.d_layers
    );
    println!(
        "{:<10} | {:>12} | {:>14} | {:>10} | {:>10} | {:>12} | {:>14}",
        "local_size", "Kernel (us)", "Kernel (ops/s)", "H2D (us)", "D2H (us)", "E2E (us)", "E2E (ops/s)"
    );
    println!("{}", "-".repeat(98));

    let mut best_wg = 0usize;
    let mut best_k_ops = 0.0f64;
    for &wg in &wg_list {
        for _ in 0..cfg.warmup_iters {
            run_sign_multipass(
                &mut wrapper,
                &mut sign_bufs,
                &sks,
                &msgs,
                &optrands,
                &mut sigs,
                p.d_layers,
                cfg.batch_size,
                wg,
            )
            .expect("Sign warmup failed");
        }
        let mut timings = Vec::with_capacity(cfg.bench_iters);
        for _ in 0..cfg.bench_iters {
            let t = run_sign_multipass(
                &mut wrapper,
                &mut sign_bufs,
                &sks,
                &msgs,
                &optrands,
                &mut sigs,
                p.d_layers,
                cfg.batch_size,
                wg,
            )
            .expect("Sign bench failed");
            timings.push(t);
        }
        let n = timings.len() as f64;
        let avg_k = timings.iter().map(|t| t.kernel_us as f64).sum::<f64>() / n;
        let avg_h2d = timings.iter().map(|t| t.h2d_us as f64).sum::<f64>() / n;
        let avg_d2h = timings.iter().map(|t| t.d2h_us as f64).sum::<f64>() / n;
        let avg_e2e = timings.iter().map(|t| t.end_to_end_us as f64).sum::<f64>() / n;
        let k_ops = (cfg.batch_size as f64) * 1e6 / avg_k;
        let e2e_ops = (cfg.batch_size as f64) * 1e6 / avg_e2e;
        let min_k = timings.iter().map(|t| t.kernel_us).min().unwrap_or(0);
        let max_k = timings.iter().map(|t| t.kernel_us).max().unwrap_or(0);
        println!(
            "{:<10} | {:>12.1} | {:>14.0} | {:>10.1} | {:>10.1} | {:>12.1} | {:>14.0}  (min/max: {}/{} us)",
            wg, avg_k, k_ops, avg_h2d, avg_d2h, avg_e2e, e2e_ops, min_k, max_k
        );
        if k_ops > best_k_ops {
            best_k_ops = k_ops;
            best_wg = wg;
        }
    }
    println!("{}", "-".repeat(98));
    println!("Best pure-kernel config: local_size = {} ({:.0} ops/s)", best_wg, best_k_ops);
}

pub fn bench_verify(variant: SlhDsaVariant, cfg: BenchConfig) {
    let p = variant.params();
    println!("\n>>> {} Verify benchmark", p.name);
    let source = assemble_kernel_source().expect("Failed to assemble SLH-DSA kernel source");
    let build_opts = variant.build_options();
    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "compute_keygen", &build_opts)
        .expect("Failed to initialize OpenCL wrapper");

    let init_wg = 32.min(wrapper.max_work_group_size()).min(cfg.batch_size);
    let mut rng = SplitMix64::new(0x534C_4831_3238_0003u64);
    let mut seeds: Vec<u32> = (0..cfg.batch_size * p.seed_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut keypairs: Vec<u32> = vec![0u32; cfg.batch_size * p.keypair_u32()];
    let mut kg_bufs = wrapper
        .initialize_buffers(
            &[seeds.len(), keypairs.len()],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("Failed to initialize KeyGen buffers");
    wrapper
        .run_profiled(&mut kg_bufs, &mut [&mut seeds, &mut keypairs], cfg.batch_size, init_wg)
        .expect("KeyGen setup failed");

    let mut pks: Vec<u32> = keypairs
        .chunks_exact(p.keypair_u32())
        .flat_map(|kp| kp[..p.pk_u32()].iter().copied())
        .collect();
    let sks: Vec<u32> = keypairs
        .chunks_exact(p.keypair_u32())
        .flat_map(|kp| kp[p.pk_u32()..].iter().copied())
        .collect();
    let mut msgs: Vec<u32> = (0..cfg.batch_size * p.msg_u32())
        .map(|_| rng.next_u32())
        .collect();
    let optrands: Vec<u32> = (0..cfg.batch_size * p.optrand_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut sigs: Vec<u32> = vec![0u32; cfg.batch_size * p.sig_u32()];

    let mut sign_bufs = wrapper
        .initialize_buffers(
            &[sks.len(), msgs.len(), optrands.len(), sigs.len(), cfg.batch_size * 8],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_WRITE,
                opencl3::memory::CL_MEM_READ_WRITE,
            ],
        )
        .expect("Failed to initialize Sign buffers");
    run_sign_multipass(
        &mut wrapper,
        &mut sign_bufs,
        &sks,
        &msgs,
        &optrands,
        &mut sigs,
        p.d_layers,
        cfg.batch_size,
        init_wg,
    )
    .expect("Sign setup failed");

    let mut results: Vec<u32> = vec![0u32; cfg.batch_size];
    wrapper
        .set_kernel("compute_verify")
        .expect("Failed to switch to compute_verify");
    let mut ver_bufs = wrapper
        .initialize_buffers(
            &[pks.len(), msgs.len(), sigs.len(), results.len()],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("Failed to initialize Verify buffers");

    bench::run_sweep(
        &mut wrapper,
        &mut ver_bufs,
        &mut [&mut pks, &mut msgs, &mut sigs, &mut results],
        cfg,
    );

    let passed = results.iter().filter(|&&r| r == 1).count();
    assert_eq!(
        passed, cfg.batch_size,
        "{} Verify failed: {}/{} passed!",
        p.name, passed, cfg.batch_size
    );
    println!(
        "[VERIFY PASS] {} | All {}/{} signatures verified.",
        p.name, passed, cfg.batch_size
    );
}
