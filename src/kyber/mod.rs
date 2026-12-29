use crate::bench::{self, BenchConfig, SplitMix64};
use crate::opencl::OpenCLWrapper;
use std::collections::HashSet;

#[cfg(test)]
mod tests;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KyberVariant {
    Kyber512,
    Kyber768,
    Kyber1024,
}

#[derive(Debug, Clone, Copy)]
pub struct KyberParams {
    pub name: &'static str,
    pub k: usize,
    pub pk_bytes: usize,
    pub indcpa_sk_bytes: usize,
    pub sk_bytes: usize,
    pub ct_bytes: usize,
    pub ss_bytes: usize,
    pub sym_bytes: usize,
}

impl KyberParams {
    pub const fn keypair_bytes(&self) -> usize {
        self.pk_bytes + self.sk_bytes
    }

    pub const fn pk_u32(&self) -> usize {
        self.pk_bytes / 4
    }

    pub const fn indcpa_sk_u32(&self) -> usize {
        self.indcpa_sk_bytes / 4
    }

    #[allow(dead_code)]
    pub const fn sk_u32(&self) -> usize {
        self.sk_bytes / 4
    }

    pub const fn keypair_u32(&self) -> usize {
        self.keypair_bytes() / 4
    }

    pub const fn ct_u32(&self) -> usize {
        self.ct_bytes / 4
    }

    pub const fn ss_u32(&self) -> usize {
        self.ss_bytes / 4
    }

    pub const fn seed_u32(&self) -> usize {
        (2 * self.sym_bytes) / 4
    }

    pub const fn coins_u32(&self) -> usize {
        self.sym_bytes / 4
    }
}

impl KyberVariant {
    pub const fn params(self) -> KyberParams {
        match self {
            KyberVariant::Kyber512 => KyberParams {
                name: "Kyber-512",
                k: 2,
                pk_bytes: 800,
                indcpa_sk_bytes: 768,
                sk_bytes: 1632,
                ct_bytes: 768,
                ss_bytes: 32,
                sym_bytes: 32,
            },
            KyberVariant::Kyber768 => KyberParams {
                name: "Kyber-768",
                k: 3,
                pk_bytes: 1184,
                indcpa_sk_bytes: 1152,
                sk_bytes: 2400,
                ct_bytes: 1088,
                ss_bytes: 32,
                sym_bytes: 32,
            },
            KyberVariant::Kyber1024 => KyberParams {
                name: "Kyber-1024",
                k: 4,
                pk_bytes: 1568,
                indcpa_sk_bytes: 1536,
                sk_bytes: 3168,
                ct_bytes: 1568,
                ss_bytes: 32,
                sym_bytes: 32,
            },
        }
    }

    pub fn build_options(self) -> String {
        format!("-cl-std=CL1.2 -DKYBER_K={}", self.params().k)
    }
}

/// Assemble the OpenCL C kernel source directly from the minimally-ported official C ref files.
pub fn assemble_kernel_source() -> Result<String, String> {
    const FILES: &[&str] = &[
        "./kernels/common/opencl_compat.h",
        "./kernels/kyber/ref/params.h",
        "./kernels/kyber/ref/reduce.h",
        "./kernels/kyber/ref/ntt.h",
        "./kernels/kyber/ref/poly.h",
        "./kernels/kyber/ref/polyvec.h",
        "./kernels/kyber/ref/cbd.h",
        "./kernels/kyber/ref/fips202.h",
        "./kernels/kyber/ref/symmetric.h",
        "./kernels/kyber/ref/verify.h",
        "./kernels/kyber/ref/indcpa.h",
        "./kernels/kyber/ref/kem.h",
        "./kernels/kyber/ref/reduce.c",
        "./kernels/kyber/ref/ntt.c",
        "./kernels/kyber/ref/cbd.c",
        "./kernels/kyber/ref/fips202.c",
        "./kernels/kyber/ref/symmetric-shake.c",
        "./kernels/kyber/ref/poly.c",
        "./kernels/kyber/ref/polyvec.c",
        "./kernels/kyber/ref/verify.c",
        "./kernels/kyber/ref/indcpa.c",
        "./kernels/kyber/ref/kem.c",
        "./kernels/kyber/kyber_kernels.cl",
    ];
    bench::assemble_sources(FILES)
}

fn verify_keypairs_on_gpu(
    variant: KyberVariant,
    wrapper: &mut OpenCLWrapper,
    seeds: &[u32],
    keypairs: &[u32],
    num_keys: usize,
) -> Result<(), String> {
    let p = variant.params();
    let mut seen_pks: HashSet<[u32; 8]> = HashSet::with_capacity(num_keys);

    for k in 0..num_keys {
        let kp = &keypairs[k * p.keypair_u32()..(k + 1) * p.keypair_u32()];
        let pk = &kp[0..p.pk_u32()];
        let sk_embedded_pk =
            &kp[p.pk_u32() + p.indcpa_sk_u32()..p.pk_u32() + p.indcpa_sk_u32() + p.pk_u32()];
        if pk != sk_embedded_pk {
            return Err(format!("Keypair {} failed check: sk embedded pk mismatch", k));
        }

        let sk_z = &kp[p.keypair_u32() - 8..p.keypair_u32()];
        let seed_z = &seeds[k * p.seed_u32() + 8..(k + 1) * p.seed_u32()];
        if sk_z != seed_z {
            return Err(format!("Keypair {} failed check: sk trailing z != input z", k));
        }

        let mut fp = [0u32; 8];
        fp.copy_from_slice(&pk[0..8]);
        if !seen_pks.insert(fp) {
            return Err(format!("Keypair {} produced duplicate public key!", k));
        }
    }

    let sample_count = 128.min(num_keys);
    let half = sample_count / 2;
    let mut sample_kps: Vec<u32> = Vec::with_capacity(sample_count * p.keypair_u32());
    for idx in 0..half {
        sample_kps.extend_from_slice(&keypairs[idx * p.keypair_u32()..(idx + 1) * p.keypair_u32()]);
    }
    for idx in (num_keys - (sample_count - half))..num_keys {
        sample_kps.extend_from_slice(&keypairs[idx * p.keypair_u32()..(idx + 1) * p.keypair_u32()]);
    }

    let mut rng = SplitMix64::new(0x5645_5249_4659_5F4Bu64 ^ (p.k as u64));
    let mut coins: Vec<u32> = (0..sample_count * p.coins_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut results: Vec<u32> = vec![0u32; sample_count];

    wrapper.set_kernel("verify_kem")?;
    let mut buffers = wrapper.initialize_buffers(
        &[sample_kps.len(), coins.len(), results.len()],
        &[
            opencl3::memory::CL_MEM_READ_ONLY,
            opencl3::memory::CL_MEM_READ_ONLY,
            opencl3::memory::CL_MEM_WRITE_ONLY,
        ],
    )?;
    let local_size = 32.min(wrapper.max_work_group_size()).min(sample_count);
    wrapper.run_profiled(
        &mut buffers,
        &mut [&mut sample_kps, &mut coins, &mut results],
        sample_count,
        local_size,
    )?;

    let passed = results.iter().filter(|&&r| r == 0x7F).count();
    if passed != sample_count {
        return Err(format!(
            "{} KEM closed-loop verification failed: {}/{} passed (first masks: 0x{:02X}, 0x{:02X})",
            p.name,
            passed,
            sample_count,
            results.first().copied().unwrap_or(0),
            results.get(1).copied().unwrap_or(0)
        ));
    }

    println!(
        "[VERIFY PASS] {} | {} keypairs unique & valid; {}/{} GPU Encaps/Decaps + implicit-reject checks passed.",
        p.name, num_keys, passed, sample_count
    );
    Ok(())
}

pub fn bench_keygen(variant: KyberVariant, cfg: BenchConfig) {
    let p = variant.params();
    println!("\n>>> {} KeyGen benchmark", p.name);
    let source = assemble_kernel_source().expect("Failed to assemble Kyber kernel source");
    let build_opts = variant.build_options();
    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "compute_keygen", &build_opts)
        .expect("Failed to initialize OpenCL wrapper");

    let mut rng = SplitMix64::new(0x4B59_4245_5200_0000u64 | (p.k as u64));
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

    if let Err(e) = verify_keypairs_on_gpu(variant, &mut wrapper, &seeds, &keypairs, cfg.batch_size) {
        eprintln!("[VERIFY FAIL] {}", e);
        std::process::exit(1);
    }
}

pub fn bench_encaps(variant: KyberVariant, cfg: BenchConfig) {
    let p = variant.params();
    println!("\n>>> {} Encaps benchmark", p.name);
    let source = assemble_kernel_source().expect("Failed to assemble Kyber kernel source");
    let build_opts = variant.build_options();
    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "compute_keygen", &build_opts)
        .expect("Failed to initialize OpenCL wrapper");

    let mut rng = SplitMix64::new(0x4B45_4D5F_454E_4300u64 | (p.k as u64));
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
    let init_wg = 64.min(wrapper.max_work_group_size()).min(cfg.batch_size);
    wrapper
        .run_profiled(&mut kg_bufs, &mut [&mut seeds, &mut keypairs], cfg.batch_size, init_wg)
        .expect("KeyGen setup failed");

    let mut pks: Vec<u32> = keypairs
        .chunks_exact(p.keypair_u32())
        .flat_map(|kp| kp[..p.pk_u32()].iter().copied())
        .collect();
    let mut coins: Vec<u32> = (0..cfg.batch_size * p.coins_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut cts: Vec<u32> = vec![0u32; cfg.batch_size * p.ct_u32()];
    let mut sss: Vec<u32> = vec![0u32; cfg.batch_size * p.ss_u32()];

    wrapper
        .set_kernel("compute_enc")
        .expect("Failed to switch to compute_enc");
    let mut buffers = wrapper
        .initialize_buffers(
            &[pks.len(), coins.len(), cts.len(), sss.len()],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("Failed to initialize Encaps buffers");

    bench::run_sweep(
        &mut wrapper,
        &mut buffers,
        &mut [&mut pks, &mut coins, &mut cts, &mut sss],
        cfg,
    );
}

pub fn bench_decaps(variant: KyberVariant, cfg: BenchConfig) {
    let p = variant.params();
    println!("\n>>> {} Decaps benchmark", p.name);
    let source = assemble_kernel_source().expect("Failed to assemble Kyber kernel source");
    let build_opts = variant.build_options();
    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "compute_keygen", &build_opts)
        .expect("Failed to initialize OpenCL wrapper");

    let init_wg = 64.min(wrapper.max_work_group_size()).min(cfg.batch_size);
    let mut rng = SplitMix64::new(0x4B45_4D5F_4445_4300u64 | (p.k as u64));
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
    let mut sks: Vec<u32> = keypairs
        .chunks_exact(p.keypair_u32())
        .flat_map(|kp| kp[p.pk_u32()..].iter().copied())
        .collect();
    let mut coins: Vec<u32> = (0..cfg.batch_size * p.coins_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut cts: Vec<u32> = vec![0u32; cfg.batch_size * p.ct_u32()];
    let mut ss_enc: Vec<u32> = vec![0u32; cfg.batch_size * p.ss_u32()];

    wrapper
        .set_kernel("compute_enc")
        .expect("Failed to switch to compute_enc");
    let mut enc_bufs = wrapper
        .initialize_buffers(
            &[pks.len(), coins.len(), cts.len(), ss_enc.len()],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("Failed to initialize Encaps buffers");
    wrapper
        .run_profiled(
            &mut enc_bufs,
            &mut [&mut pks, &mut coins, &mut cts, &mut ss_enc],
            cfg.batch_size,
            init_wg,
        )
        .expect("Encaps setup failed");

    let mut ss_dec: Vec<u32> = vec![0u32; cfg.batch_size * p.ss_u32()];
    wrapper
        .set_kernel("compute_dec")
        .expect("Failed to switch to compute_dec");
    let mut dec_bufs = wrapper
        .initialize_buffers(
            &[sks.len(), cts.len(), ss_dec.len()],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("Failed to initialize Decaps buffers");

    bench::run_sweep(
        &mut wrapper,
        &mut dec_bufs,
        &mut [&mut sks, &mut cts, &mut ss_dec],
        cfg,
    );

    assert_eq!(ss_enc, ss_dec, "{} Decaps shared secret mismatch!", p.name);
    println!(
        "[VERIFY PASS] {} | All {}/{} Decaps shared secrets match Encaps.",
        p.name, cfg.batch_size, cfg.batch_size
    );
}
