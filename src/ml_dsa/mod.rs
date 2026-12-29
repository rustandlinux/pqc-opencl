use crate::bench::{self, BenchConfig, SplitMix64};
use crate::opencl::OpenCLWrapper;
use std::collections::HashSet;

#[cfg(test)]
mod tests;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MlDsaVariant {
    MlDsa44,
}

#[derive(Debug, Clone, Copy)]
pub struct MlDsaParams {
    pub name: &'static str,
    pub mode: usize,
    pub pk_bytes: usize,
    pub sk_bytes: usize,
    pub sig_bytes: usize,
    pub seed_bytes: usize,
    pub rnd_bytes: usize,
    pub msg_bytes: usize,
}

impl MlDsaParams {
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

    pub const fn rnd_u32(&self) -> usize {
        self.rnd_bytes / 4
    }

    pub const fn sign_scratch_u32(&self) -> usize {
        // ML-DSA-44: (K*L + L + 2*K) * N = (4*4 + 4 + 8) * 256 = 7168
        7168
    }

    pub const fn msg_u32(&self) -> usize {
        self.msg_bytes / 4
    }
}

impl MlDsaVariant {
    pub const fn params(self) -> MlDsaParams {
        match self {
            MlDsaVariant::MlDsa44 => MlDsaParams {
                name: "ML-DSA-44",
                mode: 44,
                pk_bytes: 1312,
                sk_bytes: 2560,
                sig_bytes: 2420,
                seed_bytes: 32,
                rnd_bytes: 32,
                msg_bytes: 32,
            },
        }
    }

    pub fn build_options(self) -> String {
        format!("-cl-std=CL1.2 -DUSE_SHAKE -DML_DSA_MODE={}", self.params().mode)
    }
}

pub fn assemble_kernel_source() -> Result<String, String> {
    const FILES: &[&str] = &[
        "./kernels/common/opencl_compat.h",
        "./kernels/common/keccak/fips202.h",
        "./kernels/ml_dsa/ref/config.h",
        "./kernels/ml_dsa/ref/params.h",
        "./kernels/ml_dsa/ref/reduce.h",
        "./kernels/ml_dsa/ref/rounding.h",
        "./kernels/ml_dsa/ref/ntt.h",
        "./kernels/ml_dsa/ref/symmetric.h",
        "./kernels/ml_dsa/ref/poly.h",
        "./kernels/ml_dsa/ref/polyvec.h",
        "./kernels/ml_dsa/ref/packing.h",
        "./kernels/ml_dsa/ref/sign.h",
        "./kernels/common/keccak/fips202.c",
        "./kernels/ml_dsa/ref/reduce.c",
        "./kernels/ml_dsa/ref/rounding.c",
        "./kernels/ml_dsa/ref/ntt.c",
        "./kernels/ml_dsa/ref/symmetric-shake.c",
        "./kernels/ml_dsa/ref/poly.c",
        "./kernels/ml_dsa/ref/polyvec.c",
        "./kernels/ml_dsa/ref/packing.c",
        "./kernels/ml_dsa/ref/sign.c",
        "./kernels/ml_dsa/ml_dsa_kernels.cl",
    ];
    bench::assemble_sources(FILES)
}

fn verify_keypairs_closed_loop(
    variant: MlDsaVariant,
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

    let sample = 64.min(num_keys);
    let mut pks: Vec<u32> = Vec::with_capacity(sample * p.pk_u32());
    let mut sks: Vec<u32> = Vec::with_capacity(sample * p.sk_u32());
    for idx in 0..sample {
        let kp = &keypairs[idx * p.keypair_u32()..(idx + 1) * p.keypair_u32()];
        pks.extend_from_slice(&kp[..p.pk_u32()]);
        sks.extend_from_slice(&kp[p.pk_u32()..]);
    }

    let mut rng = SplitMix64::new(0x4D4C_4453_4156_4552u64);
    let mut msgs: Vec<u32> = (0..sample * p.msg_u32()).map(|_| rng.next_u32()).collect();
    let mut rnds: Vec<u32> = (0..sample * p.rnd_u32()).map(|_| rng.next_u32()).collect();
    let mut sigs: Vec<u32> = vec![0u32; sample * p.sig_u32()];
    let mut res_ok: Vec<u32> = vec![0u32; sample];
    let mut res_bad: Vec<u32> = vec![0u32; sample];

    let wg = 32.min(wrapper.max_work_group_size()).min(sample);
    wrapper.set_kernel("compute_sign")?;
    let mut scratch_dummy: Vec<u32> = Vec::new();
    let mut sign_bufs = wrapper.initialize_buffers(
        &[sks.len(), msgs.len(), rnds.len(), sigs.len(), sample * p.sign_scratch_u32()],
        &[
            opencl3::memory::CL_MEM_READ_ONLY,
            opencl3::memory::CL_MEM_READ_ONLY,
            opencl3::memory::CL_MEM_READ_ONLY,
            opencl3::memory::CL_MEM_WRITE_ONLY,
            opencl3::memory::CL_MEM_READ_WRITE | opencl3::memory::CL_MEM_HOST_NO_ACCESS,
        ],
    )?;
    wrapper.run_profiled(
        &mut sign_bufs,
        &mut [&mut sks, &mut msgs, &mut rnds, &mut sigs, &mut scratch_dummy],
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

    // Tamper first byte of every signature and verify rejection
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

pub fn bench_keygen(variant: MlDsaVariant, cfg: BenchConfig) {
    let p = variant.params();
    println!("\n>>> {} KeyGen benchmark", p.name);
    let source = assemble_kernel_source().expect("Failed to assemble ML-DSA kernel source");
    let build_opts = variant.build_options();
    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "compute_keygen", &build_opts)
        .expect("Failed to initialize OpenCL wrapper");

    let mut rng = SplitMix64::new(0x4D4C_4453_4134_3401u64);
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

pub fn bench_sign(variant: MlDsaVariant, cfg: BenchConfig) {
    let p = variant.params();
    println!("\n>>> {} Sign benchmark", p.name);
    let source = assemble_kernel_source().expect("Failed to assemble ML-DSA kernel source");
    let build_opts = variant.build_options();
    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "compute_keygen", &build_opts)
        .expect("Failed to initialize OpenCL wrapper");

    let init_wg = 64.min(wrapper.max_work_group_size()).min(cfg.batch_size);
    let mut rng = SplitMix64::new(0x4D4C_4453_4134_3402u64);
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

    let mut sks: Vec<u32> = keypairs
        .chunks_exact(p.keypair_u32())
        .flat_map(|kp| kp[p.pk_u32()..].iter().copied())
        .collect();
    let mut msgs: Vec<u32> = (0..cfg.batch_size * p.msg_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut rnds: Vec<u32> = (0..cfg.batch_size * p.rnd_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut sigs: Vec<u32> = vec![0u32; cfg.batch_size * p.sig_u32()];

    wrapper
        .set_kernel("compute_sign")
        .expect("Failed to switch to compute_sign");
    let mut scratch_dummy: Vec<u32> = Vec::new();
    let mut sign_bufs = wrapper
        .initialize_buffers(
            &[
                sks.len(),
                msgs.len(),
                rnds.len(),
                sigs.len(),
                cfg.batch_size * p.sign_scratch_u32(),
            ],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
                opencl3::memory::CL_MEM_READ_WRITE | opencl3::memory::CL_MEM_HOST_NO_ACCESS,
            ],
        )
        .expect("Failed to initialize Sign buffers");

    bench::run_sweep(
        &mut wrapper,
        &mut sign_bufs,
        &mut [&mut sks, &mut msgs, &mut rnds, &mut sigs, &mut scratch_dummy],
        cfg,
    );
}

pub fn bench_verify(variant: MlDsaVariant, cfg: BenchConfig) {
    let p = variant.params();
    println!("\n>>> {} Verify benchmark", p.name);
    let source = assemble_kernel_source().expect("Failed to assemble ML-DSA kernel source");
    let build_opts = variant.build_options();
    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "compute_keygen", &build_opts)
        .expect("Failed to initialize OpenCL wrapper");

    let init_wg = 64.min(wrapper.max_work_group_size()).min(cfg.batch_size);
    let mut rng = SplitMix64::new(0x4D4C_4453_4134_3403u64);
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
    let mut msgs: Vec<u32> = (0..cfg.batch_size * p.msg_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut rnds: Vec<u32> = (0..cfg.batch_size * p.rnd_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut sigs: Vec<u32> = vec![0u32; cfg.batch_size * p.sig_u32()];

    wrapper
        .set_kernel("compute_sign")
        .expect("Failed to switch to compute_sign");
    let mut scratch_dummy: Vec<u32> = Vec::new();
    let mut sign_bufs = wrapper
        .initialize_buffers(
            &[
                sks.len(),
                msgs.len(),
                rnds.len(),
                sigs.len(),
                cfg.batch_size * p.sign_scratch_u32(),
            ],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
                opencl3::memory::CL_MEM_READ_WRITE | opencl3::memory::CL_MEM_HOST_NO_ACCESS,
            ],
        )
        .expect("Failed to initialize Sign buffers");
    wrapper
        .run_profiled(
            &mut sign_bufs,
            &mut [&mut sks, &mut msgs, &mut rnds, &mut sigs, &mut scratch_dummy],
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
