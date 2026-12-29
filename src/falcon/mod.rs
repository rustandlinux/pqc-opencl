use crate::bench::{self, BenchConfig, SplitMix64};
use crate::opencl::OpenCLWrapper;
use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FalconVariant {
    Falcon512,
}

#[derive(Debug, Clone, Copy)]
pub struct FalconParams {
    pub name: &'static str,
    pub pk_bytes: usize,
    pub sk_bytes: usize,
    pub sig_max_bytes: usize,
    pub kg_seed_bytes: usize,
    pub sign_seed_bytes: usize,
    pub msg_bytes: usize,
}

impl FalconParams {
    pub const fn pk_u32(&self) -> usize {
        (self.pk_bytes + 3) / 4
    }

    pub const fn sk_u32(&self) -> usize {
        (self.sk_bytes + 3) / 4
    }

    pub const fn keypair_u32(&self) -> usize {
        self.pk_u32() + self.sk_u32()
    }

    /// word[0] = siglen (u32), word[1..] = sig bytes
    pub const fn sig_slot_u32(&self) -> usize {
        1 + (self.sig_max_bytes + 3) / 4
    }

    pub const fn kg_seed_u32(&self) -> usize {
        self.kg_seed_bytes / 4
    }

    pub const fn sign_seed_u32(&self) -> usize {
        self.sign_seed_bytes / 4
    }

    pub const fn sign_scratch_u32(&self) -> usize {
        // 72 * 512 bytes = 36,864 bytes = 9,216 u32
        (72 * 512) / 4
    }

    pub const fn msg_u32(&self) -> usize {
        self.msg_bytes / 4
    }
}

impl FalconVariant {
    pub const fn params(self) -> FalconParams {
        match self {
            FalconVariant::Falcon512 => FalconParams {
                name: "Falcon-512",
                pk_bytes: 897,
                sk_bytes: 1281,
                sig_max_bytes: 752,
                kg_seed_bytes: 48,
                sign_seed_bytes: 88, // 40B nonce + 48B seed
                msg_bytes: 32,
            },
        }
    }

    pub fn build_options(self) -> String {
        if crate::opencl::device_supports_cl20(0, 0) {
            "-cl-std=CL2.0".to_string()
        } else {
            "-cl-std=CL1.2".to_string()
        }
    }
}

pub fn assemble_kernel_source() -> Result<String, String> {
    const FILES: &[&str] = &[
        "./kernels/common/opencl_compat.h",
        "./kernels/common/keccak/fips202.h",
        "./kernels/falcon/ref/api.h",
        "./kernels/falcon/ref/fpr.h",
        "./kernels/falcon/ref/inner.h",
        "./kernels/common/keccak/fips202.c",
        "./kernels/falcon/ref/fpr.c",
        "./kernels/falcon/ref/codec.c",
        "./kernels/falcon/ref/common.c",
        "./kernels/falcon/ref/fft.c",
        "./kernels/falcon/ref/rng.c",
        "./kernels/falcon/ref/keygen.c",
        "./kernels/falcon/ref/sign.c",
        "./kernels/falcon/ref/vrfy.c",
        "./kernels/falcon/ref/pqclean.c",
        "./kernels/falcon/falcon_kernels.cl",
    ];
    bench::assemble_sources(FILES)
}

fn verify_keypairs_closed_loop(
    variant: FalconVariant,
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

    let mut rng = SplitMix64::new(0x4641_4C43_4F4E_5645u64);
    let mut msgs: Vec<u32> = (0..sample * p.msg_u32()).map(|_| rng.next_u32()).collect();
    let mut sign_seeds: Vec<u32> = (0..sample * p.sign_seed_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut sigs: Vec<u32> = vec![0u32; sample * p.sig_slot_u32()];
    let mut res_ok: Vec<u32> = vec![0u32; sample];
    let mut res_bad: Vec<u32> = vec![0u32; sample];

    let wg = 32.min(wrapper.max_work_group_size()).min(sample);
    wrapper.set_kernel("compute_sign")?;
    let mut scratch_dummy: Vec<u32> = Vec::new();
    let mut sign_bufs = wrapper.initialize_buffers(
        &[sks.len(), msgs.len(), sign_seeds.len(), sigs.len(), sample * p.sign_scratch_u32()],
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
        &mut [&mut sks, &mut msgs, &mut sign_seeds, &mut sigs, &mut scratch_dummy],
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
        // Flip a bit in the signature payload (word 2, inside nonce/body)
        sigs_bad[idx * p.sig_slot_u32() + 2] ^= 0x0000_0001;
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

pub fn bench_keygen(variant: FalconVariant, cfg: BenchConfig) {
    let p = variant.params();
    println!("\n>>> {} KeyGen benchmark", p.name);
    let source = assemble_kernel_source().expect("Failed to assemble Falcon kernel source");
    let build_opts = variant.build_options();
    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "compute_keygen", &build_opts)
        .expect("Failed to initialize OpenCL wrapper");

    let mut rng = SplitMix64::new(0x4641_4C35_3132_0001u64);
    let mut seeds: Vec<u32> = (0..cfg.batch_size * p.kg_seed_u32())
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

pub fn bench_sign(variant: FalconVariant, cfg: BenchConfig) {
    let p = variant.params();
    println!("\n>>> {} Sign benchmark", p.name);
    let source = assemble_kernel_source().expect("Failed to assemble Falcon kernel source");
    let build_opts = variant.build_options();
    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "compute_keygen", &build_opts)
        .expect("Failed to initialize OpenCL wrapper");

    let is_cl20 = crate::opencl::device_supports_cl20(0, 0);
    let pool = if is_cl20 { 4.min(cfg.batch_size) } else { 64.min(cfg.batch_size) };
    let init_wg = if is_cl20 { 1 } else { 32.min(wrapper.max_work_group_size()).min(pool) };
    let mut rng = SplitMix64::new(0x4641_4C35_3132_0002u64);
    let mut seeds: Vec<u32> = (0..pool * p.kg_seed_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut keypairs: Vec<u32> = vec![0u32; pool * p.keypair_u32()];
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
        .run_profiled(&mut kg_bufs, &mut [&mut seeds, &mut keypairs], pool, init_wg)
        .expect("KeyGen setup failed");

    let mut sks: Vec<u32> = Vec::with_capacity(cfg.batch_size * p.sk_u32());
    for i in 0..cfg.batch_size {
        let kp = &keypairs[(i % pool) * p.keypair_u32()..((i % pool) + 1) * p.keypair_u32()];
        sks.extend_from_slice(&kp[p.pk_u32()..]);
    }
    let mut msgs: Vec<u32> = (0..cfg.batch_size * p.msg_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut sign_seeds: Vec<u32> = (0..cfg.batch_size * p.sign_seed_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut sigs: Vec<u32> = vec![0u32; cfg.batch_size * p.sig_slot_u32()];

    wrapper
        .set_kernel("compute_sign")
        .expect("Failed to switch to compute_sign");
    let mut scratch_dummy: Vec<u32> = Vec::new();
    let mut sign_bufs = wrapper
        .initialize_buffers(
            &[
                sks.len(),
                msgs.len(),
                sign_seeds.len(),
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
        &mut [&mut sks, &mut msgs, &mut sign_seeds, &mut sigs, &mut scratch_dummy],
        cfg,
    );
}

pub fn bench_verify(variant: FalconVariant, cfg: BenchConfig) {
    let p = variant.params();
    println!("\n>>> {} Verify benchmark", p.name);
    let source = assemble_kernel_source().expect("Failed to assemble Falcon kernel source");
    let build_opts = variant.build_options();
    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "compute_keygen", &build_opts)
        .expect("Failed to initialize OpenCL wrapper");

    let is_cl20 = crate::opencl::device_supports_cl20(0, 0);
    let pool = if is_cl20 { 4.min(cfg.batch_size) } else { 64.min(cfg.batch_size) };
    let init_wg = if is_cl20 { 1 } else { 32.min(wrapper.max_work_group_size()).min(pool) };
    let mut rng = SplitMix64::new(0x4641_4C35_3132_0003u64);
    let mut seeds: Vec<u32> = (0..pool * p.kg_seed_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut keypairs: Vec<u32> = vec![0u32; pool * p.keypair_u32()];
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
        .run_profiled(&mut kg_bufs, &mut [&mut seeds, &mut keypairs], pool, init_wg)
        .expect("KeyGen setup failed");

    let mut pool_pks: Vec<u32> = keypairs
        .chunks_exact(p.keypair_u32())
        .flat_map(|kp| kp[..p.pk_u32()].iter().copied())
        .collect();
    let mut pool_sks: Vec<u32> = keypairs
        .chunks_exact(p.keypair_u32())
        .flat_map(|kp| kp[p.pk_u32()..].iter().copied())
        .collect();
    let mut pool_msgs: Vec<u32> = (0..pool * p.msg_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut pool_sseeds: Vec<u32> = (0..pool * p.sign_seed_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut pool_sigs: Vec<u32> = vec![0u32; pool * p.sig_slot_u32()];

    wrapper
        .set_kernel("compute_sign")
        .expect("Failed to switch to compute_sign");
    let mut scratch_dummy: Vec<u32> = Vec::new();
    let mut sign_bufs = wrapper
        .initialize_buffers(
            &[
                pool_sks.len(),
                pool_msgs.len(),
                pool_sseeds.len(),
                pool_sigs.len(),
                pool * p.sign_scratch_u32(),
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
            &mut [&mut pool_sks, &mut pool_msgs, &mut pool_sseeds, &mut pool_sigs, &mut scratch_dummy],
            pool,
            init_wg,
        )
        .expect("Sign setup failed");

    let mut pks: Vec<u32> = Vec::with_capacity(cfg.batch_size * p.pk_u32());
    let mut msgs: Vec<u32> = Vec::with_capacity(cfg.batch_size * p.msg_u32());
    let mut sigs: Vec<u32> = Vec::with_capacity(cfg.batch_size * p.sig_slot_u32());
    for i in 0..cfg.batch_size {
        let idx = i % pool;
        pks.extend_from_slice(&pool_pks[idx * p.pk_u32()..(idx + 1) * p.pk_u32()]);
        msgs.extend_from_slice(&pool_msgs[idx * p.msg_u32()..(idx + 1) * p.msg_u32()]);
        sigs.extend_from_slice(&pool_sigs[idx * p.sig_slot_u32()..(idx + 1) * p.sig_slot_u32()]);
    }
    let _ = &mut pool_pks;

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
