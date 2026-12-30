use crate::bench::{self, BenchConfig, SplitMix64};
use crate::opencl::OpenCLWrapper;
use std::collections::HashSet;

pub const PK_BYTES: usize = 2249;
pub const SK_BYTES: usize = 2305;
pub const CT_BYTES: usize = 4433;
pub const SS_BYTES: usize = 64;

pub const PK_U32: usize = (PK_BYTES + 3) / 4; // 563
pub const SK_U32: usize = (SK_BYTES + 3) / 4; // 577
pub const CT_U32: usize = (CT_BYTES + 3) / 4; // 1109
pub const SS_U32: usize = SS_BYTES / 4;       // 16
pub const KG_SEED_U32: usize = 96 / 4;        // 24
pub const ENC_SEED_U32: usize = 32 / 4;       // 8

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HqcVariant {
    Hqc128,
}

impl HqcVariant {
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
        "./kernels/hqc/hqc_compat.h",
        "./kernels/hqc/ref/api.h",
        "./kernels/hqc/ref/domains.h",
        "./kernels/hqc/ref/parameters.h",
        "./kernels/hqc/ref/shake_ds.h",
        "./kernels/hqc/ref/shake_prng.h",
        "./kernels/hqc/ref/gf.h",
        "./kernels/hqc/ref/gf2x.h",
        "./kernels/hqc/ref/fft.h",
        "./kernels/hqc/ref/reed_muller.h",
        "./kernels/hqc/ref/reed_solomon.h",
        "./kernels/hqc/ref/code.h",
        "./kernels/hqc/ref/parsing.h",
        "./kernels/hqc/ref/vector.h",
        "./kernels/hqc/ref/hqc.h",
        "./kernels/common/keccak/fips202.c",
        "./kernels/hqc/ref/shake_ds.c",
        "./kernels/hqc/ref/shake_prng.c",
        "./kernels/hqc/ref/gf.c",
        "./kernels/hqc/ref/gf2x.c",
        "./kernels/hqc/ref/fft.c",
        "./kernels/hqc/ref/reed_muller.c",
        "./kernels/hqc/ref/reed_solomon.c",
        "./kernels/hqc/ref/code.c",
        "./kernels/hqc/ref/parsing.c",
        "./kernels/hqc/ref/vector.c",
        "./kernels/hqc/ref/hqc.c",
        "./kernels/hqc/ref/kem.c",
        "./kernels/hqc/hqc_kernels.cl",
    ];
    bench::assemble_sources(FILES)
}

pub fn gen_u32_data(len: usize, seed: u64) -> Vec<u32> {
    let mut rng = SplitMix64::new(seed);
    (0..len).map(|_| rng.next_u32()).collect()
}

pub fn bench_keygen(variant: HqcVariant, cfg: BenchConfig) {
    println!("\n>>> HQC-128 KeyGen benchmark (Code-Based KEM, NIST Round-4 Selected)");
    let source = assemble_kernel_source().expect("Failed to assemble HQC-128 kernel source");
    let opts = variant.build_options();
    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "hqc128_keygen", &opts)
        .expect("Failed to initialize OpenCL wrapper");

    let mut seeds = gen_u32_data(cfg.batch_size * KG_SEED_U32, 0x4851_C128_0001u64);
    let mut pks = vec![0u32; cfg.batch_size * PK_U32];
    let mut sks = vec![0u32; cfg.batch_size * SK_U32];

    let mut bufs = wrapper
        .initialize_buffers(
            &[seeds.len(), pks.len(), sks.len()],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("Failed to init HQC-128 KeyGen buffers");

    bench::run_sweep(&mut wrapper, &mut bufs, &mut [&mut seeds, &mut pks, &mut sks], cfg);

    let mut seen: HashSet<[u32; 4]> = HashSet::with_capacity(cfg.batch_size);
    for (idx, chunk) in pks.chunks_exact(PK_U32).enumerate() {
        let fp = [chunk[0], chunk[1], chunk[2], chunk[3]];
        assert!(seen.insert(fp), "HQC-128 KeyGen duplicate pk at {}", idx);
    }
    println!(
        "[VERIFY PASS] HQC-128 KeyGen | {} unique keypairs generated.",
        cfg.batch_size
    );
}

pub fn bench_encaps(variant: HqcVariant, cfg: BenchConfig) {
    println!("\n>>> HQC-128 Encaps benchmark");
    let source = assemble_kernel_source().expect("Failed to assemble HQC-128 kernel source");
    let opts = variant.build_options();
    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "hqc128_keygen", &opts)
        .expect("Failed to initialize OpenCL wrapper");

    let setup_wg = 64.min(wrapper.max_work_group_size()).min(cfg.batch_size);
    let mut kg_seeds = gen_u32_data(cfg.batch_size * KG_SEED_U32, 0x4851_C128_0010u64);
    let mut pks = vec![0u32; cfg.batch_size * PK_U32];
    let mut sks = vec![0u32; cfg.batch_size * SK_U32];
    let mut kg_bufs = wrapper
        .initialize_buffers(
            &[kg_seeds.len(), pks.len(), sks.len()],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("init kg buffers");
    wrapper
        .run_profiled(&mut kg_bufs, &mut [&mut kg_seeds, &mut pks, &mut sks], cfg.batch_size, setup_wg)
        .expect("keygen setup failed");

    let mut enc_seeds = gen_u32_data(cfg.batch_size * ENC_SEED_U32, 0x4851_C128_0011u64);
    let mut cts = vec![0u32; cfg.batch_size * CT_U32];
    let mut ss = vec![0u32; cfg.batch_size * SS_U32];

    wrapper.set_kernel("hqc128_encaps").expect("set hqc128_encaps");
    let mut enc_bufs = wrapper
        .initialize_buffers(
            &[pks.len(), enc_seeds.len(), cts.len(), ss.len()],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("init encaps buffers");

    bench::run_sweep(
        &mut wrapper,
        &mut enc_bufs,
        &mut [&mut pks, &mut enc_seeds, &mut cts, &mut ss],
        cfg,
    );

    let mut seen: HashSet<[u32; 4]> = HashSet::with_capacity(cfg.batch_size);
    for (idx, chunk) in ss.chunks_exact(SS_U32).enumerate() {
        let fp = [chunk[0], chunk[1], chunk[2], chunk[3]];
        assert!(seen.insert(fp), "HQC-128 Encaps duplicate ss at {}", idx);
    }
    println!(
        "[VERIFY PASS] HQC-128 Encaps | {} unique ciphertexts & shared secrets generated.",
        cfg.batch_size
    );
}

pub fn bench_decaps(variant: HqcVariant, cfg: BenchConfig) {
    println!("\n>>> HQC-128 Decaps benchmark");
    let source = assemble_kernel_source().expect("Failed to assemble HQC-128 kernel source");
    let opts = variant.build_options();
    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "hqc128_keygen", &opts)
        .expect("Failed to initialize OpenCL wrapper");

    let setup_wg = 64.min(wrapper.max_work_group_size()).min(cfg.batch_size);
    let mut kg_seeds = gen_u32_data(cfg.batch_size * KG_SEED_U32, 0x4851_C128_0020u64);
    let mut pks = vec![0u32; cfg.batch_size * PK_U32];
    let mut sks = vec![0u32; cfg.batch_size * SK_U32];
    let mut kg_bufs = wrapper
        .initialize_buffers(
            &[kg_seeds.len(), pks.len(), sks.len()],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("init kg buffers");
    wrapper
        .run_profiled(&mut kg_bufs, &mut [&mut kg_seeds, &mut pks, &mut sks], cfg.batch_size, setup_wg)
        .expect("keygen setup failed");

    let mut enc_seeds = gen_u32_data(cfg.batch_size * ENC_SEED_U32, 0x4851_C128_0021u64);
    let mut cts = vec![0u32; cfg.batch_size * CT_U32];
    let mut ss_enc = vec![0u32; cfg.batch_size * SS_U32];
    wrapper.set_kernel("hqc128_encaps").expect("set hqc128_encaps");
    let mut enc_bufs = wrapper
        .initialize_buffers(
            &[pks.len(), enc_seeds.len(), cts.len(), ss_enc.len()],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("init encaps buffers");
    wrapper
        .run_profiled(
            &mut enc_bufs,
            &mut [&mut pks, &mut enc_seeds, &mut cts, &mut ss_enc],
            cfg.batch_size,
            setup_wg,
        )
        .expect("encaps setup failed");

    let mut ss_dec = vec![0u32; cfg.batch_size * SS_U32];
    wrapper.set_kernel("hqc128_decaps").expect("set hqc128_decaps");
    let mut dec_bufs = wrapper
        .initialize_buffers(
            &[cts.len(), sks.len(), ss_dec.len()],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("init decaps buffers");

    bench::run_sweep(
        &mut wrapper,
        &mut dec_bufs,
        &mut [&mut cts, &mut sks, &mut ss_dec],
        cfg,
    );

    assert_eq!(ss_enc, ss_dec, "HQC-128 Decaps shared secret mismatch!");
    println!(
        "[VERIFY PASS] HQC-128 Decaps | {}/{} shared secrets matched Encaps byte-exact.",
        cfg.batch_size, cfg.batch_size
    );
}
