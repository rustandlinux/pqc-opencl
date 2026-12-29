use super::*;
use rand_core::{CryptoRng, Error as RngError, RngCore};

struct FixedSeedRng {
    bytes: Vec<u8>,
    pos: usize,
}

impl FixedSeedRng {
    fn new(bytes: Vec<u8>) -> Self {
        Self { bytes, pos: 0 }
    }
}

impl RngCore for FixedSeedRng {
    fn next_u32(&mut self) -> u32 {
        let mut buf = [0u8; 4];
        self.fill_bytes(&mut buf);
        u32::from_le_bytes(buf)
    }

    fn next_u64(&mut self) -> u64 {
        let mut buf = [0u8; 8];
        self.fill_bytes(&mut buf);
        u64::from_le_bytes(buf)
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        let end = self.pos + dest.len();
        dest.copy_from_slice(&self.bytes[self.pos..end]);
        self.pos = end;
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), RngError> {
        self.fill_bytes(dest);
        Ok(())
    }
}

impl CryptoRng for FixedSeedRng {}

fn active_variant() -> KyberVariant {
    #[cfg(feature = "verify-kyber512")]
    {
        KyberVariant::Kyber512
    }
    #[cfg(all(not(feature = "verify-kyber512"), feature = "verify-kyber1024"))]
    {
        KyberVariant::Kyber1024
    }
    #[cfg(all(not(feature = "verify-kyber512"), not(feature = "verify-kyber1024")))]
    {
        KyberVariant::Kyber768
    }
}

#[test]
fn cross_verify_gpu_kyber_keygen_against_pqc_kyber() {
    const TEST_KEYS: usize = 64;
    let variant = active_variant();
    let p = variant.params();

    assert_eq!(p.pk_bytes, pqc_kyber::KYBER_PUBLICKEYBYTES);
    assert_eq!(p.sk_bytes, pqc_kyber::KYBER_SECRETKEYBYTES);

    let source = assemble_kernel_source().expect("Failed to assemble kernel source");
    let build_opts = variant.build_options();

    // Case 0: all-zero seed; Cases 1..64: high-entropy seeds
    let mut rng = SplitMix64::new(0x4B59_4245_5200_0000u64 | (p.k as u64));
    let mut seeds_u32: Vec<u32> = vec![0u32; TEST_KEYS * p.seed_u32()];
    for v in seeds_u32.iter_mut().skip(p.seed_u32()) {
        *v = rng.next_u32();
    }
    let mut gpu_out: Vec<u32> = vec![0u32; TEST_KEYS * p.keypair_u32()];

    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "compute_keygen", &build_opts)
        .expect("Failed to init OpenCL wrapper");
    let mut buffers = wrapper
        .initialize_buffers(
            &[seeds_u32.len(), gpu_out.len()],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("Failed to init buffers");

    let local_size = 32.min(wrapper.max_work_group_size());
    wrapper
        .run_profiled(&mut buffers, &mut [&mut seeds_u32, &mut gpu_out], TEST_KEYS, local_size)
        .expect("GPU compute_keygen failed");

    let mut enc_rng_src = SplitMix64::new(0x4352_4F53_535F_5645u64 ^ (p.k as u64));

    for k in 0..TEST_KEYS {
        let seed_bytes: Vec<u8> = seeds_u32[k * p.seed_u32()..(k + 1) * p.seed_u32()]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let kp_bytes: Vec<u8> = gpu_out[k * p.keypair_u32()..(k + 1) * p.keypair_u32()]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let gpu_pk = &kp_bytes[..p.pk_bytes];
        let gpu_sk = &kp_bytes[p.pk_bytes..p.keypair_bytes()];

        let mut ref_rng = FixedSeedRng::new(seed_bytes);
        let ref_keys = pqc_kyber::keypair(&mut ref_rng).expect("pqc_kyber::keypair failed");

        assert_eq!(
            gpu_pk,
            ref_keys.public.as_slice(),
            "{} Key {}: GPU pk differs from pqc_kyber!",
            p.name,
            k
        );
        assert_eq!(
            gpu_sk,
            ref_keys.secret.as_slice(),
            "{} Key {}: GPU sk differs from pqc_kyber!",
            p.name,
            k
        );

        let enc_coins: Vec<u8> = (0..p.coins_u32())
            .flat_map(|_| enc_rng_src.next_u32().to_le_bytes())
            .collect();
        let mut enc_rng = FixedSeedRng::new(enc_coins);
        let (mut ct, ss_enc) =
            pqc_kyber::encapsulate(gpu_pk, &mut enc_rng).expect("pqc_kyber::encapsulate failed");
        let ss_dec = pqc_kyber::decapsulate(&ct, gpu_sk).expect("pqc_kyber::decapsulate failed");
        assert_eq!(ss_enc, ss_dec, "{} Key {}: Encaps/Decaps ss mismatch!", p.name, k);

        ct[0] ^= 0x01;
        let ss_bad_gpu =
            pqc_kyber::decapsulate(&ct, gpu_sk).expect("pqc_kyber::decapsulate (bad) failed");
        let ss_bad_ref = pqc_kyber::decapsulate(&ct, &ref_keys.secret)
            .expect("pqc_kyber::decapsulate (ref bad) failed");
        assert_ne!(ss_bad_gpu, ss_enc, "{} Key {}: tampered ct did not reject!", p.name, k);
        assert_eq!(ss_bad_gpu, ss_bad_ref, "{} Key {}: implicit reject mismatch!", p.name, k);
    }

    println!(
        "[CROSS-VERIFY PASS] {} KeyGen: {}/{} keypairs match pqc_kyber bit-for-bit (pk + sk + Encaps/Decaps + implicit reject).",
        p.name, TEST_KEYS, TEST_KEYS
    );
}

#[test]
fn cross_verify_gpu_kyber_encaps_decaps_against_pqc_kyber() {
    const TEST_COUNT: usize = 64;
    let variant = active_variant();
    let p = variant.params();

    assert_eq!(p.ct_bytes, pqc_kyber::KYBER_CIPHERTEXTBYTES);
    assert_eq!(p.ss_bytes, pqc_kyber::KYBER_SSBYTES);

    let source = assemble_kernel_source().expect("Failed to assemble kernel source");
    let build_opts = variant.build_options();

    let mut seed_rng = SplitMix64::new(0x454E_4344_4543_0000u64 | (p.k as u64));
    let mut pks_u32: Vec<u32> = Vec::with_capacity(TEST_COUNT * p.pk_u32());
    let mut sks_u32: Vec<u32> = Vec::with_capacity(TEST_COUNT * p.sk_u32());
    let mut coins_u32: Vec<u32> = Vec::with_capacity(TEST_COUNT * p.coins_u32());
    let mut ref_cts_u32: Vec<u32> = Vec::with_capacity(TEST_COUNT * p.ct_u32());
    let mut ref_cts_bad_u32: Vec<u32> = Vec::with_capacity(TEST_COUNT * p.ct_u32());

    let mut ref_sks: Vec<Vec<u8>> = Vec::with_capacity(TEST_COUNT);
    let mut ref_cts: Vec<Vec<u8>> = Vec::with_capacity(TEST_COUNT);
    let mut ref_sss: Vec<Vec<u8>> = Vec::with_capacity(TEST_COUNT);
    let mut ref_sss_bad: Vec<Vec<u8>> = Vec::with_capacity(TEST_COUNT);

    for _ in 0..TEST_COUNT {
        let key_seed: Vec<u8> = (0..p.seed_u32())
            .flat_map(|_| seed_rng.next_u32().to_le_bytes())
            .collect();
        let mut k_rng = FixedSeedRng::new(key_seed);
        let kp = pqc_kyber::keypair(&mut k_rng).expect("pqc_kyber::keypair failed");

        let coin_u32: Vec<u32> = (0..p.coins_u32()).map(|_| seed_rng.next_u32()).collect();
        let coin_bytes: Vec<u8> = coin_u32.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut e_rng = FixedSeedRng::new(coin_bytes);
        let (ct, ss) =
            pqc_kyber::encapsulate(&kp.public, &mut e_rng).expect("pqc_kyber::encapsulate failed");

        let mut ct_bad = ct;
        ct_bad[0] ^= 0x01;
        let ss_bad =
            pqc_kyber::decapsulate(&ct_bad, &kp.secret).expect("pqc_kyber::decapsulate (bad) failed");
        assert_ne!(ss_bad, ss);

        for chunk in kp.public.chunks_exact(4) {
            pks_u32.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        for chunk in kp.secret.chunks_exact(4) {
            sks_u32.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        coins_u32.extend_from_slice(&coin_u32);
        for chunk in ct.chunks_exact(4) {
            ref_cts_u32.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        for chunk in ct_bad.chunks_exact(4) {
            ref_cts_bad_u32.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }

        ref_sks.push(kp.secret.to_vec());
        ref_cts.push(ct.to_vec());
        ref_sss.push(ss.to_vec());
        ref_sss_bad.push(ss_bad.to_vec());
    }

    // Direction 1: GPU compute_enc vs pqc_kyber::encapsulate
    let mut gpu_cts_u32: Vec<u32> = vec![0u32; TEST_COUNT * p.ct_u32()];
    let mut gpu_ss_enc_u32: Vec<u32> = vec![0u32; TEST_COUNT * p.ss_u32()];
    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "compute_enc", &build_opts)
        .expect("Failed to init compute_enc wrapper");
    let mut enc_bufs = wrapper
        .initialize_buffers(
            &[
                pks_u32.len(),
                coins_u32.len(),
                gpu_cts_u32.len(),
                gpu_ss_enc_u32.len(),
            ],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("Failed to init compute_enc buffers");
    let local_size = 32.min(wrapper.max_work_group_size());
    wrapper
        .run_profiled(
            &mut enc_bufs,
            &mut [
                &mut pks_u32,
                &mut coins_u32,
                &mut gpu_cts_u32,
                &mut gpu_ss_enc_u32,
            ],
            TEST_COUNT,
            local_size,
        )
        .expect("GPU compute_enc failed");

    for k in 0..TEST_COUNT {
        let gpu_ct: Vec<u8> = gpu_cts_u32[k * p.ct_u32()..(k + 1) * p.ct_u32()]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let gpu_ss: Vec<u8> = gpu_ss_enc_u32[k * p.ss_u32()..(k + 1) * p.ss_u32()]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        assert_eq!(gpu_ct, ref_cts[k], "{} Case {}: GPU ct differs!", p.name, k);
        assert_eq!(gpu_ss, ref_sss[k], "{} Case {}: GPU ss differs!", p.name, k);

        let ref_dec_ss = pqc_kyber::decapsulate(&gpu_ct, &ref_sks[k])
            .expect("pqc_kyber::decapsulate on GPU ct failed");
        assert_eq!(ref_dec_ss.as_slice(), gpu_ss.as_slice());
    }

    // Direction 2: pqc_kyber::encapsulate -> GPU compute_dec (valid + tampered)
    let mut gpu_ss_dec_u32: Vec<u32> = vec![0u32; TEST_COUNT * p.ss_u32()];
    let mut gpu_ss_bad_u32: Vec<u32> = vec![0u32; TEST_COUNT * p.ss_u32()];
    wrapper
        .set_kernel("compute_dec")
        .expect("Failed to switch to compute_dec");
    let mut dec_bufs = wrapper
        .initialize_buffers(
            &[sks_u32.len(), ref_cts_u32.len(), gpu_ss_dec_u32.len()],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("Failed to init compute_dec buffers");

    wrapper
        .run_profiled(
            &mut dec_bufs,
            &mut [&mut sks_u32, &mut ref_cts_u32, &mut gpu_ss_dec_u32],
            TEST_COUNT,
            local_size,
        )
        .expect("GPU compute_dec (valid) failed");

    wrapper
        .run_profiled(
            &mut dec_bufs,
            &mut [&mut sks_u32, &mut ref_cts_bad_u32, &mut gpu_ss_bad_u32],
            TEST_COUNT,
            local_size,
        )
        .expect("GPU compute_dec (tampered) failed");

    for k in 0..TEST_COUNT {
        let gpu_ss_dec: Vec<u8> = gpu_ss_dec_u32[k * p.ss_u32()..(k + 1) * p.ss_u32()]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let gpu_ss_bad: Vec<u8> = gpu_ss_bad_u32[k * p.ss_u32()..(k + 1) * p.ss_u32()]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        assert_eq!(gpu_ss_dec, ref_sss[k], "{} Case {}: GPU decaps ss differs!", p.name, k);
        assert_ne!(gpu_ss_bad, ref_sss[k], "{} Case {}: GPU failed to reject tampered ct!", p.name, k);
        assert_eq!(
            gpu_ss_bad, ref_sss_bad[k],
            "{} Case {}: GPU implicit rejection secret differs!",
            p.name, k
        );
    }

    println!(
        "[CROSS-VERIFY PASS] {} Encaps/Decaps: {}/{} cases match pqc_kyber bit-for-bit (ct + ss + valid decaps + tampered implicit reject).",
        p.name, TEST_COUNT, TEST_COUNT
    );
}
