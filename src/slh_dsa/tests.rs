use super::*;
use fips205::slh_dsa_shake_128f;
use fips205::traits::{KeyGen, SerDes, Signer, Verifier};

#[test]
fn cross_verify_gpu_slh_dsa_shake_128f_against_fips205() {
    const TEST_COUNT: usize = 16;
    let variant = SlhDsaVariant::Shake128f;
    let p = variant.params();

    assert_eq!(p.pk_bytes, slh_dsa_shake_128f::PK_LEN);
    assert_eq!(p.sk_bytes, slh_dsa_shake_128f::SK_LEN);
    assert_eq!(p.sig_bytes, slh_dsa_shake_128f::SIG_LEN);

    let source = assemble_kernel_source().expect("Failed to assemble SLH-DSA kernel source");
    let build_opts = variant.build_options();

    let mut rng = SplitMix64::new(0x534C_485F_3132_3846u64);
    let mut seeds_u32: Vec<u32> = vec![0u32; TEST_COUNT * p.seed_u32()];
    for v in seeds_u32.iter_mut().skip(p.seed_u32()) {
        *v = rng.next_u32();
    }
    let mut gpu_kps: Vec<u32> = vec![0u32; TEST_COUNT * p.keypair_u32()];

    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "compute_keygen", &build_opts)
        .expect("Failed to init OpenCL wrapper");
    let local_size = 16.min(wrapper.max_work_group_size());

    // 1. GPU KeyGen vs fips205::slh_dsa_shake_128f::kg_from_seed
    let mut kg_bufs = wrapper
        .initialize_buffers(
            &[seeds_u32.len(), gpu_kps.len()],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("Failed to init KeyGen buffers");
    wrapper
        .run_profiled(&mut kg_bufs, &mut [&mut seeds_u32, &mut gpu_kps], TEST_COUNT, local_size)
        .expect("GPU compute_keygen failed");

    let mut pks_u32: Vec<u32> = Vec::with_capacity(TEST_COUNT * p.pk_u32());
    let mut sks_u32: Vec<u32> = Vec::with_capacity(TEST_COUNT * p.sk_u32());
    let mut ref_pks = Vec::with_capacity(TEST_COUNT);
    let mut ref_sks = Vec::with_capacity(TEST_COUNT);

    for k in 0..TEST_COUNT {
        let seed_bytes = bench::u32_to_bytes_exact(
            &seeds_u32[k * p.seed_u32()..(k + 1) * p.seed_u32()],
            p.seed_bytes,
        );
        let sk_seed: [u8; 16] = seed_bytes[0..16].try_into().unwrap();
        let sk_prf: [u8; 16] = seed_bytes[16..32].try_into().unwrap();
        let pk_seed: [u8; 16] = seed_bytes[32..48].try_into().unwrap();
        let (ref_pk, ref_sk) = slh_dsa_shake_128f::KG::keygen_with_seeds(&sk_seed, &sk_prf, &pk_seed);

        let kp = &gpu_kps[k * p.keypair_u32()..(k + 1) * p.keypair_u32()];
        let gpu_pk = bench::u32_to_bytes_exact(&kp[..p.pk_u32()], p.pk_bytes);
        let gpu_sk = bench::u32_to_bytes_exact(&kp[p.pk_u32()..], p.sk_bytes);

        assert_eq!(
            gpu_pk.as_slice(),
            ref_pk.clone().into_bytes().as_slice(),
            "SLH-DSA-SHAKE-128f Case {}: GPU pk differs from fips205!",
            k
        );
        assert_eq!(
            gpu_sk.as_slice(),
            ref_sk.clone().into_bytes().as_slice(),
            "SLH-DSA-SHAKE-128f Case {}: GPU sk differs from fips205!",
            k
        );

        pks_u32.extend_from_slice(&kp[..p.pk_u32()]);
        sks_u32.extend_from_slice(&kp[p.pk_u32()..]);
        ref_pks.push(ref_pk);
        ref_sks.push(ref_sk);
    }

    // 2. GPU Sign vs fips205::try_sign_with_seed (or deterministic optrand = pk_seed)
    let mut msgs_u32: Vec<u32> = (0..TEST_COUNT * p.msg_u32())
        .map(|_| rng.next_u32())
        .collect();
    // Use deterministic optrand = pk_seed so we can match fips205 deterministic signing bit-for-bit!
    let mut optrands_u32: Vec<u32> = Vec::with_capacity(TEST_COUNT * p.optrand_u32());
    for k in 0..TEST_COUNT {
        let pk_seed_words = &pks_u32[k * p.pk_u32()..k * p.pk_u32() + p.optrand_u32()];
        optrands_u32.extend_from_slice(pk_seed_words);
    }
    let mut gpu_sigs_u32: Vec<u32> = vec![0u32; TEST_COUNT * p.sig_u32()];

    let mut sign_bufs = wrapper
        .initialize_buffers(
            &[
                sks_u32.len(),
                msgs_u32.len(),
                optrands_u32.len(),
                gpu_sigs_u32.len(),
                TEST_COUNT * 8,
            ],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_WRITE,
                opencl3::memory::CL_MEM_READ_WRITE,
            ],
        )
        .expect("Failed to init Sign buffers");
    run_sign_multipass(
        &mut wrapper,
        &mut sign_bufs,
        &sks_u32,
        &msgs_u32,
        &optrands_u32,
        &mut gpu_sigs_u32,
        p.d_layers,
        TEST_COUNT,
        local_size,
    )
    .expect("GPU compute_sign (multipass) failed");

    let mut ref_sigs_u32: Vec<u32> = Vec::with_capacity(TEST_COUNT * p.sig_u32());
    let mut ref_sigs_bad_u32: Vec<u32> = Vec::with_capacity(TEST_COUNT * p.sig_u32());

    for k in 0..TEST_COUNT {
        let msg_bytes = bench::u32_to_bytes_exact(
            &msgs_u32[k * p.msg_u32()..(k + 1) * p.msg_u32()],
            p.msg_bytes,
        );
        let ref_sig = ref_sks[k]
            .try_sign(&msg_bytes, &[], false)
            .expect("fips205 deterministic try_sign failed");
        let gpu_sig = bench::u32_to_bytes_exact(
            &gpu_sigs_u32[k * p.sig_u32()..(k + 1) * p.sig_u32()],
            p.sig_bytes,
        );

        assert_eq!(
            gpu_sig.as_slice(),
            ref_sig.as_slice(),
            "SLH-DSA-SHAKE-128f Case {}: GPU sig differs from fips205!",
            k
        );
        let gpu_sig_arr: [u8; slh_dsa_shake_128f::SIG_LEN] = gpu_sig.try_into().unwrap();
        assert!(
            ref_pks[k].verify(&msg_bytes, &gpu_sig_arr, &[]),
            "SLH-DSA-SHAKE-128f Case {}: fips205 rejected GPU sig!",
            k
        );

        ref_sigs_u32.extend_from_slice(&bench::bytes_to_u32_padded(&ref_sig, p.sig_u32()));
        let mut bad_sig = ref_sig;
        bad_sig[0] ^= 0x01;
        ref_sigs_bad_u32.extend_from_slice(&bench::bytes_to_u32_padded(&bad_sig, p.sig_u32()));
    }

    // 3. GPU Verify on fips205 valid + tampered signatures
    let mut gpu_res_ok: Vec<u32> = vec![0u32; TEST_COUNT];
    let mut gpu_res_bad: Vec<u32> = vec![0u32; TEST_COUNT];
    wrapper
        .set_kernel("compute_verify")
        .expect("Failed to switch to compute_verify");
    let mut ver_bufs = wrapper
        .initialize_buffers(
            &[pks_u32.len(), msgs_u32.len(), ref_sigs_u32.len(), gpu_res_ok.len()],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
            ],
        )
        .expect("Failed to init Verify buffers");

    wrapper
        .run_profiled(
            &mut ver_bufs,
            &mut [&mut pks_u32, &mut msgs_u32, &mut ref_sigs_u32, &mut gpu_res_ok],
            TEST_COUNT,
            local_size,
        )
        .expect("GPU compute_verify (valid) failed");
    wrapper
        .run_profiled(
            &mut ver_bufs,
            &mut [&mut pks_u32, &mut msgs_u32, &mut ref_sigs_bad_u32, &mut gpu_res_bad],
            TEST_COUNT,
            local_size,
        )
        .expect("GPU compute_verify (tampered) failed");

    for k in 0..TEST_COUNT {
        assert_eq!(gpu_res_ok[k], 1, "SLH-DSA-SHAKE-128f Case {}: GPU rejected valid sig!", k);
        assert_eq!(gpu_res_bad[k], 0, "SLH-DSA-SHAKE-128f Case {}: GPU accepted tampered sig!", k);
    }

    println!(
        "[CROSS-VERIFY PASS] SLH-DSA-SHAKE-128f: {}/{} cases match fips205 bit-for-bit (KeyGen + Sign + Verify + tamper reject).",
        TEST_COUNT, TEST_COUNT
    );
}
