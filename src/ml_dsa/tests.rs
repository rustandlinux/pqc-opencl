use super::*;
use fips204::ml_dsa_44;
use fips204::traits::{KeyGen, SerDes, Signer, Verifier};

#[test]
fn cross_verify_gpu_ml_dsa_44_against_fips204() {
    const TEST_COUNT: usize = 32;
    let variant = MlDsaVariant::MlDsa44;
    let p = variant.params();

    assert_eq!(p.pk_bytes, ml_dsa_44::PK_LEN);
    assert_eq!(p.sk_bytes, ml_dsa_44::SK_LEN);
    assert_eq!(p.sig_bytes, ml_dsa_44::SIG_LEN);

    let source = assemble_kernel_source().expect("Failed to assemble ML-DSA kernel source");
    let build_opts = variant.build_options();

    // Case 0: all-zero seed; Cases 1..32: high-entropy seeds
    let mut rng = SplitMix64::new(0x4D4C_4453_415F_3434u64);
    let mut seeds_u32: Vec<u32> = vec![0u32; TEST_COUNT * p.seed_u32()];
    for v in seeds_u32.iter_mut().skip(p.seed_u32()) {
        *v = rng.next_u32();
    }
    let mut gpu_kps: Vec<u32> = vec![0u32; TEST_COUNT * p.keypair_u32()];

    let mut wrapper = OpenCLWrapper::new(0, 0, &source, "compute_keygen", &build_opts)
        .expect("Failed to init OpenCL wrapper");
    let local_size = 32.min(wrapper.max_work_group_size());

    // 1. GPU KeyGen vs fips204::ml_dsa_44::kg_from_seed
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
        let seed_bytes: Vec<u8> = seeds_u32[k * p.seed_u32()..(k + 1) * p.seed_u32()]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let xi: [u8; 32] = seed_bytes.try_into().unwrap();
        let (ref_pk, ref_sk) = ml_dsa_44::KG::keygen_from_seed(&xi);

        let kp_slice = &gpu_kps[k * p.keypair_u32()..(k + 1) * p.keypair_u32()];
        let gpu_pk_bytes = bench::u32_to_bytes_exact(&kp_slice[..p.pk_u32()], p.pk_bytes);
        let gpu_sk_bytes = bench::u32_to_bytes_exact(&kp_slice[p.pk_u32()..], p.sk_bytes);

        assert_eq!(
            gpu_pk_bytes.as_slice(),
            ref_pk.clone().into_bytes().as_slice(),
            "ML-DSA-44 Case {}: GPU pk differs from fips204!",
            k
        );
        assert_eq!(
            gpu_sk_bytes.as_slice(),
            ref_sk.clone().into_bytes().as_slice(),
            "ML-DSA-44 Case {}: GPU sk differs from fips204!",
            k
        );

        pks_u32.extend_from_slice(&kp_slice[..p.pk_u32()]);
        sks_u32.extend_from_slice(&kp_slice[p.pk_u32()..]);
        ref_pks.push(ref_pk);
        ref_sks.push(ref_sk);
    }

    // 2. GPU Sign vs fips204::try_sign_with_seed + fips204::verify
    let mut msgs_u32: Vec<u32> = (0..TEST_COUNT * p.msg_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut rnds_u32: Vec<u32> = (0..TEST_COUNT * p.rnd_u32())
        .map(|_| rng.next_u32())
        .collect();
    let mut gpu_sigs_u32: Vec<u32> = vec![0u32; TEST_COUNT * p.sig_u32()];

    wrapper
        .set_kernel("compute_sign")
        .expect("Failed to switch to compute_sign");
    let mut scratch_dummy: Vec<u32> = Vec::new();
    let mut sign_bufs = wrapper
        .initialize_buffers(
            &[
                sks_u32.len(),
                msgs_u32.len(),
                rnds_u32.len(),
                gpu_sigs_u32.len(),
                TEST_COUNT * p.sign_scratch_u32(),
            ],
            &[
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_READ_ONLY,
                opencl3::memory::CL_MEM_WRITE_ONLY,
                opencl3::memory::CL_MEM_READ_WRITE | opencl3::memory::CL_MEM_HOST_NO_ACCESS,
            ],
        )
        .expect("Failed to init Sign buffers");
    wrapper
        .run_profiled(
            &mut sign_bufs,
            &mut [
                &mut sks_u32,
                &mut msgs_u32,
                &mut rnds_u32,
                &mut gpu_sigs_u32,
                &mut scratch_dummy,
            ],
            TEST_COUNT,
            local_size,
        )
        .expect("GPU compute_sign failed");

    let mut ref_sigs_u32: Vec<u32> = Vec::with_capacity(TEST_COUNT * p.sig_u32());
    let mut ref_sigs_bad_u32: Vec<u32> = Vec::with_capacity(TEST_COUNT * p.sig_u32());

    for k in 0..TEST_COUNT {
        let msg_bytes = bench::u32_to_bytes_exact(
            &msgs_u32[k * p.msg_u32()..(k + 1) * p.msg_u32()],
            p.msg_bytes,
        );
        let rnd_bytes: [u8; 32] = bench::u32_to_bytes_exact(
            &rnds_u32[k * p.rnd_u32()..(k + 1) * p.rnd_u32()],
            p.rnd_bytes,
        )
        .try_into()
        .unwrap();

        let ref_sig = ref_sks[k]
            .try_sign_with_seed(&rnd_bytes, &msg_bytes, &[])
            .expect("fips204 try_sign_with_seed failed");
        let gpu_sig = bench::u32_to_bytes_exact(
            &gpu_sigs_u32[k * p.sig_u32()..(k + 1) * p.sig_u32()],
            p.sig_bytes,
        );

        assert_eq!(
            gpu_sig.as_slice(),
            ref_sig.as_slice(),
            "ML-DSA-44 Case {}: GPU sig differs from fips204!",
            k
        );
        let gpu_sig_arr: [u8; ml_dsa_44::SIG_LEN] = gpu_sig.try_into().unwrap();
        assert!(
            ref_pks[k].verify(&msg_bytes, &gpu_sig_arr, &[]),
            "ML-DSA-44 Case {}: fips204 rejected GPU sig!",
            k
        );

        ref_sigs_u32.extend_from_slice(&bench::bytes_to_u32_padded(&ref_sig, p.sig_u32()));
        let mut bad_sig = ref_sig;
        bad_sig[0] ^= 0x01;
        ref_sigs_bad_u32.extend_from_slice(&bench::bytes_to_u32_padded(&bad_sig, p.sig_u32()));
    }

    // 3. GPU Verify on fips204 valid & tampered signatures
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
        assert_eq!(gpu_res_ok[k], 1, "ML-DSA-44 Case {}: GPU rejected valid fips204 sig!", k);
        assert_eq!(gpu_res_bad[k], 0, "ML-DSA-44 Case {}: GPU accepted tampered sig!", k);
    }

    println!(
        "[CROSS-VERIFY PASS] ML-DSA-44: {}/{} cases match fips204 bit-for-bit (KeyGen + Sign + Verify + tamper reject).",
        TEST_COUNT, TEST_COUNT
    );
}
