mod aigis_enc;
mod aigis_sig;
mod bench;
mod falcon;
mod hqc;
mod kyber;
mod ml_dsa;
mod opencl;
mod slh_dsa;

use aigis_enc::AigisEncVariant;
use aigis_sig::AigisSigVariant;
use bench::BenchConfig;
use falcon::FalconVariant;
use hqc::HqcVariant;
use kyber::KyberVariant;
use ml_dsa::MlDsaVariant;
use slh_dsa::SlhDsaVariant;
use std::env;

fn print_usage(prog: &str) {
    println!("Usage:");
    println!("  {} info", prog);
    println!(
        "  {} kyber <512|768|1024|all> <keygen|enc|dec|all> [--batch N] [--warmup N] [--iters N] [--wg N]",
        prog
    );
    println!(
        "  {} ml-dsa <44> <keygen|sign|verify|all> [--batch N] [--warmup N] [--iters N] [--wg N]",
        prog
    );
    println!(
        "  {} aigis-enc <1> <keygen|enc|dec|all> [--batch N] [--warmup N] [--iters N] [--wg N]",
        prog
    );
    println!(
        "  {} aigis-sig <1> <keygen|sign|verify|all> [--batch N] [--warmup N] [--iters N] [--wg N]",
        prog
    );
    println!(
        "  {} slh-dsa <128f> <keygen|sign|verify|all> [--batch N] [--warmup N] [--iters N] [--wg N]",
        prog
    );
    println!(
        "  {} falcon <512> <keygen|sign|verify|all> [--batch N] [--warmup N] [--iters N] [--wg N]",
        prog
    );
    println!(
        "  {} hqc <128> <keygen|enc|dec|all> [--batch N] [--warmup N] [--iters N] [--wg N]",
        prog
    );
    println!("\nDefaults: --batch 8192 --warmup 1 --iters 5 (sweeps wg 32/64/128/256 unless --wg is set)");
}

fn parse_kyber_variants(arg: &str) -> Result<Vec<KyberVariant>, String> {
    match arg {
        "512" => Ok(vec![KyberVariant::Kyber512]),
        "768" => Ok(vec![KyberVariant::Kyber768]),
        "1024" => Ok(vec![KyberVariant::Kyber1024]),
        "all" => Ok(vec![
            KyberVariant::Kyber512,
            KyberVariant::Kyber768,
            KyberVariant::Kyber1024,
        ]),
        _ => Err(format!("Unknown Kyber variant '{}'. Expected 512|768|1024|all.", arg)),
    }
}

fn parse_bench_config(args: &[String]) -> Result<BenchConfig, String> {
    let mut cfg = BenchConfig::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--batch" => {
                i += 1;
                cfg.batch_size = args
                    .get(i)
                    .ok_or("Missing value for --batch")?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --batch integer")?;
            }
            "--warmup" => {
                i += 1;
                cfg.warmup_iters = args
                    .get(i)
                    .ok_or("Missing value for --warmup")?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --warmup integer")?;
            }
            "--iters" => {
                i += 1;
                cfg.bench_iters = args
                    .get(i)
                    .ok_or("Missing value for --iters")?
                    .parse::<usize>()
                    .map_err(|_| "Invalid --iters integer")?;
            }
            "--wg" => {
                i += 1;
                cfg.local_size_override = Some(
                    args.get(i)
                        .ok_or("Missing value for --wg")?
                        .parse::<usize>()
                        .map_err(|_| "Invalid --wg integer")?,
                );
            }
            other => return Err(format!("Unknown option '{}'", other)),
        }
        i += 1;
    }
    if cfg.batch_size == 0 || cfg.bench_iters == 0 {
        return Err("--batch and --iters must be > 0".to_string());
    }
    Ok(cfg)
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage(&args[0]);
        return;
    }

    match args[1].as_str() {
        "info" => {
            if let Err(e) = opencl::print_platform_info() {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
        "kyber" => {
            if args.len() < 4 {
                print_usage(&args[0]);
                std::process::exit(1);
            }
            let variants = parse_kyber_variants(&args[2]).unwrap_or_else(|e| {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            });
            let op = args[3].as_str();
            let cfg = parse_bench_config(&args[4..]).unwrap_or_else(|e| {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            });
            for variant in variants {
                match op {
                    "keygen" => kyber::bench_keygen(variant, cfg),
                    "enc" => kyber::bench_encaps(variant, cfg),
                    "dec" => kyber::bench_decaps(variant, cfg),
                    "all" => {
                        kyber::bench_keygen(variant, cfg);
                        kyber::bench_encaps(variant, cfg);
                        kyber::bench_decaps(variant, cfg);
                    }
                    _ => {
                        eprintln!("Error: Unknown operation '{}'. Expected keygen|enc|dec|all.", op);
                        std::process::exit(1);
                    }
                }
            }
        }
        "ml-dsa" => {
            if args.len() < 4 {
                print_usage(&args[0]);
                std::process::exit(1);
            }
            let variant = match args[2].as_str() {
                "44" => MlDsaVariant::MlDsa44,
                other => {
                    eprintln!("Error: Unknown ML-DSA variant '{}'. Expected 44.", other);
                    std::process::exit(1);
                }
            };
            let op = args[3].as_str();
            let cfg = parse_bench_config(&args[4..]).unwrap_or_else(|e| {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            });
            match op {
                "keygen" => ml_dsa::bench_keygen(variant, cfg),
                "sign" => ml_dsa::bench_sign(variant, cfg),
                "verify" => ml_dsa::bench_verify(variant, cfg),
                "all" => {
                    ml_dsa::bench_keygen(variant, cfg);
                    ml_dsa::bench_sign(variant, cfg);
                    ml_dsa::bench_verify(variant, cfg);
                }
                _ => {
                    eprintln!("Error: Unknown operation '{}'. Expected keygen|sign|verify|all.", op);
                    std::process::exit(1);
                }
            }
        }
        "aigis-enc" => {
            if args.len() < 4 {
                print_usage(&args[0]);
                std::process::exit(1);
            }
            let variant = match args[2].as_str() {
                "1" => AigisEncVariant::AigisEnc1,
                other => {
                    eprintln!("Error: Unknown Aigis-Enc variant '{}'. Expected 1.", other);
                    std::process::exit(1);
                }
            };
            let op = args[3].as_str();
            let cfg = parse_bench_config(&args[4..]).unwrap_or_else(|e| {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            });
            match op {
                "keygen" => aigis_enc::bench_keygen(variant, cfg),
                "enc" => aigis_enc::bench_encaps(variant, cfg),
                "dec" => aigis_enc::bench_decaps(variant, cfg),
                "all" => {
                    aigis_enc::bench_keygen(variant, cfg);
                    aigis_enc::bench_encaps(variant, cfg);
                    aigis_enc::bench_decaps(variant, cfg);
                }
                _ => {
                    eprintln!("Error: Unknown operation '{}'. Expected keygen|enc|dec|all.", op);
                    std::process::exit(1);
                }
            }
        }
        "aigis-sig" => {
            if args.len() < 4 {
                print_usage(&args[0]);
                std::process::exit(1);
            }
            let variant = match args[2].as_str() {
                "1" => AigisSigVariant::AigisSig1,
                other => {
                    eprintln!("Error: Unknown Aigis-Sig variant '{}'. Expected 1.", other);
                    std::process::exit(1);
                }
            };
            let op = args[3].as_str();
            let cfg = parse_bench_config(&args[4..]).unwrap_or_else(|e| {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            });
            match op {
                "keygen" => aigis_sig::bench_keygen(variant, cfg),
                "sign" => aigis_sig::bench_sign(variant, cfg),
                "verify" => aigis_sig::bench_verify(variant, cfg),
                "all" => {
                    aigis_sig::bench_keygen(variant, cfg);
                    aigis_sig::bench_sign(variant, cfg);
                    aigis_sig::bench_verify(variant, cfg);
                }
                _ => {
                    eprintln!("Error: Unknown operation '{}'. Expected keygen|sign|verify|all.", op);
                    std::process::exit(1);
                }
            }
        }
        "slh-dsa" => {
            if args.len() < 4 {
                print_usage(&args[0]);
                std::process::exit(1);
            }
            let variant = match args[2].as_str() {
                "128f" | "shake-128f" => SlhDsaVariant::Shake128f,
                other => {
                    eprintln!("Error: Unknown SLH-DSA variant '{}'. Expected 128f.", other);
                    std::process::exit(1);
                }
            };
            let op = args[3].as_str();
            let cfg = parse_bench_config(&args[4..]).unwrap_or_else(|e| {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            });
            match op {
                "keygen" => slh_dsa::bench_keygen(variant, cfg),
                "sign" => slh_dsa::bench_sign(variant, cfg),
                "verify" => slh_dsa::bench_verify(variant, cfg),
                "all" => {
                    slh_dsa::bench_keygen(variant, cfg);
                    slh_dsa::bench_sign(variant, cfg);
                    slh_dsa::bench_verify(variant, cfg);
                }
                _ => {
                    eprintln!("Error: Unknown operation '{}'. Expected keygen|sign|verify|all.", op);
                    std::process::exit(1);
                }
            }
        }
        "falcon" => {
            if args.len() < 4 {
                print_usage(&args[0]);
                std::process::exit(1);
            }
            let variant = match args[2].as_str() {
                "512" => FalconVariant::Falcon512,
                other => {
                    eprintln!("Error: Unknown Falcon variant '{}'. Expected 512.", other);
                    std::process::exit(1);
                }
            };
            let op = args[3].as_str();
            let cfg = parse_bench_config(&args[4..]).unwrap_or_else(|e| {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            });
            match op {
                "keygen" => falcon::bench_keygen(variant, cfg),
                "sign" => falcon::bench_sign(variant, cfg),
                "verify" => falcon::bench_verify(variant, cfg),
                "all" => {
                    falcon::bench_keygen(variant, cfg);
                    falcon::bench_sign(variant, cfg);
                    falcon::bench_verify(variant, cfg);
                }
                _ => {
                    eprintln!("Error: Unknown operation '{}'. Expected keygen|sign|verify|all.", op);
                    std::process::exit(1);
                }
            }
        }
        "hqc" => {
            if args.len() < 4 {
                print_usage(&args[0]);
                std::process::exit(1);
            }
            let variant = match args[2].as_str() {
                "128" => HqcVariant::Hqc128,
                other => {
                    eprintln!("Error: Unknown HQC variant '{}'. Expected 128.", other);
                    std::process::exit(1);
                }
            };
            let op = args[3].as_str();
            let cfg = parse_bench_config(&args[4..]).unwrap_or_else(|e| {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            });
            match op {
                "keygen" => hqc::bench_keygen(variant, cfg),
                "enc" => hqc::bench_encaps(variant, cfg),
                "dec" => hqc::bench_decaps(variant, cfg),
                "all" => {
                    hqc::bench_keygen(variant, cfg);
                    hqc::bench_encaps(variant, cfg);
                    hqc::bench_decaps(variant, cfg);
                }
                _ => {
                    eprintln!("Error: Unknown operation '{}'. Expected keygen|enc|dec|all.", op);
                    std::process::exit(1);
                }
            }
        }
        _ => {
            print_usage(&args[0]);
            std::process::exit(1);
        }
    }
}
