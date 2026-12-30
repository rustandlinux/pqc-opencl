# pqc-opencl

基于 **Rust (`opencl3`) + OpenCL** 的后量子密码（Post-Quantum Cryptography, PQC）跨平台 GPU 并行加速套件，单一代码库无缝运行于 **2016 年老款独立 GPU（NVIDIA Tesla P4，Pascal 架构、75W）** 与 **ARM 嵌入式 GPU（RK3588 Mali-G610）**。

### 核心亮点

- **覆盖 9 套主流后量子算法**（涵盖**格密码 + 哈希密码 + 编码密码**三大抗量子数学分支，标准 SHAKE / SHA-3 模式）：
  - **KEM**：`Kyber-512`、`Kyber-768`、`Kyber-1024`（NIST Round 3）、`Aigis-Enc-1`、`HQC-128`（NIST Round 4 选定基于编码备份标准）
  - **数字签名**：`ML-DSA-44`（FIPS 204）、`SLH-DSA-SHAKE-128f`（FIPS 205）、`Aigis-Sig-1`、`Falcon-512`（NIST Round 3 / FN-DSA）
- **零外部 C 构建依赖**：克隆仓库后直接 `cargo build --release` 即可编译运行；内置内核编译二进制磁盘缓存（`.cl_cache/`），二次运行毫秒级冷启动。
- **开箱正确性校验**：内置 GPU 闭环自检（密钥唯一性、加解密/签名验签一致、篡改拒绝），并支持与 `pqc_kyber` / `fips204` / `fips205` 逐字节交叉验证。
- **精细性能剖析**：基于 OpenCL Event Profiling 自动输出纯 Kernel、H2D、D2H 与端到端（E2E）吞吐。

---

## GPU 性能展示（2016 款 NVIDIA Tesla P4 vs RK3588 Mali-G610）

### 1. KEM 吞吐对比

![KEM Throughput](./assets/kem_throughput.svg)

### 2. 数字签名吞吐对比

![Signature Throughput](./assets/sig_throughput.svg)

### 3. 双平台实测汇总表（纯 GPU Kernel `ops/s`）

| 算法 | 类型 | Tesla P4 KeyGen | Tesla P4 Enc/Sign | Tesla P4 Dec/Ver | RK3588 Mali-G610 KeyGen | RK3588 Mali-G610 Enc/Sign | RK3588 Mali-G610 Dec/Ver |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kyber-512** | KEM | `1,321,742` | `995,639` | `712,360` | `96,317` | `68,711` | `67,270` |
| **Kyber-768** | KEM | `686,258` | `607,378` | `460,935` | `59,239` | `43,474` | `41,820` |
| **Kyber-1024** | KEM | `453,708` | `425,176` | `329,383` | `35,539` | `32,586` | `32,070` |
| **Aigis-Enc-1** | KEM | `1,320,277` | `958,689` | `742,268` | `75,880` | `35,315` | `38,135` |
| **HQC-128** | KEM | `47,112` | `21,388` | `14,507` | `—` | `—` | `—` |
| **ML-DSA-44** | SIG | `224,344` | `2,409` | `6,504` | `12,639` | `617` | `7,022` |
| **Aigis-Sig-1** | SIG | `302,832` | `6,684` | `209,807` | `14,201` | `786` | `7,071` |
| **SLH-DSA-SHAKE-128f** | SIG | `29,853` | `1,318` | `9,990` | `541` | `7` | `117` |
| **Falcon-512** | SIG | `43` | `8,453` | `758,078` | `2` | `119` | `85,089` |

> **性能特征说明**
> - **格签名 `Sign`（ML-DSA-44 / Aigis-Sig-1）低于 `KeyGen`**：算法本身采用 Fiat-Shamir 拒绝采样（期望重试 4~5 轮），在 GPU 16/32 路 SIMT 锁步执行下存在长尾发散（同组内只要 1 条线程重试，整组需陪跑）。
> - **纯哈希签名 `SLH-DSA-SHAKE-128f` 吞吐低于格密码**：单次签名需执行约 10 万次 64-bit `KeccakF1600`；在 20 SM 的 Tesla P4 上可达 `1,318 ops/s`，而在以 32-bit ALU 为主的移动端 Mali-G610 上受限于 64-bit 位运算模拟开销，吞吐明显受限。
> - **NTRU 格签名 `Falcon-512` 的 `KeyGen` 不适合 GPU、但 `Verify` 极其适合**：`KeyGen` 核心是高度串行的 512 阶多项式塔式大整数求解（`NTRUSolve`）与高斯采样拒绝重试，单线程局部工作区高达数十 KB 且控制流极度不规则，在 GPU 上会引发严重的寄存器溢出、线程私有栈溢写到主存与 SIMT 锁步发散（工业实践通常将 `KeyGen` 留在 CPU 执行，而将高频验签卸载至 GPU）；相比之下，`Verify` 仅需规整的纯整型 NTT 模乘与轻量 SHAKE256 哈希，在 2016 款 Tesla P4 与 RK3588 Mali-G610 上分别达到 `758,078 ops/s` 与 `85,089 ops/s`。
> - **基于编码 KEM `HQC-128` 吞吐低于格密码 KEM**：HQC-128 在 17,669 位二元循环多项式环上运算且包含 2.2 KB 公钥、4.4 KB 密文与 Reed-Solomon + Reed-Muller 串联译码，单次运算量显著高于 256 阶小模数 NTT 格密码；在 2016 款 Tesla P4 上仍可达 `47,112` KeyGen / `21,388` Encaps / `14,507` Decaps `ops/s`。

---

## 快速开始（编译与运行手册）

### 环境要求

- Rust 工具链（`cargo` / `rustc`，Edition 2021）
- 支持 OpenCL 的 GPU 驱动与 ICD loader（`libOpenCL.so`）

### 1. 本机编译

```bash
cargo build --release
```

查看当前机器可用的 OpenCL 平台与设备：

```bash
./target/release/pqc_opencl info
```

### 2. 运行性能基准

#### 独立 GPU（如 2016 款 NVIDIA Tesla P4）

```bash
# Kyber-512 / 768 / 1024 全原语
./target/release/pqc_opencl kyber all all --batch 40960 --warmup 1 --iters 5

# Aigis-Enc-1 全原语
./target/release/pqc_opencl aigis-enc 1 all --batch 40960 --warmup 1 --iters 5

# HQC-128 全原语（基于编码）
./target/release/pqc_opencl hqc 128 all --batch 4096 --warmup 1 --iters 3

# ML-DSA-44 / Aigis-Sig-1 全原语
./target/release/pqc_opencl ml-dsa 44 all --batch 4096 --warmup 1 --iters 3 --wg 64
./target/release/pqc_opencl aigis-sig 1 all --batch 4096 --warmup 1 --iters 3 --wg 64

# SLH-DSA-SHAKE-128f
./target/release/pqc_opencl slh-dsa 128f keygen --batch 4096 --warmup 1 --iters 3 --wg 64
./target/release/pqc_opencl slh-dsa 128f sign   --batch 5120 --warmup 1 --iters 2 --wg 64
./target/release/pqc_opencl slh-dsa 128f verify --batch 4096 --warmup 1 --iters 3 --wg 64

# Falcon-512
./target/release/pqc_opencl falcon 512 keygen --batch 1280  --warmup 0 --iters 2 --wg 64
./target/release/pqc_opencl falcon 512 sign   --batch 5120  --warmup 1 --iters 3 --wg 64
./target/release/pqc_opencl falcon 512 verify --batch 40960 --warmup 1 --iters 5 --wg 128
```

#### 嵌入式 GPU（如 RK3588 Mali-G610）

```bash
# KEM
./pqc_opencl kyber all all --batch 4096 --warmup 1 --iters 5
./pqc_opencl aigis-enc 1 all --batch 4096 --warmup 1 --iters 5

# 格签名
./pqc_opencl ml-dsa 44 keygen --batch 1024 --warmup 1 --iters 3 --wg 256
./pqc_opencl ml-dsa 44 sign   --batch 1024 --warmup 1 --iters 3 --wg 32
./pqc_opencl ml-dsa 44 verify --batch 512  --warmup 1 --iters 3 --wg 32

./pqc_opencl aigis-sig 1 keygen --batch 1024 --warmup 1 --iters 3 --wg 256
./pqc_opencl aigis-sig 1 sign   --batch 1024 --warmup 1 --iters 3 --wg 32
./pqc_opencl aigis-sig 1 verify --batch 512  --warmup 1 --iters 3 --wg 64

# SLH-DSA-SHAKE-128f
./pqc_opencl slh-dsa 128f keygen --batch 1024 --warmup 1 --iters 2 --wg 32
./pqc_opencl slh-dsa 128f sign   --batch 128  --warmup 1 --iters 1 --wg 32
./pqc_opencl slh-dsa 128f verify --batch 256  --warmup 1 --iters 2 --wg 32

# Falcon-512
./pqc_opencl falcon 512 keygen --batch 4    --warmup 0 --iters 1 --wg 1
./pqc_opencl falcon 512 sign   --batch 128  --warmup 1 --iters 2 --wg 16
./pqc_opencl falcon 512 verify --batch 4096 --warmup 1 --iters 3 --wg 64
```

### 3. 运行独立软件库逐字节交叉验证

```bash
# 默认运行 Kyber-768 (pqc_kyber) + ML-DSA-44 (fips204) + SLH-DSA-SHAKE-128f (fips205)
cargo test --release -- --nocapture --test-threads=1

# 切换验证 Kyber-512 / Kyber-1024
cargo test --release --features verify-kyber512 -- --nocapture --test-threads=1
cargo test --release --features verify-kyber1024 -- cross_verify_gpu_kyber --nocapture --test-threads=1
```

### 4. aarch64 交叉编译部署（RK3588）

配置好 `aarch64-unknown-linux-gnu` 交叉编译环境后执行：

```bash
cargo build --release --target aarch64-unknown-linux-gnu
```

将 `target/aarch64-unknown-linux-gnu/release/pqc_opencl` 与 `kernels/` 目录复制到目标板同一目录下即可运行。

---

## 目录结构

```text
pqc-opencl/
├── Cargo.toml
├── LICENSE
├── README.md
├── assets/         # 性能对比图表（SVG）
├── kernels/        # OpenCL 内核源码（common / kyber / ml_dsa / slh_dsa / aigis_sig / aigis_enc / falcon / hqc）
└── src/            # Rust OpenCL 宿主调度、CLI 与测试
```

---

## 致谢与许可证

- 本项目 OpenCL 内核基于上游开源参考实现最小化移植：`pq-crystals/kyber`（Round 3）、`pqcrypto-cn/PQMagic` 与 `PQClean/PQClean`（`falcon-512/clean`、`hqc-128/clean`）。
- 本项目宿主代码遵循 [Apache-2.0](./LICENSE) 许可证；`kernels/` 中各算法参考实现保留原上游许可证声明。
