use opencl3::command_queue::CommandQueue;
use opencl3::context::Context;
use opencl3::device::Device;
use opencl3::kernel::{ExecuteKernel, Kernel};
use opencl3::memory::Buffer;
use opencl3::program::Program;
use opencl3::types::{cl_command_queue_properties, cl_uint};

pub struct BufferWithFlags {
    buffer: Buffer<cl_uint>,
    flag: u64,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RunTiming {
    pub end_to_end_us: u128,
    pub h2d_us: u128,
    pub kernel_us: u128,
    pub d2h_us: u128,
}

pub struct OpenCLWrapper {
    context: Context,
    program: Program,
    command_queue: CommandQueue,
    kernel: Kernel,
    max_work_group_size: usize,
}

pub fn device_supports_cl20(platform_index: usize, device_index: usize) -> bool {
    let Ok(platforms) = opencl3::platform::get_platforms() else {
        return false;
    };
    let Some(platform) = platforms.get(platform_index) else {
        return false;
    };
    let Ok(devices) = platform.get_devices(opencl3::device::CL_DEVICE_TYPE_ALL) else {
        return false;
    };
    let Some(&dev_id) = devices.get(device_index) else {
        return false;
    };
    let dev = Device::new(dev_id);
    let c_ver = dev.opencl_c_version().unwrap_or_default();
    c_ver.contains("OpenCL C 2.") || c_ver.contains("OpenCL C 3.")
}

pub fn print_platform_info() -> Result<(), String> {
    let platforms = opencl3::platform::get_platforms().map_err(|e| format!("get_platforms: {e}"))?;
    for (pi, platform) in platforms.iter().enumerate() {
        println!(
            "Platform #{}: {} ({})",
            pi,
            platform.name().unwrap_or_default().trim(),
            platform.version().unwrap_or_default().trim()
        );
        let devices = platform
            .get_devices(opencl3::device::CL_DEVICE_TYPE_ALL)
            .map_err(|e| format!("get_devices: {e}"))?;
        for (di, dev_id) in devices.iter().enumerate() {
            let dev = Device::new(*dev_id);
            println!(
                "  Device #{}: {} | {} | {} | CU={} | max_wg={}",
                di,
                dev.name().unwrap_or_default().trim(),
                dev.version().unwrap_or_default().trim(),
                dev.opencl_c_version().unwrap_or_default().trim(),
                dev.max_compute_units().unwrap_or(0),
                dev.max_work_group_size().unwrap_or(0)
            );
        }
    }
    Ok(())
}

fn fnv1a64(parts: &[&[u8]]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for &b in *part {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

impl OpenCLWrapper {
    pub fn new(
        platform_index: usize,
        device_index: usize,
        kernel_source: &str,
        kernel_name: &str,
        build_options: &str,
    ) -> Result<Self, String> {
        let platforms =
            opencl3::platform::get_platforms().map_err(|_| "Failed to get OpenCL platforms.")?;
        let platform = platforms
            .get(platform_index)
            .ok_or("Invalid OpenCL platform index.")?;

        let devices = platform
            .get_devices(opencl3::device::CL_DEVICE_TYPE_ALL)
            .map_err(|_| "Failed to get OpenCL devices.")?;
        let device_id = *devices
            .get(device_index)
            .ok_or("Invalid OpenCL device index.")?;
        let device = Device::new(device_id);

        let dev_name = device.name().unwrap_or_default();
        let dev_ver = device.version().unwrap_or_default();
        let dev_c_ver = device.opencl_c_version().unwrap_or_default();
        println!(
            "OpenCL Device: {} ({} | {})",
            dev_name.trim(),
            dev_ver.trim(),
            dev_c_ver.trim()
        );

        let context = Context::from_device(&device).map_err(|_| "Failed to create context.")?;
        let cache_key = fnv1a64(&[
            dev_name.trim().as_bytes(),
            dev_ver.trim().as_bytes(),
            build_options.as_bytes(),
            kernel_source.as_bytes(),
        ]);
        let cache_dir = std::path::Path::new("./.cl_cache");
        let cache_path = cache_dir.join(format!("{:016x}.bin", cache_key));

        let build_start = std::time::Instant::now();
        let mut cached_program: Option<Program> = None;
        if let Ok(bin) = std::fs::read(&cache_path) {
            if !bin.is_empty() {
                if let Ok(mut p) =
                    unsafe { Program::create_from_binary(&context, &[device_id], &[bin.as_slice()]) }
                {
                    if p.build(&[device_id], build_options).is_ok() {
                        println!(
                            "Program loaded from binary cache (options='{}') in {:?}",
                            build_options,
                            build_start.elapsed()
                        );
                        cached_program = Some(p);
                    }
                }
            }
        }

        let program = match cached_program {
            Some(p) => p,
            None => {
                let mut p = Program::create_from_source(&context, kernel_source)
                    .map_err(|_| "Failed to create program.")?;
                if p.build(&[device_id], build_options).is_err() {
                    let log = p
                        .get_build_log(device.id())
                        .unwrap_or_else(|_| "Failed to retrieve build log.".to_string());
                    return Err(format!(
                        "Failed to build OpenCL program (options='{}'):\n{}",
                        build_options, log
                    ));
                }
                println!(
                    "Program built (options='{}') in {:?}",
                    build_options,
                    build_start.elapsed()
                );
                if let Ok(bins) = p.get_binaries() {
                    if let Some(bin) = bins.first() {
                        if !bin.is_empty() {
                            let _ = std::fs::create_dir_all(cache_dir);
                            let _ = std::fs::write(&cache_path, bin);
                        }
                    }
                }
                p
            }
        };

        let kernel = Kernel::create(&program, kernel_name)
            .map_err(|_| format!("Failed to create kernel '{}'.", kernel_name))?;

        let properties: cl_command_queue_properties =
            opencl3::command_queue::CL_QUEUE_PROFILING_ENABLE as u64;
        let command_queue = unsafe {
            CommandQueue::create_with_properties(&context, device.id(), properties, 0)
        }
        .map_err(|_| "Failed to create command queue.")?;

        let max_work_group_size = device.max_work_group_size().unwrap_or(256);

        Ok(Self {
            context,
            program,
            command_queue,
            kernel,
            max_work_group_size,
        })
    }

    pub fn set_kernel(&mut self, kernel_name: &str) -> Result<(), String> {
        self.kernel = Kernel::create(&self.program, kernel_name)
            .map_err(|_| format!("Failed to create kernel '{}'.", kernel_name))?;
        Ok(())
    }

    pub fn max_work_group_size(&self) -> usize {
        self.max_work_group_size
    }

    pub fn initialize_buffers(
        &self,
        sizes: &[usize],
        flags: &[u64],
    ) -> Result<Vec<BufferWithFlags>, String> {
        if sizes.len() != flags.len() {
            return Err("Sizes and flags lengths must match.".to_string());
        }
        let mut buffers = Vec::with_capacity(sizes.len());
        for (i, &size) in sizes.iter().enumerate() {
            let buffer = unsafe {
                Buffer::<cl_uint>::create(&self.context, flags[i], size, std::ptr::null_mut())
            }
            .map_err(|_| format!("Failed to create buffer {} (len={} u32).", i, size))?;
            buffers.push(BufferWithFlags {
                buffer,
                flag: flags[i],
            });
        }
        Ok(buffers)
    }

    pub fn run_profiled(
        &mut self,
        buffers: &mut [BufferWithFlags],
        buffer_user: &mut [&mut [u32]],
        global_size: usize,
        local_size: usize,
    ) -> Result<RunTiming, String> {
        let start_time = std::time::Instant::now();
        let buffer_count = buffers.len();

        let mut h2d_ns: u64 = 0;
        for (i, buf) in buffers.iter_mut().take(buffer_count).enumerate() {
            if buf.flag == opencl3::memory::CL_MEM_READ_WRITE
                || buf.flag == opencl3::memory::CL_MEM_READ_ONLY
            {
                let write_event = unsafe {
                    self.command_queue.enqueue_write_buffer(
                        &mut buf.buffer,
                        opencl3::types::CL_TRUE,
                        0,
                        buffer_user[i],
                        &[],
                    )
                }
                .map_err(|_| format!("Failed to write buffer {}.", i))?;
                write_event.wait().map_err(|_| "Failed to wait write event.")?;
                if let (Ok(s), Ok(e)) = (
                    write_event.profiling_command_start(),
                    write_event.profiling_command_end(),
                ) {
                    h2d_ns = h2d_ns.saturating_add(e.saturating_sub(s));
                }
            }
        }

        let mut exec = ExecuteKernel::new(&self.kernel);
        for buf in buffers.iter() {
            unsafe {
                exec.set_arg(&buf.buffer);
            }
        }

        let kernel_event = unsafe {
            exec.set_global_work_size(global_size)
                .set_local_work_size(local_size)
                .set_global_work_offset(0)
                .enqueue_nd_range(&self.command_queue)
        }
        .map_err(|e| format!("Failed to enqueue kernel (gws={}, lws={}): {}", global_size, local_size, e))?;

        kernel_event
            .wait()
            .map_err(|_| "Failed to wait kernel event.")?;
        let kernel_ns = match (
            kernel_event.profiling_command_start(),
            kernel_event.profiling_command_end(),
        ) {
            (Ok(s), Ok(e)) => e.saturating_sub(s),
            _ => 0,
        };

        let mut d2h_ns: u64 = 0;
        for (i, buf) in buffers.iter_mut().take(buffer_count).enumerate() {
            if buf.flag == opencl3::memory::CL_MEM_READ_WRITE
                || buf.flag == opencl3::memory::CL_MEM_WRITE_ONLY
            {
                let read_event = unsafe {
                    self.command_queue.enqueue_read_buffer(
                        &mut buf.buffer,
                        opencl3::types::CL_TRUE,
                        0,
                        buffer_user[i],
                        &[kernel_event.get()],
                    )
                }
                .map_err(|_| format!("Failed to read buffer {}.", i))?;
                read_event.wait().map_err(|_| "Failed to wait read event.")?;
                if let (Ok(s), Ok(e)) = (
                    read_event.profiling_command_start(),
                    read_event.profiling_command_end(),
                ) {
                    d2h_ns = d2h_ns.saturating_add(e.saturating_sub(s));
                }
            }
        }

        let end_to_end_us = start_time.elapsed().as_micros();
        Ok(RunTiming {
            end_to_end_us,
            h2d_us: (h2d_ns as u128 + 500) / 1000,
            kernel_us: (kernel_ns as u128 + 500) / 1000,
            d2h_us: (d2h_ns as u128 + 500) / 1000,
        })
    }

    pub fn write_buffer(&self, buf: &mut BufferWithFlags, data: &[u32]) -> Result<u64, String> {
        let write_event = unsafe {
            self.command_queue.enqueue_write_buffer(
                &mut buf.buffer,
                opencl3::types::CL_TRUE,
                0,
                data,
                &[],
            )
        }
        .map_err(|_| "Failed to write buffer.".to_string())?;
        write_event
            .wait()
            .map_err(|_| "Failed to wait write event.".to_string())?;
        Ok(match (
            write_event.profiling_command_start(),
            write_event.profiling_command_end(),
        ) {
            (Ok(s), Ok(e)) => e.saturating_sub(s),
            _ => 0,
        })
    }

    pub fn read_buffer(&self, buf: &mut BufferWithFlags, data: &mut [u32]) -> Result<u64, String> {
        let read_event = unsafe {
            self.command_queue.enqueue_read_buffer(
                &mut buf.buffer,
                opencl3::types::CL_TRUE,
                0,
                data,
                &[],
            )
        }
        .map_err(|_| "Failed to read buffer.".to_string())?;
        read_event
            .wait()
            .map_err(|_| "Failed to wait read event.".to_string())?;
        Ok(match (
            read_event.profiling_command_start(),
            read_event.profiling_command_end(),
        ) {
            (Ok(s), Ok(e)) => e.saturating_sub(s),
            _ => 0,
        })
    }

    pub fn run_kernel_only(
        &self,
        buffers: &[&BufferWithFlags],
        global_size: usize,
        local_size: usize,
    ) -> Result<u64, String> {
        let mut exec = ExecuteKernel::new(&self.kernel);
        for buf in buffers.iter() {
            unsafe {
                exec.set_arg(&buf.buffer);
            }
        }
        let kernel_event = unsafe {
            exec.set_global_work_size(global_size)
                .set_local_work_size(local_size)
                .set_global_work_offset(0)
                .enqueue_nd_range(&self.command_queue)
        }
        .map_err(|e| {
            format!(
                "Failed to enqueue kernel (gws={}, lws={}): {}",
                global_size, local_size, e
            )
        })?;
        kernel_event
            .wait()
            .map_err(|_| "Failed to wait kernel event.".to_string())?;
        Ok(match (
            kernel_event.profiling_command_start(),
            kernel_event.profiling_command_end(),
        ) {
            (Ok(s), Ok(e)) => e.saturating_sub(s),
            _ => 0,
        })
    }
}

pub fn benchmark_opencl_kernel(
    wrapper: &mut OpenCLWrapper,
    buffers: &mut [BufferWithFlags],
    buffer_user: &mut [&mut [u32]],
    global_size: usize,
    local_size: usize,
    warmup_iters: usize,
    bench_iters: usize,
) -> Result<Vec<RunTiming>, String> {
    for _ in 0..warmup_iters {
        wrapper.run_profiled(buffers, buffer_user, global_size, local_size)?;
    }

    let mut timings = Vec::with_capacity(bench_iters);
    for _ in 0..bench_iters {
        let t = wrapper.run_profiled(buffers, buffer_user, global_size, local_size)?;
        timings.push(t);
    }
    Ok(timings)
}
