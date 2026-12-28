//! The discrete GPU for kernels with cooperative matrices: one compute and
//! one transfer queue, another one for jobs beside these where it is asked
//! for, plain buffers by memory kind, each with an address
//! kernels can follow, pipelines with push and specialization constants,
//! recorded jobs with GPU timestamps. It brings no kernels of its own: the
//! engines and builds that use it do.

mod watch;

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Arc;

use ash::vk;

use crate::vram;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Mem {
	/// device local, not mapped
	Vram,
	/// host memory, write-combined
	HostWc,
	/// host memory, cached
	HostCached,
	/// device local and mapped (resizable BAR)
	Bar,
}

#[derive(Clone, Copy)]
pub struct Buf {
	buf: vk::Buffer,
	mem: vk::DeviceMemory,
	pub size: u64,
	/// the mapped bytes, null without a mapping
	pub ptr: *mut u8,
	/// where kernels find it (`GL_EXT_buffer_reference`)
	pub addr: u64,
	/// the bytes it takes of the card's memory
	vram: u64,
}

// SAFETY: plain handles; the mapped bytes are the owner's to synchronize
unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Buf {
	/// The mapped bytes as `n` values of `T`.
	#[allow(clippy::mut_from_ref)]
	pub fn slice<T: Copy>(&self, n: usize) -> &mut [T] {
		assert!(!self.ptr.is_null() && n * std::mem::size_of::<T>() <= self.size as usize);
		unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut T, n) }
	}
}

/// A timeline semaphore.
pub type Timeline = vk::Semaphore;

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Pipe {
	pipe: vk::Pipeline,
}

/// One dispatch: pipeline, buffers (none for a kernel that takes addresses
/// only), push constants, grid.
pub struct Disp<'a> {
	pub pipe: &'a Pipe,
	pub bufs: Vec<Buf>,
	pub push: Vec<u32>,
	pub grid: [u32; 3],
	/// The grid is here instead, at this byte: an earlier step writes it.
	pub args: Option<(Buf, u64)>,
}

struct Queue {
	q: vk::Queue,
	pool: vk::CommandPool,
	qf: u32,
}

/// The device behind [`Card`].
pub struct Device {
	entry: ash::Entry,
	inst: ash::Instance,
	pd: vk::PhysicalDevice,
	dev: ash::Device,
	comp: Queue,
	xfer: Queue,
	/// [`Card::aside`]
	side: Option<Queue>,
	ext_host: ash::ext::external_memory_host::Device,
	mp: vk::PhysicalDeviceMemoryProperties,
	/// the heap of the card's memory
	heap: usize,
	period: f64,
	/// workgroups a dispatch may have in x, y and z
	groups: [u32; 3],
	dsl: vk::DescriptorSetLayout,
	layout: vk::PipelineLayout,
	dpool: vk::DescriptorPool,
	/// bytes of the live buffers in the card's memory: this device's, and those
	/// of all devices of the process
	held: AtomicU64,
	all: &'static AtomicU64,
	/// Record with `SIMULTANEOUS_USE`. Only a benchmark turns it off: without
	/// it, driver 621.47 makes cooperative matrix kernels 6 to 120 times
	/// slower for 160 of every ~500 submissions once command buffers recorded
	/// later have run.
	pub simultaneous: AtomicBool,
	/// A job did not return. It may still use its buffers, so nothing is
	/// freed until [`Card::settle`].
	lost: AtomicBool,
	/// No job runs any more on the lost device, nor will one.
	over: AtomicBool,
	/// with `QWEN_CARD_DEBUG`
	watch: Option<watch::Watch>,
	pub name: String,
}

/// A handle of the device; jobs hold one too. Jobs of one queue need a lock
/// around their submission when several threads submit them.
#[derive(Clone)]
pub struct Card {
	of: Arc<Device>,
	/// jobs go to the queue on the side
	aside: bool,
}

impl std::ops::Deref for Card {
	type Target = Device;
	fn deref(&self) -> &Device {
		&self.of
	}
}

/// Seconds a job may take, with all that was submitted before it. Another
/// application that uses the card makes jobs wait.
const PATIENCE: u64 = 30;
const BINDINGS: u32 = 10;
/// descriptor sets of all live jobs, one a dispatch
const SETS: u32 = 65536;
pub const PUSH: u32 = 128;

/// The loader's driver filter. Each installed driver starts when an instance
/// is made, whether its adapters are used or not; the Intel iGPU's takes
/// about 0.5 s. The instance first loads NVIDIA's driver only, all of them if
/// that finds no adapter.
const DRIVERS: &str = "VK_LOADER_DRIVERS_SELECT";
/// around setting [`DRIVERS`]: other threads may make instances too
static ENV: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The shell chose the drivers itself.
fn drivers_chosen() -> bool {
	[
		DRIVERS,
		"VK_LOADER_DRIVERS_DISABLE",
		"VK_DRIVER_FILES",
		"VK_ICD_FILENAMES",
	]
	.iter()
	.any(|v| std::env::var_os(v).is_some())
}

impl Card {
	/// The first discrete GPU, or the adapter whose name contains `name`
	/// (any case).
	pub fn new(name: Option<&str>) -> Result<Card, String> {
		unsafe { Self::init(name, false) }
	}

	/// [`Card::new`] with another queue ([`Card::aside`]). Its own jobs go to the graphics queue: when both have
	/// some, these get most of what they would have alone.
	pub fn with_side(name: Option<&str>) -> Result<Card, String> {
		unsafe { Self::init(name, true) }
	}

	unsafe fn init(name: Option<&str>, two: bool) -> Result<Card, String> {
		let e = |w: &'static str| move |r: vk::Result| format!("{w}: {r}");
		let entry = ash::Entry::load().map_err(|e| e.to_string())?;
		let app = vk::ApplicationInfo {
			api_version: vk::API_VERSION_1_3,
			..Default::default()
		};
		let name_of = |inst: &ash::Instance, p| {
			let p = inst.get_physical_device_properties(p);
			let n = p.device_name_as_c_str().unwrap_or_default();
			n.to_string_lossy().into_owned()
		};
		let want = name.map(str::to_ascii_lowercase);
		let pick = |inst: &ash::Instance| -> Result<Option<vk::PhysicalDevice>, String> {
			Ok(inst
				.enumerate_physical_devices()
				.map_err(e("adapters"))?
				.into_iter()
				.find(|&p| match &want {
					Some(n) => name_of(inst, p).to_ascii_lowercase().contains(n),
					None => {
						inst.get_physical_device_properties(p).device_type
							== vk::PhysicalDeviceType::DISCRETE_GPU
					}
				}))
		};
		let mut found = None;
		for only in [!drivers_chosen(), false] {
			let inst = {
				let _g = only.then(|| ENV.lock().unwrap_or_else(|e| e.into_inner()));
				if only {
					std::env::set_var(DRIVERS, "*nv*");
				}
				let inst = entry.create_instance(
					&vk::InstanceCreateInfo {
						p_application_info: &app,
						..Default::default()
					},
					None,
				);
				if only {
					std::env::remove_var(DRIVERS);
				}
				match (inst, only) {
					(Err(_), true) => continue,
					(r, _) => r.map_err(e("instance"))?,
				}
			};
			match pick(&inst) {
				Ok(Some(pd)) => {
					found = Some((inst, pd));
					break;
				}
				r => {
					inst.destroy_instance(None);
					if !only {
						r?;
						break;
					}
				}
			}
		}
		let (inst, pd) = found.ok_or_else(|| match name {
			Some(n) => format!("no Vulkan adapter named {n}"),
			None => "no discrete GPU".to_string(),
		})?;
		let name_of = |p| name_of(&inst, p);
		let name = name_of(pd);
		let limits = inst.get_physical_device_properties(pd).limits;
		let period = limits.timestamp_period as f64;
		let fams = inst.get_physical_device_queue_family_properties(pd);
		let fam = |want: vk::QueueFlags, not: vk::QueueFlags| {
			fams.iter()
				.position(|f| f.queue_flags.contains(want) && !f.queue_flags.intersects(not))
				.map(|i| i as u32)
		};
		let g = vk::QueueFlags::GRAPHICS;
		let c = vk::QueueFlags::COMPUTE;
		let qf_c = fam(c, g)
			.or(fam(c, vk::QueueFlags::empty()))
			.ok_or("no compute queue")?;
		let qf_t = fam(vk::QueueFlags::TRANSFER, g | c).ok_or("no transfer queue")?;
		// (two compute queues share the card less well)
		let both = fam(g | c, vk::QueueFlags::empty()).filter(|&f| two && f != qf_c);
		let (qf_c, qf_s) = match both {
			Some(f) => (f, Some(qf_c)),
			None => (qf_c, None),
		};
		let prio = [1.0f32];
		let fams: Vec<u32> = [qf_c, qf_t].into_iter().chain(qf_s).collect();
		let one = |&f: &u32| vk::DeviceQueueCreateInfo {
			queue_family_index: f,
			queue_count: 1,
			p_queue_priorities: prio.as_ptr(),
			..Default::default()
		};
		let qci: Vec<_> = fams.iter().map(one).collect();
		let mut ext = vec![
			c"VK_KHR_cooperative_matrix".as_ptr(),
			c"VK_EXT_external_memory_host".as_ptr(),
			c"VK_EXT_memory_budget".as_ptr(),
		];
		let debug = watch::dir();
		if debug.is_some() {
			ext.extend(watch::EXT.map(|e| e.as_ptr()));
		}
		use vk::DeviceDiagnosticsConfigFlagsNV as Diag;
		let mut diag = vk::DeviceDiagnosticsConfigCreateInfoNV::default().flags(
			Diag::ENABLE_SHADER_DEBUG_INFO
				| Diag::ENABLE_RESOURCE_TRACKING
				| Diag::ENABLE_SHADER_ERROR_REPORTING,
		);
		let mut fault = vk::PhysicalDeviceFaultFeaturesEXT {
			p_next: &mut diag as *mut _ as *mut c_void,
			device_fault: vk::TRUE,
			device_fault_vendor_binary: vk::TRUE,
			..Default::default()
		};
		let mut fcm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR {
			p_next: match debug {
				Some(_) => &mut fault as *mut _ as *mut c_void,
				None => std::ptr::null_mut(),
			},
			cooperative_matrix: vk::TRUE,
			..Default::default()
		};
		let mut f13 = vk::PhysicalDeviceVulkan13Features {
			p_next: &mut fcm as *mut _ as *mut c_void,
			shader_integer_dot_product: vk::TRUE,
			subgroup_size_control: vk::TRUE,
			compute_full_subgroups: vk::TRUE,
			maintenance4: vk::TRUE,
			..Default::default()
		};
		let mut f12 = vk::PhysicalDeviceVulkan12Features {
			p_next: &mut f13 as *mut _ as *mut c_void,
			shader_float16: vk::TRUE,
			shader_int8: vk::TRUE,
			storage_buffer8_bit_access: vk::TRUE,
			vulkan_memory_model: vk::TRUE,
			vulkan_memory_model_device_scope: vk::TRUE,
			host_query_reset: vk::TRUE,
			timeline_semaphore: vk::TRUE,
			buffer_device_address: vk::TRUE,
			..Default::default()
		};
		let mut f11 = vk::PhysicalDeviceVulkan11Features {
			p_next: &mut f12 as *mut _ as *mut c_void,
			storage_buffer16_bit_access: vk::TRUE,
			..Default::default()
		};
		let f = vk::PhysicalDeviceFeatures2 {
			p_next: &mut f11 as *mut _ as *mut c_void,
			features: vk::PhysicalDeviceFeatures {
				shader_int16: vk::TRUE,
				shader_int64: vk::TRUE,
				..Default::default()
			},
			..Default::default()
		};
		let dev = inst
			.create_device(
				pd,
				&vk::DeviceCreateInfo {
					p_next: &f as *const _ as *const c_void,
					queue_create_info_count: qci.len() as u32,
					p_queue_create_infos: qci.as_ptr(),
					enabled_extension_count: ext.len() as u32,
					pp_enabled_extension_names: ext.as_ptr(),
					..Default::default()
				},
				None,
			)
			.map_err(|r| format!("{name}: {r}"))?;
		let queue = |qf: u32| -> Result<Queue, String> {
			Ok(Queue {
				q: dev.get_device_queue(qf, 0),
				pool: dev
					.create_command_pool(
						&vk::CommandPoolCreateInfo {
							queue_family_index: qf,
							..Default::default()
						},
						None,
					)
					.map_err(e("command pool"))?,
				qf,
			})
		};
		let (comp, xfer) = (queue(qf_c)?, queue(qf_t)?);
		let side = qf_s.map(queue).transpose()?;
		let b: Vec<_> = (0..BINDINGS)
			.map(|i| vk::DescriptorSetLayoutBinding {
				binding: i,
				descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
				descriptor_count: 1,
				stage_flags: vk::ShaderStageFlags::COMPUTE,
				..Default::default()
			})
			.collect();
		let dsl = dev
			.create_descriptor_set_layout(
				&vk::DescriptorSetLayoutCreateInfo::default().bindings(&b),
				None,
			)
			.map_err(e("set layout"))?;
		let pr = [vk::PushConstantRange {
			stage_flags: vk::ShaderStageFlags::COMPUTE,
			offset: 0,
			size: PUSH,
		}];
		let layout = dev
			.create_pipeline_layout(
				&vk::PipelineLayoutCreateInfo::default()
					.set_layouts(&[dsl])
					.push_constant_ranges(&pr),
				None,
			)
			.map_err(e("pipeline layout"))?;
		let ps = [vk::DescriptorPoolSize {
			ty: vk::DescriptorType::STORAGE_BUFFER,
			descriptor_count: SETS * BINDINGS,
		}];
		let dpool = dev
			.create_descriptor_pool(
				&vk::DescriptorPoolCreateInfo::default()
					.flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
					.max_sets(SETS)
					.pool_sizes(&ps),
				None,
			)
			.map_err(e("descriptor pool"))?;
		let mp = inst.get_physical_device_memory_properties(pd);
		let heap = (0..mp.memory_heap_count as usize)
			.filter(|&h| {
				let f = mp.memory_heaps[h].flags;
				f.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
			})
			.max_by_key(|&h| mp.memory_heaps[h].size)
			.ok_or("no device-local heap")?;
		let ext_host = ash::ext::external_memory_host::Device::new(&inst, &dev);
		let watch = debug
			.map(|d| watch::Watch::new(&inst, &dev, d))
			.transpose()?;
		let of = Arc::new(Device {
			entry,
			inst,
			pd,
			dev,
			comp,
			xfer,
			side,
			ext_host,
			mp,
			heap,
			period,
			groups: limits.max_compute_work_group_count,
			dsl,
			layout,
			dpool,
			held: AtomicU64::new(0),
			all: vram::held(&name),
			simultaneous: AtomicBool::new(true),
			lost: AtomicBool::new(false),
			over: AtomicBool::new(false),
			watch,
			name,
		});
		Ok(Card { of, aside: false })
	}

	/// Whether a job failed. All jobs fail from then on; a new [`Card`] is needed.
	pub fn is_lost(&self) -> bool {
		self.lost.load(Relaxed) || self.over.load(Relaxed)
	}

	/// For checks: as if a job had not returned.
	pub fn give_up(&self) {
		self.lost.store(true, Relaxed);
	}

	/// After a loss: wait until nothing runs on the device, so that what it holds
	/// can be freed. False if a job still hangs after a while; its memory stays
	/// taken then.
	pub fn settle(&self) -> bool {
		if !self.is_lost() || self.over.load(Relaxed) {
			return true;
		}
		let (tx, rx) = std::sync::mpsc::channel();
		let c = self.clone();
		std::thread::spawn(move || {
			// (a device the driver gave up returns at once, with an error)
			let r = unsafe { c.dev.device_wait_idle() };
			drop(c);
			let _ = tx.send(matches!(r, Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST)));
		});
		let idle = rx.recv_timeout(std::time::Duration::from_secs(PATIENCE));
		if idle != Ok(true) {
			return false;
		}
		self.over.store(true, Relaxed);
		self.lost.store(false, Relaxed);
		true
	}

	fn alive(&self) -> Result<(), String> {
		match self.is_lost() {
			true => Err(format!("{}: the device is lost", self.name)),
			false => Ok(()),
		}
	}

	/// What Windows grants this process of the card's memory and what the
	/// process holds of it, whichever of its devices allocated it.
	pub fn vram(&self) -> vram::State {
		let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
		let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
		unsafe {
			self.inst
				.get_physical_device_memory_properties2(self.pd, &mut p)
		};
		vram::State {
			budget: b.heap_budget[self.heap],
			// the driver may count memory only once it is used
			used: b.heap_usage[self.heap].max(self.all.load(Relaxed)),
		}
	}

	/// The cooperative matrix shapes the driver lists: rows, columns and
	/// inner size, then the types of A, B, C and the result.
	pub fn cm_props(&self) -> Vec<([u32; 3], [vk::ComponentTypeKHR; 4], vk::ScopeKHR)> {
		let f = ash::khr::cooperative_matrix::Instance::new(&self.entry, &self.inst);
		match unsafe { f.get_physical_device_cooperative_matrix_properties(self.pd) } {
			Ok(v) => v
				.iter()
				.map(|p| {
					(
						[p.m_size, p.n_size, p.k_size],
						[p.a_type, p.b_type, p.c_type, p.result_type],
						p.scope,
					)
				})
				.collect(),
			Err(_) => Vec::new(),
		}
	}

	pub fn buf(&self, size: u64, kind: Mem) -> Result<Buf, String> {
		use vk::MemoryPropertyFlags as P;
		let (want, not) = match kind {
			Mem::Vram => (P::DEVICE_LOCAL, P::HOST_VISIBLE),
			Mem::HostWc => (
				P::HOST_VISIBLE | P::HOST_COHERENT,
				P::DEVICE_LOCAL | P::HOST_CACHED,
			),
			Mem::HostCached => (
				P::HOST_VISIBLE | P::HOST_COHERENT | P::HOST_CACHED,
				P::DEVICE_LOCAL,
			),
			Mem::Bar => (
				P::DEVICE_LOCAL | P::HOST_VISIBLE | P::HOST_COHERENT,
				P::empty(),
			),
		};
		unsafe {
			let buf = self.create(size, std::ptr::null())?;
			let req = self.dev.get_buffer_memory_requirements(buf);
			let ty = (0..self.mp.memory_type_count)
				.find(|&i| {
					let p = self.mp.memory_types[i as usize].property_flags;
					req.memory_type_bits & (1 << i) != 0 && p.contains(want) && !p.intersects(not)
				})
				.ok_or_else(|| format!("no {kind:?} memory type"))?;
			let mem = self
				.bind(buf, req.size, ty, std::ptr::null_mut())
				.map_err(|r| format!("{kind:?} memory, {size} bytes: {r}"))?;
			let vram = match kind {
				Mem::Vram | Mem::Bar => req.size,
				_ => 0,
			};
			self.held.fetch_add(vram, Relaxed);
			self.all.fetch_add(vram, Relaxed);
			let ptr = if kind == Mem::Vram {
				std::ptr::null_mut()
			} else {
				self.dev
					.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
					.map_err(|r| r.to_string())? as *mut u8
			};
			Ok(Buf {
				buf,
				mem,
				size,
				ptr,
				addr: self.address(buf),
				vram,
			})
		}
	}

	/// Memory of type `ty` for `buf`, with `next` in the chain of its
	/// allocation. `buf` is gone if that fails.
	unsafe fn bind(
		&self,
		buf: vk::Buffer,
		size: u64,
		ty: u32,
		next: *mut c_void,
	) -> Result<vk::DeviceMemory, vk::Result> {
		let flags = vk::MemoryAllocateFlagsInfo {
			p_next: next,
			flags: vk::MemoryAllocateFlags::DEVICE_ADDRESS,
			..Default::default()
		};
		let info = vk::MemoryAllocateInfo {
			p_next: &flags as *const _ as *const c_void,
			allocation_size: size,
			memory_type_index: ty,
			..Default::default()
		};
		let mem = self.dev.allocate_memory(&info, None).inspect_err(|_| {
			self.dev.destroy_buffer(buf, None);
		})?;
		self.dev.bind_buffer_memory(buf, mem, 0).inspect_err(|_| {
			self.dev.destroy_buffer(buf, None);
			self.dev.free_memory(mem, None);
		})?;
		Ok(mem)
	}

	unsafe fn address(&self, buf: vk::Buffer) -> u64 {
		let i = vk::BufferDeviceAddressInfo::default().buffer(buf);
		self.dev.get_buffer_device_address(&i)
	}

	unsafe fn create(&self, size: u64, next: *const c_void) -> Result<vk::Buffer, String> {
		let all = [&self.comp, &self.xfer].into_iter().chain(&self.side);
		let fam: Vec<u32> = all.map(|q| q.qf).collect();
		self.dev
			.create_buffer(
				&vk::BufferCreateInfo {
					p_next: next,
					size,
					usage: vk::BufferUsageFlags::STORAGE_BUFFER
						| vk::BufferUsageFlags::INDIRECT_BUFFER
						| vk::BufferUsageFlags::TRANSFER_SRC
						| vk::BufferUsageFlags::TRANSFER_DST
						| vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
					sharing_mode: vk::SharingMode::CONCURRENT,
					queue_family_index_count: fam.len() as u32,
					p_queue_family_indices: fam.as_ptr(),
					..Default::default()
				},
				None,
			)
			.map_err(|r| r.to_string())
	}

	/// The application's own pages `[ptr, ptr + len)` (4 KiB aligned) as a
	/// buffer. The caller keeps them allocated until [`Self::free`].
	pub fn import(&self, ptr: *mut u8, len: u64) -> Result<Buf, String> {
		let ht = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
		let info = vk::ExternalMemoryBufferCreateInfo {
			handle_types: ht,
			..Default::default()
		};
		unsafe {
			let mut hp = vk::MemoryHostPointerPropertiesEXT::default();
			(self.ext_host.fp().get_memory_host_pointer_properties_ext)(
				self.dev.handle(),
				ht,
				ptr as *const c_void,
				&mut hp,
			)
			.result()
			.map_err(|r| r.to_string())?;
			let buf = self.create(len, &info as *const _ as *const c_void)?;
			let req = self.dev.get_buffer_memory_requirements(buf);
			let bits = hp.memory_type_bits & req.memory_type_bits;
			if bits == 0 {
				self.dev.destroy_buffer(buf, None);
				return Err("host import: no memory type".into());
			}
			let mut imp = vk::ImportMemoryHostPointerInfoEXT {
				handle_type: ht,
				p_host_pointer: ptr as *mut c_void,
				..Default::default()
			};
			let next = &mut imp as *mut _ as *mut c_void;
			let mem = self
				.bind(buf, len, bits.trailing_zeros(), next)
				.map_err(|r| format!("import of {len} bytes: {r}"))?;
			Ok(Buf {
				buf,
				mem,
				size: len,
				ptr,
				addr: self.address(buf),
				vram: 0,
			})
		}
	}

	/// No job may use it any more.
	pub fn free(&self, b: Buf) {
		if self.lost.load(Relaxed) {
			return;
		}
		self.held.fetch_sub(b.vram, Relaxed);
		self.all.fetch_sub(b.vram, Relaxed);
		unsafe {
			self.dev.destroy_buffer(b.buf, None);
			self.dev.free_memory(b.mem, None);
		}
	}

	/// A VRAM buffer with these bytes.
	pub fn upload<T: Copy>(&self, v: &[T]) -> Result<Buf, String> {
		let n = std::mem::size_of_val(v) as u64;
		let s = self.buf(n, Mem::HostWc)?;
		s.slice::<T>(v.len()).copy_from_slice(v);
		let d = self.buf(n, Mem::Vram)?;
		self.run_copy(&[(s, d, vec![(0, 0, n)])])?;
		self.free(s);
		Ok(d)
	}

	pub fn download<T: Copy>(&self, b: Buf, n: usize) -> Result<Vec<T>, String> {
		let bytes = (n * std::mem::size_of::<T>()) as u64;
		let s = self.buf(bytes, Mem::HostCached)?;
		self.run_copy(&[(b, s, vec![(0, 0, bytes)])])?;
		let v = s.slice::<T>(n).to_vec();
		self.free(s);
		Ok(v)
	}

	pub fn pipe(&self, spv: &[u8], spec: &[u32]) -> Result<Pipe, String> {
		self.pipe_with(spv, spec, &[])
	}

	/// The same with further constants `more` by their numbers. Those the kernel
	/// does not have do no harm.
	pub fn pipe_with(&self, spv: &[u8], spec: &[u32], more: &[(u32, u32)]) -> Result<Pipe, String> {
		let words: Vec<u32> = spv
			.chunks_exact(4)
			.map(|c| u32::from_le_bytes(c.try_into().unwrap()))
			.collect();
		unsafe {
			let m = self
				.dev
				.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
				.map_err(|r| r.to_string())?;
			let ids = (0..spec.len() as u32).chain(more.iter().map(|m| m.0));
			let ent: Vec<_> = (0..)
				.zip(ids)
				.map(|(i, id)| vk::SpecializationMapEntry {
					constant_id: id,
					offset: 4 * i,
					size: 4,
				})
				.collect();
			let spec: Vec<u32> = spec
				.iter()
				.copied()
				.chain(more.iter().map(|m| m.1))
				.collect();
			let si = vk::SpecializationInfo {
				map_entry_count: ent.len() as u32,
				p_map_entries: ent.as_ptr(),
				data_size: 4 * spec.len(),
				p_data: spec.as_ptr() as *const c_void,
				..Default::default()
			};
			let ci = vk::ComputePipelineCreateInfo {
				stage: vk::PipelineShaderStageCreateInfo {
					flags: vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS,
					stage: vk::ShaderStageFlags::COMPUTE,
					module: m,
					p_name: c"main".as_ptr(),
					p_specialization_info: &si,
					..Default::default()
				},
				layout: self.layout,
				..Default::default()
			};
			let p = self
				.dev
				.create_compute_pipelines(vk::PipelineCache::null(), &[ci], None)
				.map_err(|(_, r)| r.to_string())?[0];
			self.dev.destroy_shader_module(m, None);
			Ok(Pipe { pipe: p })
		}
	}

	pub fn drop_pipe(&self, p: Pipe) {
		if !self.lost.load(Relaxed) {
			unsafe { self.dev.destroy_pipeline(p.pipe, None) };
		}
	}

	/// Record `ds` `reps` times with a barrier after every dispatch
	/// (`dep`) or after every repetition.
	pub fn record(&self, ds: &[Disp], reps: usize, dep: bool) -> Result<Job, String> {
		let steps: Vec<&[Disp]> = if dep {
			ds.iter().map(std::slice::from_ref).collect()
		} else {
			vec![ds]
		};
		self.record_steps(&steps, reps, false)
	}

	/// Record `steps` `reps` times, a barrier after each step that drains the
	/// card. `marks`: a timestamp after each step too ([`Job::marks`]).
	pub fn record_steps(&self, steps: &[&[Disp]], reps: usize, marks: bool) -> Result<Job, String> {
		self.record_by(steps, reps, marks, true)
	}

	/// [`Card::record_steps`] with barriers that only order the steps (the
	/// drain again with `marks`, whose timestamps need it). Chains of small
	/// steps take ~2 us less a step; large steps that overlap slow each other.
	pub fn record_chain(&self, steps: &[&[Disp]], reps: usize, marks: bool) -> Result<Job, String> {
		self.record_by(steps, reps, marks, marks)
	}

	fn record_by(
		&self,
		steps: &[&[Disp]],
		reps: usize,
		marks: bool,
		drain: bool,
	) -> Result<Job, String> {
		// (the card takes a larger count modulo 65536 and says nothing)
		for d in steps.iter().copied().flatten() {
			let over = d.grid.iter().zip(self.groups).any(|(&g, m)| g > m);
			if d.args.is_none() && over {
				return Err(format!(
					"a dispatch of {:?} workgroups, the card takes {:?}",
					d.grid, self.groups
				));
			}
		}
		let nq = if marks { steps.len() * reps } else { 0 };
		self.job(true, nq as u32, |cmd, qp, sets| unsafe {
			for d in steps.iter().copied().flatten() {
				if !d.bufs.is_empty() {
					sets.push(self.set(d)?);
				}
			}
			let mb = [vk::MemoryBarrier {
				src_access_mask: vk::AccessFlags::SHADER_WRITE,
				dst_access_mask: vk::AccessFlags::SHADER_READ
					| vk::AccessFlags::SHADER_WRITE
					| vk::AccessFlags::HOST_READ,
				..Default::default()
			}];
			let args = [vk::MemoryBarrier {
				src_access_mask: vk::AccessFlags::SHADER_WRITE,
				dst_access_mask: vk::AccessFlags::INDIRECT_COMMAND_READ,
				..Default::default()
			}];
			let mut q = 2;
			for _ in 0..reps {
				let mut set = sets.iter();
				for (at, step) in steps.iter().enumerate() {
					if step.iter().any(|d| d.args.is_some()) {
						self.dev.cmd_pipeline_barrier(
							cmd,
							vk::PipelineStageFlags::COMPUTE_SHADER,
							vk::PipelineStageFlags::DRAW_INDIRECT,
							vk::DependencyFlags::empty(),
							&args,
							&[],
							&[],
						);
					}
					for (i, d) in step.iter().enumerate() {
						if let Some(w) = &self.watch {
							w.mark(cmd, at, i);
						}
						self.dev.cmd_bind_pipeline(
							cmd,
							vk::PipelineBindPoint::COMPUTE,
							d.pipe.pipe,
						);
						if !d.bufs.is_empty() {
							self.dev.cmd_bind_descriptor_sets(
								cmd,
								vk::PipelineBindPoint::COMPUTE,
								self.layout,
								0,
								&[*set.next().unwrap()],
								&[],
							);
						}
						let mut p = d.push.clone();
						p.resize(PUSH as usize / 4, 0);
						let b = std::slice::from_raw_parts(p.as_ptr() as *const u8, PUSH as usize);
						self.dev.cmd_push_constants(
							cmd,
							self.layout,
							vk::ShaderStageFlags::COMPUTE,
							0,
							b,
						);
						match d.args {
							Some((b, at)) => self.dev.cmd_dispatch_indirect(cmd, b.buf, at),
							None => self.dev.cmd_dispatch(cmd, d.grid[0], d.grid[1], d.grid[2]),
						}
					}
					// (the host stage drains the card; a timestamp waits for the
					// step only behind that)
					let to = match drain {
						true => {
							vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST
						}
						false => vk::PipelineStageFlags::COMPUTE_SHADER,
					};
					self.dev.cmd_pipeline_barrier(
						cmd,
						vk::PipelineStageFlags::COMPUTE_SHADER,
						to,
						vk::DependencyFlags::empty(),
						&mb,
						&[],
						&[],
					);
					if marks {
						self.dev.cmd_write_timestamp(
							cmd,
							vk::PipelineStageFlags::BOTTOM_OF_PIPE,
							qp,
							q,
						);
						q += 1;
					}
				}
			}
			self.dev.cmd_pipeline_barrier(
				cmd,
				vk::PipelineStageFlags::COMPUTE_SHADER,
				vk::PipelineStageFlags::HOST,
				vk::DependencyFlags::empty(),
				&mb,
				&[],
				&[],
			);
			Ok(())
		})
	}

	unsafe fn set(&self, d: &Disp) -> Result<vk::DescriptorSet, String> {
		let l = [self.dsl];
		let set = self
			.dev
			.allocate_descriptor_sets(
				&vk::DescriptorSetAllocateInfo::default()
					.descriptor_pool(self.dpool)
					.set_layouts(&l),
			)
			.map_err(|r| r.to_string())?[0];
		let bi: Vec<_> = (0..BINDINGS as usize)
			.map(|i| vk::DescriptorBufferInfo {
				buffer: d.bufs[i.min(d.bufs.len() - 1)].buf,
				offset: 0,
				range: vk::WHOLE_SIZE,
			})
			.collect();
		let w: Vec<_> = (0..BINDINGS as usize)
			.map(|i| {
				vk::WriteDescriptorSet::default()
					.dst_set(set)
					.dst_binding(i as u32)
					.descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
					.buffer_info(std::slice::from_ref(&bi[i]))
			})
			.collect();
		self.dev.update_descriptor_sets(&w, &[]);
		Ok(set)
	}

	/// A timeline semaphore at 0.
	pub fn timeline(&self) -> Result<Timeline, String> {
		let mut t =
			vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
		unsafe {
			self.dev
				.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut t), None)
				.map_err(|r| r.to_string())
		}
	}

	pub fn drop_timeline(&self, s: Timeline) {
		if !self.lost.load(Relaxed) {
			unsafe { self.dev.destroy_semaphore(s, None) };
		}
	}

	/// Copies `(from, to, [(from offset, to offset, bytes)])` on the
	/// transfer queue.
	pub fn record_copy(&self, c: &[(Buf, Buf, Vec<(u64, u64, u64)>)]) -> Result<Job, String> {
		self.job(false, 0, |cmd, _, _| unsafe {
			for (s, d, r) in c {
				let r: Vec<_> = r
					.iter()
					.map(|&(a, b, n)| vk::BufferCopy {
						src_offset: a,
						dst_offset: b,
						size: n,
					})
					.collect();
				self.dev.cmd_copy_buffer(cmd, s.buf, d.buf, &r);
			}
			Ok(())
		})
	}

	/// Fills buffers with zeros, on the transfer queue.
	pub fn record_zero(&self, b: &[Buf]) -> Result<Job, String> {
		self.job(false, 0, |cmd, _, _| unsafe {
			for b in b {
				self.dev.cmd_fill_buffer(cmd, b.buf, 0, vk::WHOLE_SIZE, 0);
			}
			Ok(())
		})
	}

	pub fn run_copy(&self, c: &[(Buf, Buf, Vec<(u64, u64, u64)>)]) -> Result<f64, String> {
		self.record_copy(c)?.run()
	}

	/// The same card, whose jobs and copies go to a queue of their own and run at the same time as those of
	/// `self`: for one other thread. None without [`Card::with_side`] or if the card has no such queue.
	pub fn aside(&self) -> Option<Card> {
		self.side.as_ref().map(|_| Card {
			of: self.of.clone(),
			aside: true,
		})
	}

	fn queue(&self, compute: bool) -> &Queue {
		match &self.side {
			Some(q) if self.aside => q,
			_ if compute => &self.comp,
			_ => &self.xfer,
		}
	}

	fn job(
		&self,
		compute: bool,
		marks: u32,
		f: impl FnOnce(
			vk::CommandBuffer,
			vk::QueryPool,
			&mut Vec<vk::DescriptorSet>,
		) -> Result<(), String>,
	) -> Result<Job, String> {
		let e = |r: vk::Result| r.to_string();
		unsafe {
			let cmd = self
				.dev
				.allocate_command_buffers(&vk::CommandBufferAllocateInfo {
					command_pool: self.queue(compute).pool,
					level: vk::CommandBufferLevel::PRIMARY,
					command_buffer_count: 1,
					..Default::default()
				})
				.map_err(e)?[0];
			let qp = self
				.dev
				.create_query_pool(
					&vk::QueryPoolCreateInfo {
						query_type: vk::QueryType::TIMESTAMP,
						query_count: 2 + marks,
						..Default::default()
					},
					None,
				)
				.map_err(e)?;
			let fence = self
				.dev
				.create_fence(&vk::FenceCreateInfo::default(), None)
				.map_err(e)?;
			// (from here on dropping it cleans up)
			let mut job = Job {
				card: self.clone(),
				compute,
				cmd,
				qp,
				fence,
				marks,
				sets: Vec::new(),
			};
			let usage = match self.simultaneous.load(Relaxed) {
				true => vk::CommandBufferUsageFlags::SIMULTANEOUS_USE,
				false => vk::CommandBufferUsageFlags::empty(),
			};
			self.dev
				.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(usage))
				.map_err(e)?;
			self.dev
				.cmd_write_timestamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, qp, 0);
			f(cmd, qp, &mut job.sets)?;
			self.dev
				.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 1);
			self.dev.end_command_buffer(cmd).map_err(e)?;
			Ok(job)
		}
	}
}

/// A recorded command buffer; it can run any number of times.
pub struct Job {
	card: Card,
	/// recorded for the compute queue, else for the transfer queue
	compute: bool,
	cmd: vk::CommandBuffer,
	qp: vk::QueryPool,
	fence: vk::Fence,
	marks: u32,
	sets: Vec<vk::DescriptorSet>,
}

impl Job {
	pub fn submit(&self) -> Result<(), String> {
		self.submit_on(&[], &[])
	}

	/// Submit; start once the `wait` timelines reached their values and set
	/// the `signal` ones at the end.
	pub fn submit_on(
		&self,
		wait: &[(vk::Semaphore, u64)],
		signal: &[(vk::Semaphore, u64)],
	) -> Result<(), String> {
		self.card.alive()?;
		let c = [self.cmd];
		let (ws, wv): (Vec<_>, Vec<_>) = wait.iter().copied().unzip();
		let (ss, sv): (Vec<_>, Vec<_>) = signal.iter().copied().unzip();
		let st = vec![vk::PipelineStageFlags::ALL_COMMANDS; ws.len()];
		let mut t = vk::TimelineSemaphoreSubmitInfo::default()
			.wait_semaphore_values(&wv)
			.signal_semaphore_values(&sv);
		unsafe {
			self.card.dev.reset_query_pool(self.qp, 0, 2 + self.marks);
			self.card
				.dev
				.queue_submit(
					self.card.queue(self.compute).q,
					&[vk::SubmitInfo::default()
						.command_buffers(&c)
						.wait_semaphores(&ws)
						.wait_dst_stage_mask(&st)
						.signal_semaphores(&ss)
						.push_next(&mut t)],
					self.fence,
				)
				.map_err(|r| {
					self.card.lost.store(true, Relaxed);
					format!("{}: submit: {r}", self.card.name)
				})
		}
	}

	/// The seconds of each step of the last run (`Vk::record_steps`).
	pub fn marks(&self) -> Result<Vec<f64>, String> {
		let mut t = vec![0u64; 2 + self.marks as usize];
		unsafe {
			self.card
				.dev
				.get_query_pool_results(self.qp, 0, &mut t, vk::QueryResultFlags::TYPE_64)
				.map_err(|r| r.to_string())?;
		}
		t[1] = t[0];
		Ok(t[1..]
			.windows(2)
			.map(|w| (w[1] - w[0]) as f64 * self.card.period * 1e-9)
			.collect())
	}

	/// Wait, then the seconds between the job's two timestamps.
	pub fn wait(&self) -> Result<f64, String> {
		self.card.alive()?;
		unsafe {
			let f = [self.fence];
			// (to see the driver give the device up takes longer than it waits)
			let more = if self.card.watch.is_some() { 4 } else { 1 };
			let ns = more * PATIENCE * 1_000_000_000;
			if let Err(r) = self.card.dev.wait_for_fences(&f, true, ns) {
				if let Some(w) = &self.card.watch {
					w.report(&self.card.dev, self.card.queue(self.compute).q);
				}
				self.card.lost.store(true, Relaxed);
				return Err(format!("{}: a job did not finish: {r}", self.card.name));
			}
			self.card
				.dev
				.reset_fences(&[self.fence])
				.map_err(|r| r.to_string())?;
			let mut t = [0u64; 2];
			self.card
				.dev
				.get_query_pool_results(self.qp, 0, &mut t, vk::QueryResultFlags::TYPE_64)
				.map_err(|r| {
					// (the driver ends the jobs of a device it gives up, so the
					// fence says nothing)
					if let Some(w) = &self.card.watch {
						w.report(&self.card.dev, self.card.queue(self.compute).q);
					}
					self.card.lost.store(true, Relaxed);
					format!("{}: a job was cut off: {r}", self.card.name)
				})?;
			Ok((t[1] - t[0]) as f64 * self.card.period * 1e-9)
		}
	}

	pub fn run(&self) -> Result<f64, String> {
		self.submit()?;
		self.wait()
	}
}

impl Drop for Job {
	/// It must not be running.
	fn drop(&mut self) {
		let c = &self.card;
		if c.lost.load(Relaxed) {
			return;
		}
		unsafe {
			let pool = c.queue(self.compute).pool;
			c.dev.free_command_buffers(pool, &[self.cmd]);
			c.dev.destroy_query_pool(self.qp, None);
			c.dev.destroy_fence(self.fence, None);
			if !self.sets.is_empty() {
				let _ = c.dev.free_descriptor_sets(c.dpool, &self.sets);
			}
		}
	}
}

impl Drop for Device {
	fn drop(&mut self) {
		// (what a lost device had is gone with it)
		self.all.fetch_sub(self.held.load(Relaxed), Relaxed);
		if self.lost.load(Relaxed) {
			return;
		}
		unsafe {
			for q in [&self.comp, &self.xfer].into_iter().chain(&self.side) {
				self.dev.destroy_command_pool(q.pool, None);
			}
			self.dev.destroy_descriptor_pool(self.dpool, None);
			self.dev.destroy_pipeline_layout(self.layout, None);
			self.dev.destroy_descriptor_set_layout(self.dsl, None);
			self.dev.destroy_device(None);
			self.inst.destroy_instance(None);
		}
	}
}

/// Page-aligned memory of the process that a card can import
/// ([`Card::import`]), zeroed.
pub struct Pages {
	ptr: *mut u8,
	layout: std::alloc::Layout,
}

// SAFETY: plain memory, shared by the rules of `bytes` and `bytes_mut`
unsafe impl Send for Pages {}
unsafe impl Sync for Pages {}

impl Pages {
	/// The unit of its address and of what a card imports.
	pub const ALIGN: usize = 4096;

	/// `n` bytes, rounded up to whole pages.
	pub fn new(n: usize) -> Result<Pages, String> {
		let n = n.max(1).next_multiple_of(Self::ALIGN);
		let layout = std::alloc::Layout::from_size_align(n, 65536).map_err(|e| e.to_string())?;
		// SAFETY: not of size 0
		let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
		if ptr.is_null() {
			return Err(format!("no memory for {n} bytes"));
		}
		Ok(Pages { ptr, layout })
	}

	pub fn ptr(&self) -> *mut u8 {
		self.ptr
	}

	pub fn bytes(&self) -> &[u8] {
		// SAFETY: allocated, zeroed at first
		unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
	}

	pub fn bytes_mut(&mut self) -> &mut [u8] {
		// SAFETY: as above, and borrowed alone
		unsafe { std::slice::from_raw_parts_mut(self.ptr, self.layout.size()) }
	}
}

impl Drop for Pages {
	fn drop(&mut self) {
		// SAFETY: allocated with this layout
		unsafe { std::alloc::dealloc(self.ptr, self.layout) };
	}
}
