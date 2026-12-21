//! What the card did when it stopped: with `QWEN_CARD_DEBUG=DIR` every dispatch
//! leaves a checkpoint, and a device that is lost reports the last ones it
//! reached, the addresses at fault and the driver's crash dump, which goes to
//! `DIR/card.nv-gpudmp` (`nv-aftermath-format` of Nsight Graphics reads it).
//! Dispatches are slower then.

use std::ffi::{c_void, CStr};
use std::path::PathBuf;

use ash::vk;

/// The extensions it needs.
pub(super) const EXT: [&CStr; 3] = [
	c"VK_NV_device_diagnostic_checkpoints",
	c"VK_NV_device_diagnostics_config",
	c"VK_EXT_device_fault",
];

pub(super) fn dir() -> Option<PathBuf> {
	std::env::var_os("QWEN_CARD_DEBUG").map(PathBuf::from)
}

pub(super) struct Watch {
	points: ash::nv::device_diagnostic_checkpoints::Device,
	fault: vk::PFN_vkGetDeviceFaultInfoEXT,
	dir: PathBuf,
}

impl Watch {
	pub unsafe fn new(
		inst: &ash::Instance,
		dev: &ash::Device,
		dir: PathBuf,
	) -> Result<Watch, String> {
		let f = inst
			.get_device_proc_addr(dev.handle(), c"vkGetDeviceFaultInfoEXT".as_ptr())
			.ok_or("no vkGetDeviceFaultInfoEXT")?;
		Ok(Watch {
			points: ash::nv::device_diagnostic_checkpoints::Device::new(inst, dev),
			fault: std::mem::transmute::<
				unsafe extern "system" fn(),
				vk::PFN_vkGetDeviceFaultInfoEXT,
			>(f),
			dir,
		})
	}

	/// The dispatch `i` of step `step` comes next.
	pub unsafe fn mark(&self, cmd: vk::CommandBuffer, step: usize, i: usize) {
		self.points
			.cmd_set_checkpoint(cmd, ((step + 1) << 8 | i) as *const c_void);
	}

	/// Print what is known of the loss.
	pub unsafe fn report(&self, dev: &ash::Device, q: vk::Queue) {
		let n = self.points.get_queue_checkpoint_data_len(q);
		let mut v = vec![vk::CheckpointDataNV::default(); n];
		self.points.get_queue_checkpoint_data(q, &mut v);
		for c in &v {
			let m = c.p_checkpoint_marker as usize;
			match m >> 8 {
				0 => eprintln!("card: {:?}: before any dispatch", c.stage),
				s => eprintln!("card: {:?}: step {}, dispatch {}", c.stage, s - 1, m & 255),
			}
		}
		let mut k = vk::DeviceFaultCountsEXT::default();
		let r = (self.fault)(dev.handle(), &mut k, std::ptr::null_mut());
		eprintln!(
			"card: fault {r:?}: {} addresses, {} codes, {} bytes of dump",
			k.address_info_count, k.vendor_info_count, k.vendor_binary_size
		);
		let mut a = vec![vk::DeviceFaultAddressInfoEXT::default(); k.address_info_count as usize];
		let mut c = vec![vk::DeviceFaultVendorInfoEXT::default(); k.vendor_info_count as usize];
		let mut b = vec![0u8; k.vendor_binary_size as usize];
		let mut i = vk::DeviceFaultInfoEXT {
			p_address_infos: a.as_mut_ptr(),
			p_vendor_infos: c.as_mut_ptr(),
			p_vendor_binary_data: b.as_mut_ptr() as *mut c_void,
			..Default::default()
		};
		let r = (self.fault)(dev.handle(), &mut k, &mut i);
		let text =
			|s: &[std::ffi::c_char]| CStr::from_ptr(s.as_ptr()).to_string_lossy().into_owned();
		eprintln!("card: {r:?}: {}", text(&i.description));
		for a in a.iter().take(k.address_info_count as usize) {
			eprintln!(
				"card: address {:#x} (+- {:#x}), type {}",
				a.reported_address,
				a.address_precision,
				a.address_type.as_raw()
			);
		}
		for c in c.iter().take(k.vendor_info_count as usize) {
			let (n, d) = (c.vendor_fault_code, c.vendor_fault_data);
			eprintln!("card: {}: {n:#x} {d:#x}", text(&c.description));
		}
		if !b.is_empty() {
			let p = self.dir.join("card.nv-gpudmp");
			eprintln!("card: {}: {:?}", p.display(), std::fs::write(&p, &b));
		}
	}
}
