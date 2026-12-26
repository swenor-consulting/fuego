//! CUDA upload for the model-bundle loader; existing model loaders do not use it.

use crate::{
    spark_cuda_free, spark_cuda_host_alloc_mapped, spark_cuda_host_free, spark_cuda_malloc,
    spark_cuda_memcpy_h2d, spark_cuda_sync,
};
use fuego_bundle::Upload;
use std::ffi::c_void;
use std::ptr::NonNull;

pub struct CudaUpload;

pub struct CudaWeight {
    ptr: NonNull<c_void>,
    bytes: usize,
}

impl CudaWeight {
    pub fn as_device_ptr(&self) -> *mut c_void {
        self.ptr.as_ptr()
    }
}

impl Drop for CudaWeight {
    fn drop(&mut self) {
        // The successful allocation is uniquely owned by this handle.
        unsafe { spark_cuda_free(self.ptr.as_ptr()) };
    }
}

pub struct PinnedStaging {
    ptr: NonNull<u8>,
    bytes: usize,
}

impl AsMut<[u8]> for PinnedStaging {
    fn as_mut(&mut self) -> &mut [u8] {
        // The buffer is initialized during allocation and this borrow is unique.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.bytes) }
    }
}

impl Drop for PinnedStaging {
    fn drop(&mut self) {
        // The successful allocation is uniquely owned by this handle.
        unsafe { spark_cuda_host_free(self.ptr.as_ptr().cast()) };
    }
}

impl Upload for CudaUpload {
    type Staging = PinnedStaging;
    type Weight = CudaWeight;

    fn staging(&mut self, bytes: usize) -> Result<Self::Staging, String> {
        if bytes == 0 || bytes > isize::MAX as usize {
            return Err(format!("invalid CUDA staging size {bytes}"));
        }
        // CUDA returns a CPU-addressable pinned allocation or null.
        let ptr = NonNull::new(unsafe { spark_cuda_host_alloc_mapped(bytes) }.cast::<u8>())
            .ok_or_else(|| format!("CUDA pinned staging allocation failed ({bytes} bytes)"))?;
        unsafe { ptr.as_ptr().write_bytes(0, bytes) };
        Ok(PinnedStaging { ptr, bytes })
    }

    fn allocate(&mut self, bytes: usize) -> Result<Self::Weight, String> {
        let mut ptr = std::ptr::null_mut();
        let rc = unsafe { spark_cuda_malloc(&mut ptr, bytes) };
        if rc != 0 {
            return Err(format!("cudaMalloc({bytes} bytes) failed: {rc}"));
        }
        let ptr =
            NonNull::new(ptr).ok_or_else(|| format!("cudaMalloc({bytes} bytes) returned null"))?;
        Ok(CudaWeight { ptr, bytes })
    }

    fn copy(&mut self, dst: &mut Self::Weight, offset: usize, src: &[u8]) -> Result<(), String> {
        if offset > dst.bytes || src.len() > dst.bytes - offset {
            return Err("CUDA bundle copy exceeds its allocation".into());
        }
        if src.is_empty() {
            return Ok(());
        }
        // CUDA device pointers are opaque to Rust. The range is within the allocation.
        let ptr = dst.ptr.as_ptr().cast::<u8>().wrapping_add(offset).cast();
        let rc = unsafe { spark_cuda_memcpy_h2d(ptr, src.as_ptr().cast(), src.len()) };
        if rc != 0 {
            return Err(format!("CUDA bundle copy failed: {rc}"));
        }
        // Pinned copies are synchronous; also guarantee completion for other safe callers of
        // Upload::copy that might supply pageable storage.
        let rc = unsafe { spark_cuda_sync() };
        if rc != 0 {
            return Err(format!("CUDA bundle copy synchronization failed: {rc}"));
        }
        Ok(())
    }
}
