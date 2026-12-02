/*
 * License: GPLv2, see COPYING.
 *
 * dmabuf exporter for Intel GPU memory.
 *
 * Allocates device memory with Level Zero and exports it as a dmabuf, so that
 * an IO engine can have a storage device DMA directly to/from the GPU.
 *
 * Device memory is not CPU addressable in general, so the buffer that fio
 * fills and verifies is a host shadow of the same size. The IO engine has to
 * call ->sync() to copy between the two when the contents matter.
 */
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <level_zero/ze_api.h>

#include "../fio.h"
#include "dmabuf.h"

/* The kernel driver backs the allocation with objects of this granularity. */
#define ZE_DMABUF_ALIGN		(64UL << 10)
/* Largest single copy between the shadow and the device memory. */
#define ZE_DMABUF_COPY_MAX	(4UL << 20)

struct ze_dmabuf_data {
	ze_context_handle_t ctx;
	ze_device_handle_t dev;
	ze_command_list_handle_t cl;
	void *dev_mem;
	void *stage;
	size_t stage_size;
};

static int ze_check(ze_result_t res, const char *fn)
{
	if (res == ZE_RESULT_SUCCESS)
		return 0;

	log_err("fio: dmabuf=ze: %s failed: err=0x%x\n", fn, res);
	return -1;
}

/* Find the gpu_id'th GPU of all the Level Zero drivers. */
static int ze_find_gpu(unsigned int gpu_id, ze_driver_handle_t *driver,
		       ze_device_handle_t *dev)
{
	ze_driver_handle_t *drivers = NULL;
	uint32_t ndrivers = 0, i, j;
	unsigned int seen = 0;
	int ret = -1;

	if (ze_check(zeInit(ZE_INIT_FLAG_GPU_ONLY), "zeInit") ||
	    ze_check(zeDriverGet(&ndrivers, NULL), "zeDriverGet"))
		return -1;

	drivers = calloc(ndrivers ? ndrivers : 1, sizeof(*drivers));
	if (!drivers ||
	    ze_check(zeDriverGet(&ndrivers, drivers), "zeDriverGet"))
		goto out;

	for (i = 0; i < ndrivers; i++) {
		ze_device_handle_t *devs;
		uint32_t ndevs = 0;

		if (ze_check(zeDeviceGet(drivers[i], &ndevs, NULL),
			     "zeDeviceGet"))
			goto out;
		devs = calloc(ndevs ? ndevs : 1, sizeof(*devs));
		if (!devs)
			goto out;
		if (ze_check(zeDeviceGet(drivers[i], &ndevs, devs),
			     "zeDeviceGet")) {
			free(devs);
			goto out;
		}

		for (j = 0; j < ndevs; j++) {
			ze_device_properties_t props = {
				.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES,
			};

			if (ze_check(zeDeviceGetProperties(devs[j], &props),
				     "zeDeviceGetProperties")) {
				free(devs);
				goto out;
			}
			if (props.type != ZE_DEVICE_TYPE_GPU)
				continue;
			if (seen++ == gpu_id) {
				*driver = drivers[i];
				*dev = devs[j];
				free(devs);
				ret = 0;
				goto out;
			}
		}
		free(devs);
	}

	log_err("fio: dmabuf=ze: dmabuf_gpu_id=%u, but only %u GPUs found\n",
		gpu_id, seen);
out:
	free(drivers);
	return ret;
}

static void ze_release(struct ze_dmabuf_data *zd)
{
	if (zd->stage)
		ze_check(zeMemFree(zd->ctx, zd->stage), "zeMemFree");
	if (zd->dev_mem)
		ze_check(zeMemFree(zd->ctx, zd->dev_mem), "zeMemFree");
	if (zd->cl)
		ze_check(zeCommandListDestroy(zd->cl), "zeCommandListDestroy");
	if (zd->ctx)
		ze_check(zeContextDestroy(zd->ctx), "zeContextDestroy");
	free(zd);
}

static int fio_ze_dmabuf_alloc(struct thread_data *td, struct fio_dmabuf *b,
			       size_t size)
{
	ze_external_memory_export_desc_t export_desc = {
		.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_DESC,
		.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF,
	};
	ze_device_mem_alloc_desc_t ddesc = {
		.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
		.pNext = &export_desc,
	};
	ze_device_mem_alloc_desc_t sdesc = {
		.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC,
	};
	ze_host_mem_alloc_desc_t hdesc = {
		.stype = ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC,
	};
	ze_context_desc_t cdesc = {
		.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC,
	};
	ze_command_queue_desc_t qdesc = {
		.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC,
		.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS,
		.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL,
	};
	ze_external_memory_export_fd_t export_fd = {
		.stype = ZE_STRUCTURE_TYPE_EXTERNAL_MEMORY_EXPORT_FD,
		.flags = ZE_EXTERNAL_MEMORY_TYPE_FLAG_DMA_BUF,
		.fd = -1,
	};
	ze_memory_allocation_properties_t props = {
		.stype = ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES,
		.pNext = &export_fd,
	};
	struct ze_dmabuf_data *zd;
	ze_driver_handle_t driver;
	ze_device_handle_t alloc_dev;
	struct stat st;
	void *shadow;
	int fd = -1;

	size = (size + ZE_DMABUF_ALIGN - 1) & ~(ZE_DMABUF_ALIGN - 1);

	zd = calloc(1, sizeof(*zd));
	if (!zd)
		return -1;

	shadow = mmap(NULL, size, PROT_READ | PROT_WRITE,
		      MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (shadow == MAP_FAILED) {
		log_err("fio: dmabuf=ze: failed to allocate %llu bytes of "
			"host memory: %s\n", (unsigned long long) size,
			strerror(errno));
		free(zd);
		return -1;
	}

	zd->stage_size = size < ZE_DMABUF_COPY_MAX ? size : ZE_DMABUF_COPY_MAX;

	if (ze_find_gpu(b->gpu_id, &driver, &zd->dev) ||
	    ze_check(zeContextCreate(driver, &cdesc, &zd->ctx),
		     "zeContextCreate") ||
	    ze_check(zeMemAllocDevice(zd->ctx, &ddesc, size, 4096, zd->dev,
				      &zd->dev_mem), "zeMemAllocDevice") ||
	    ze_check(zeMemAllocShared(zd->ctx, &sdesc, &hdesc, zd->stage_size,
				      4096, zd->dev, &zd->stage),
		     "zeMemAllocShared") ||
	    ze_check(zeCommandListCreateImmediate(zd->ctx, zd->dev, &qdesc,
						  &zd->cl),
		     "zeCommandListCreateImmediate"))
		goto err;

	if (ze_check(zeMemGetAllocProperties(zd->ctx, zd->dev_mem, &props,
					     &alloc_dev),
		     "zeMemGetAllocProperties"))
		goto err;
	if (export_fd.fd < 0) {
		log_err("fio: dmabuf=ze: Level Zero returned no dmabuf fd for "
			"the allocation\n");
		goto err;
	}

	/*
	 * The runtime keeps the exported fd and hands it out again, so keep a
	 * descriptor of our own that ->free() can close.
	 */
	fd = fcntl(export_fd.fd, F_DUPFD_CLOEXEC, 0);
	if (fd < 0) {
		log_err("fio: dmabuf=ze: failed to duplicate the dmabuf fd: "
			"%s\n", strerror(errno));
		goto err;
	}

	/*
	 * Only an allocation that fills its dmabuf is known to start at its
	 * beginning. Anything else would be an allocation the runtime placed
	 * inside a larger one, and IO would hit the wrong memory.
	 */
	if (fstat(fd, &st)) {
		log_err("fio: dmabuf=ze: failed to stat the dmabuf: %s\n",
			strerror(errno));
		goto err;
	}
	if ((unsigned long long) st.st_size != size) {
		log_err("fio: dmabuf=ze: the dmabuf is %llu bytes for a %llu "
			"byte allocation\n", (unsigned long long) st.st_size,
			(unsigned long long) size);
		goto err;
	}

	b->priv = zd;
	b->fd = fd;
	b->offset = 0;
	b->ptr = shadow;
	b->size = size;
	dprint(FD_MEM, "ze dmabuf gpu=%d fd=%d size=%llu dev=%p host=%p\n",
	       b->gpu_id, fd, (unsigned long long) size, zd->dev_mem, shadow);
	return 0;
err:
	if (fd >= 0)
		close(fd);
	ze_release(zd);
	munmap(shadow, size);
	return -1;
}

static void fio_ze_dmabuf_free(struct fio_dmabuf *b)
{
	struct ze_dmabuf_data *zd = b->priv;

	close(b->fd);
	ze_release(zd);
	munmap(b->ptr, b->size);
}

static int ze_copy(struct ze_dmabuf_data *zd, void *dst, const void *src,
		   size_t n)
{
	if (ze_check(zeCommandListAppendMemoryCopy(zd->cl, dst, src, n, NULL,
						   0, NULL),
		     "zeCommandListAppendMemoryCopy"))
		return -1;

	return ze_check(zeCommandListHostSynchronize(zd->cl, UINT64_MAX),
			"zeCommandListHostSynchronize");
}

/*
 * Copies go through a shared allocation. A plain host buffer as the target of
 * a copy from device memory does not reliably show data that a storage device
 * wrote to the device memory by DMA.
 */
static int fio_ze_dmabuf_sync(struct fio_dmabuf *b, size_t offset, size_t len,
			      bool to_device)
{
	struct ze_dmabuf_data *zd = b->priv;
	char *dev = (char *) zd->dev_mem + offset;
	char *host = (char *) b->ptr + offset;

	while (len) {
		size_t n = len < zd->stage_size ? len : zd->stage_size;

		if (to_device) {
			memcpy(zd->stage, host, n);
			if (ze_copy(zd, dev, zd->stage, n))
				return -1;
		} else {
			if (ze_copy(zd, zd->stage, dev, n))
				return -1;
			memcpy(host, zd->stage, n);
		}
		dev += n;
		host += n;
		len -= n;
	}

	return 0;
}

const struct fio_dmabuf_ops fio_ze_dmabuf_ops = {
	.name	= "ze",
	.alloc	= fio_ze_dmabuf_alloc,
	.free	= fio_ze_dmabuf_free,
	.sync	= fio_ze_dmabuf_sync,
};
