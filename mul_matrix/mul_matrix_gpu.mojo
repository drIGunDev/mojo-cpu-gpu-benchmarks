from max.gpu import global_idx, thread_idx, block_idx, barrier
from max.gpu.host import DeviceContext, DeviceBuffer
from std.memory import stack_allocation
from std.time import perf_counter_ns

# Apple GPUs do not support Float64, so everything here is Float32.
# Tile size: a group of TILE * TILE threads computes a TILE * TILE block of elements
comptime TILE = 16


def mul_kernel(
    a: Pointer[Float32, MutAnyOrigin],
    b: Pointer[Float32, MutAnyOrigin],
    c: Pointer[Float32, MutAnyOrigin],
    n32: Int32,  # a kernel argument must have a fixed bit width
):
    var n = Int(n32)
    # Fast threadgroup shared memory for the tiles of A and B
    var ta = stack_allocation[TILE * TILE, Float32, address_space=AddressSpace.shared]()
    var tb = stack_allocation[TILE * TILE, Float32, address_space=AddressSpace.shared]()

    var lx = Int(thread_idx.x)
    var ly = Int(thread_idx.y)
    var row = Int(global_idx.y)
    var col = Int(global_idx.x)
    var local = ly * TILE + lx
    var acc: Float32 = 0.0

    for k0 in range(0, n, TILE):
        # Each thread loads one element of the A tile and one of the B tile.
        # Zeros are used past the edge of the matrix
        var av: Float32 = 0.0
        var bv: Float32 = 0.0
        if row < n and k0 + lx < n:
            av = a[unsafe_offset=row * n + k0 + lx]
        if k0 + ly < n and col < n:
            bv = b[unsafe_offset=(k0 + ly) * n + col]
        ta[unsafe_offset=local] = av
        tb[unsafe_offset=local] = bv
        barrier()  # wait until the whole tile is loaded

        for t in range(TILE):
            acc += ta[unsafe_offset=ly * TILE + t] * tb[unsafe_offset=t * TILE + lx]
        barrier()  # wait for everyone before overwriting the tile

    if row < n and col < n:
        c[unsafe_offset=row * n + col] = acc


def mul_matrix(
    ctx: DeviceContext,
    a: DeviceBuffer[DType.float32],
    b: DeviceBuffer[DType.float32],
    c: DeviceBuffer[DType.float32],
    n: Int,
) raises:
    var groups = (n + TILE - 1) // TILE
    ctx.enqueue_function[mul_kernel](
        a, b, c, Int32(n), grid_dim=(groups, groups), block_dim=(TILE, TILE)
    )


def get_eye_matrix(n: Int) -> List[Float32]:
    var matrix = List[Float32](length=n * n, fill=0.0)
    for i in range(n):
        matrix[i * n + i] = 1.0
    return matrix^


def main() raises:
    var n: Int = 10000
    var a = get_eye_matrix(n)
    var b = get_eye_matrix(n)
    var c = List[Float32](length=n * n, fill=0.0)

    var ctx = DeviceContext()
    print("device:", ctx.device().get_name())
    var da = ctx.enqueue_create_buffer[DType.float32](n * n)
    var db = ctx.enqueue_create_buffer[DType.float32](n * n)
    var dc = ctx.enqueue_create_buffer[DType.float32](n * n)
    ctx.synchronize()

    print("start ...")
    # The time includes copying to the GPU, computing and copying back
    var start = perf_counter_ns()
    da.enqueue_copy_from(a.unsafe_ptr())
    db.enqueue_copy_from(b.unsafe_ptr())
    mul_matrix(ctx, da, db, dc, n)
    dc.enqueue_copy_to(c.unsafe_ptr())
    ctx.synchronize()
    var end = perf_counter_ns()
    print("n =", n)
    print("A*B in", Float64(end - start) / 1e9, "s.")
    print("check:", c[0], c[n * n - 1])
