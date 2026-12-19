from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

STRIPE = 262144


def run(op, blocks, *args):
    op(grid=(blocks, 1, 1), block=(256, 1, 1), args=list(args))


SOURCE = r"""
typedef unsigned char byte;
typedef unsigned int uint;
#ifdef WIDE
#define L (1u<<15)
#else
#define L (1u<<23)
#endif
#define FULL 0xffffffffu
#ifndef N
#define N 16384
#endif
#define CAP (2*N+128)
#ifndef CLASS_ID
#define CLASS_ID(p,k) (adaptive?labels[(p)/adaptive]:0)
#endif
extern "C" __global__ void encode(const byte* src, const uint* table, const byte* labels, int adaptive,
                                byte* temp, int* sizes,int count){
    int t=blockIdx.x*blockDim.x+threadIdx.x, w=t/32, k=t%32;
    if(w>=count)return;
    byte *ptr=temp+(w+1)*CAP;
    uint x=L;
    for(int i=N-32;i>=0;i-=32){
        int p=w*N+i;
        uint c=CLASS_ID(p,k);
        uint e=table[256*c+src[p+k]], f=e>>16;
        #ifdef WIDE
        bool write=x>=(f<<19);
        uint mask=__ballot_sync(FULL,write);
        ptr-=2*__popc(mask);
        if(write){
            ((unsigned short*)ptr)[__popc(mask&((1u<<k)-1))]=x&65535;
            x>>=16;
        }
        #else
        #pragma unroll
        for(int r=0;r<2;r++){
            bool emit=r==0 ? (x>>8)>=(f<<19) : x>=(f<<19);
            uint m=__ballot_sync(FULL,emit);
            ptr-=__popc(m);
            if(emit){ptr[__popc(m&((1u<<k)-1))]=x&255; x>>=8;}
        }
        #endif
        x=(x/f)*4096+(x%f)+(e&4095);
    }
    int len=int(temp+(w+1)*CAP-ptr);
    if(k==0)sizes[w]=len+128;
    ((uint*)(temp+w*CAP))[k]=x;
}
extern "C" __global__ void compact(const byte* temp,const int* ends,byte* dest){
    int w=blockIdx.x,start=w?ends[w-1]:0, length=ends[w]-start;
    for(int i=threadIdx.x;i<length;i+=blockDim.x)
        dest[start+i]=i<128?temp[w*CAP+i]:temp[(w+1)*CAP-length+i];
}
extern "C" __global__ void decode(const byte* __restrict__ src, const int* __restrict__ ends,
        const uint* __restrict__ lut, const byte* __restrict__ labels, const byte* __restrict__ low,
        int adaptive,byte* __restrict__ dest,int count){
    int t=blockIdx.x*blockDim.x+threadIdx.x,w=t/32,k=t%32;
    if(w>=count)return;
    const byte* ptr=src+(w?ends[w-1]:0);
    const byte* end=src+ends[w];
    uint x=0;
    for(int j=0;j<4;j++)x|=uint(ptr[4*k+j])<<(8*j);
    ptr+=128;
    for(int i=0;i<N;i+=GROUP){
        int p=w*N+i;
        uint c=CLASS_ID(p,k);
        #pragma unroll
        for(int j=0;j<GROUP;j+=32){
            int rem=int(end-ptr);
            // Prefetch a warp of renormalization bytes while looking up the symbol.
            uint b0=k<rem ? ptr[k] : 0;
            uint e=lut[c*4096+(x&4095)];
            uint tail=low[(p+j+k)/4]>>(2*(k&3));
            dest[p+j+k]=((e&63)<<2)|(tail&3);
            x=(e>>20)*(x>>12)+((e>>8)&4095);
            #pragma unroll
            for(int r=0;r<2;r++){
                bool need=x<L;
                uint m=__ballot_sync(FULL,need);
                int bytes=__popc(m);
                if(bytes>end-ptr)return;
                int rank=__popc(m&((1u<<k)-1));
                if(r==0) {
                    uint b=__shfl_sync(FULL,b0,rank);
                    if(need)x=(x<<8)|b;
                } else if(need)x=(x<<8)|ptr[rank];
                ptr+=bytes;
            }
        }
    }
}
"""


def frequencies(counts, *, sparse=False):
    freq = []
    for h in counts:
        p = h / h.sum() if h.sum() else np.full(256, 1 / 256)
        z = p * 4096
        minimum = (h > 0).astype(np.int32) if sparse else 1
        f = np.maximum(minimum, np.floor(z).astype(np.int32))
        if f.max() == 4096:
            f[f.argmax()] -= 1
            f[f.argmin()] += 1
        while f.sum() != 4096:
            if f.sum() < 4096:
                f[np.argmax(z - f)] += 1
            else:
                f[np.argmax(np.where(f > 1, f - z, -np.inf))] -= 1
        freq.append(f)
    return np.array(freq, dtype=np.uint16)


def coding_tables(freq):
    # Rebuild both coding tables solely from the stored frequency vectors.
    f = freq.astype(np.int32)
    base = f.cumsum(1, dtype=np.int32) - f
    enc = (f << 16) | base
    # LUT entry packs the frequency, slot relative to the symbol base, and symbol.
    values = (f << 20) - (base << 8) + np.arange(256, dtype=np.int32)
    dec = np.repeat(values.ravel(), f.ravel())
    dec.reshape(-1, 4096)[:] += np.arange(4096, dtype=np.int32) << 8
    return torch.from_numpy(enc), torch.from_numpy(dec), freq.nbytes


CUDA = r"""
#define CLASS_ID(p,k) (labels[nrows+labels[(p)/adaptive]*(adaptive/GROUP)+((p)%adaptive)/GROUP])
#define nrows (count*N/adaptive)
extern "C" __global__ void profile_hist(const unsigned char *src,const unsigned char *labels,
                                       int adaptive,int *hist,int count){
    __shared__ int h[32*64];
    int k=threadIdx.x;
    for(int j=k;j<2048;j+=256)h[j]=0;
    __syncthreads();
    for(int p=blockIdx.x*8192+k;p<(blockIdx.x+1)*8192;p+=256)
        atomicAdd(h+CLASS_ID(p,k)*64+src[p],1);
    __syncthreads();
    for(int j=k;j<2048;j+=256)if(h[j])atomicAdd(hist+(j/64)*256+j%64,h[j]);
}
"""


def kernels(names):
    source = f"#define N {STRIPE}\n#define GROUP 256\n" + CUDA + SOURCE
    return [
        torch.cuda._compile_kernel(source, k, cuda_include_dirs=[str(Path(torch.__file__).parent)])
        for k in names
    ]


def train(x, group):
    # Fit a diagonal variance profile per row class by alternating Gaussian NLL minimization.
    rows, width = x.shape
    energy = x.view(torch.int8).float().square_().view(rows, width // group, group).mean(2).clamp_min_(1)
    order = energy.mean(1).argsort()
    centers = energy[order[:: max(1, rows // 128)][:128]]
    for _ in range(10):
        loss = energy @ centers.reciprocal().T + centers.log().sum(1)
        assignment = loss.argmin(1)
        pop = torch.nn.functional.one_hot(assignment, 128).float().T
        mass = pop.sum(1, keepdim=True)
        centers = torch.where(mass > 0, (pop @ energy) / mass.clamp_min(1), centers)
    # Distil the predictor into a lookup of 32 distributions. The float model is discarded.
    log = centers.log2()
    grid = torch.quantile(log, torch.linspace(0.002, 0.998, 32, device=x.device))
    ids = torch.bucketize(log, (grid[1:] + grid[:-1]) / 2)
    return torch.cat((assignment.byte(), ids.flatten().byte()))


def encode_matrix(x, ops, stripe, group):
    hist, encode, compact = ops
    width = x.shape[1]
    if x.numel() % stripe or width % group:
        raise ValueError("Unsupported matrix geometry")
    labels = train(x, group)
    n = x.numel() // stripe
    high = x >> 2
    shifts = torch.arange(0, 8, 2, device=x.device, dtype=torch.uint8)
    low = ((x.view(-1, 4) & 3) << shifts).sum(1, dtype=torch.uint8)
    counts = torch.zeros((32, 256), device=x.device, dtype=torch.int32)
    run(hist, x.numel() // 8192, high, labels, width, counts, n)
    freq = frequencies(counts.cpu().numpy(), sparse=True)
    enc, lut, _ = coding_tables(freq)
    temp = x.new_empty(n * (2 * stripe + 128))
    lengths = counts.new_empty(n)
    run(encode, (n + 7) // 8, high, enc.cuda(), labels, width, temp, lengths, n)
    ends = lengths.cumsum(0, dtype=torch.int32)
    buf = x.new_empty(int(ends[-1]))
    run(compact, n, temp, ends, buf)
    return buf, ends, lut.cuda(), labels, low, freq


def decode_matrix(decode, shape, buf, ends, lut, labels, low):
    n = ends.numel()
    width = shape[1]
    out = buf.new_empty(shape)
    # Two independent stripes per block to spread small matrices over more SMs.
    decode(grid=((n + 1) // 2, 1, 1), block=(64, 1, 1), args=[buf, ends, lut, labels, low, width, out, n])
    return out


@lru_cache(maxsize=2)
def _ops(encoding=False):
    names = ("profile_hist", "encode", "compact") if encoding else ("decode",)
    if not hasattr(torch.cuda, "_compile_kernel"):
        raise RuntimeError("This PyTorch build lacks torch.cuda._compile_kernel")
    from torch.utils import cpp_extension

    # NVRTC uses no toolkit headers here. Wheel-only installs lack a CUDA root.
    root = cpp_extension.CUDA_HOME
    if root is not None:
        return kernels(names)
    try:
        cpp_extension.CUDA_HOME = str(Path(torch.__file__).parent)
        return kernels(names)
    finally:
        cpp_extension.CUDA_HOME = root


class Record:
    def __init__(self, shape, buf, ends, table, labels, low):
        self.shape = shape
        self.parts = buf, ends, table, labels, low
        self.size = sum(x.nbytes for x in self.parts)

    def resident(self):
        buf, ends, table, labels, low = self.parts
        if buf.is_cuda:
            return self
        lut = coding_tables(table)[1].cuda()
        return Record(self.shape, buf.cuda(), ends.cuda(), lut, labels.cuda(), low.cuda())

    def restore(self):
        return decode_matrix(_ops()[0], self.shape, *self.resident().parts).flatten()


def pack(x, shape):
    buf, ends, _, labels, low, freq = encode_matrix(x.view(shape), _ops(encoding=True), STRIPE, 256)
    return Record(shape, buf.cpu(), ends.cpu(), freq, labels.cpu(), low.cpu())
