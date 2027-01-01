// hwbench: measures real SSD (unbuffered, overlapped/IOCP) and RAM throughput. Windows only.
// usage: hwbench disk <file> <create_GiB>   (creates its own file, refuses to overwrite, deletes it at the end)
//        hwbench ram <threads>
#define NOMINMAX
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <thread>
#include <random>
#include <algorithm>
#include <immintrin.h>
static double now(){ LARGE_INTEGER f,c; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c); return double(c.QuadPart)/f.QuadPart; }
static void die(const char*m){ fprintf(stderr,"%s: error %lu\n",m,GetLastError()); exit(1); }
struct Req{ OVERLAPPED o; void* buf; double t0; };
static void reads(const wchar_t* path, unsigned long long size, DWORD bs, int qd, bool rnd, double secs){
    HANDLE h=CreateFileW(path,GENERIC_READ,FILE_SHARE_READ,0,OPEN_EXISTING,FILE_FLAG_NO_BUFFERING|FILE_FLAG_OVERLAPPED,0);
    if(h==INVALID_HANDLE_VALUE) die("open");
    HANDLE p=CreateIoCompletionPort(h,0,0,1); if(!p) die("iocp");
    unsigned long long blocks=size/bs, next=0, bytes=0; std::mt19937_64 g(42);
    std::vector<Req> r(qd); std::vector<double> lat; int inflight=0; double start=now(), end=start+secs;
    auto issue=[&](Req&q){ unsigned long long b=rnd? g()%blocks : (next++)%blocks; unsigned long long off=b*bs;
        memset(&q.o,0,sizeof q.o); q.o.Offset=(DWORD)off; q.o.OffsetHigh=(DWORD)(off>>32); q.t0=now();
        if(!ReadFile(h,q.buf,bs,0,&q.o) && GetLastError()!=ERROR_IO_PENDING) die("read"); inflight++; };
    for(auto&q:r){ q.buf=VirtualAlloc(0,bs,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE); if(!q.buf) die("alloc"); issue(q); }
    while(inflight){ DWORD n; ULONG_PTR k; OVERLAPPED*o; if(!GetQueuedCompletionStatus(p,&n,&k,&o,INFINITE)) die("completion");
        Req*q=(Req*)o; double t=now(); inflight--; bytes+=n; lat.push_back(t-q->t0); if(t<end) issue(*q); }
    double dt=now()-start; std::sort(lat.begin(),lat.end());
    printf("%s bs=%7lu KiB qd=%2d : %8.1f MB/s %9.0f IOPS  p50=%7.3f ms p99=%7.3f ms\n",rnd?"rand":"seq ",bs/1024,qd,bytes/dt/1e6,lat.size()/dt,lat[lat.size()/2]*1e3,lat[(size_t)(lat.size()*0.99)]*1e3);
    for(auto&q:r) VirtualFree(q.buf,0,MEM_RELEASE); CloseHandle(p); CloseHandle(h);
}
int wmain(int c, wchar_t**v){
    if(c>=4 && !wcscmp(v[1],L"disk")){
        unsigned long long size=_wtoi64(v[3])*(1ull<<30); const DWORD W=8u<<20;
        HANDLE h=CreateFileW(v[2],GENERIC_WRITE,0,0,CREATE_NEW,FILE_FLAG_NO_BUFFERING|FILE_FLAG_WRITE_THROUGH,0);
        if(h==INVALID_HANDLE_VALUE) die("create");
        auto*b=(unsigned long long*)VirtualAlloc(0,W,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE); std::mt19937_64 g(7);
        double t=now(); bool ok=true;
        for(unsigned long long o=0;o<size&&ok;o+=W){ for(size_t i=0;i<W/8;i++) b[i]=g(); DWORD n; ok=WriteFile(h,b,W,&n,0)&&n==W; }
        CloseHandle(h); if(!ok){ DeleteFileW(v[2]); die("write"); }
        printf("file %.0f GiB written in %.1f s (includes data generation)\n",size/double(1<<30),now()-t);
        reads(v[2],size,8u<<20,4,false,8); reads(v[2],size,2u<<20,4,true,8); reads(v[2],size,2u<<20,16,true,8);
        reads(v[2],size,64u<<10,1,true,5); reads(v[2],size,64u<<10,32,true,5); reads(v[2],size,4096,1,true,5); reads(v[2],size,4096,32,true,5);
        if(!DeleteFileW(v[2])) die("delete"); return 0;
    }
    if(c>=3 && !wcscmp(v[1],L"ram")){
        int T=std::max(1,_wtoi(v[2])); const size_t N=256ull<<20; std::vector<std::vector<char*>> d(1); std::vector<char*> a(T);
        for(auto&p:a){ p=(char*)VirtualAlloc(0,N,MEM_COMMIT|MEM_RESERVE,PAGE_READWRITE); if(!p) die("alloc"); memset(p,1,N); }
        volatile long long sink=0; std::vector<std::thread> th; double t=now(); const int R=20;
        for(int i=0;i<T;i++) th.emplace_back([&,i]{ __m256i s=_mm256_setzero_si256(); for(int r=0;r<R;r++) for(size_t o=0;o<N;o+=128){
            s=_mm256_add_epi64(s,_mm256_load_si256((__m256i*)(a[i]+o))); s=_mm256_add_epi64(s,_mm256_load_si256((__m256i*)(a[i]+o+32)));
            s=_mm256_add_epi64(s,_mm256_load_si256((__m256i*)(a[i]+o+64))); s=_mm256_add_epi64(s,_mm256_load_si256((__m256i*)(a[i]+o+96))); }
            sink=sink+_mm256_extract_epi64(s,0); });
        for(auto&x:th) x.join(); printf("ram read threads=%d : %.1f GB/s\n",T,double(N)*R*T/(now()-t)/1e9); return 0;
    }
    fprintf(stderr,"usage: hwbench disk <new file> <GiB> | hwbench ram <threads>\n"); return 2;
}
