# eng_memio

The real hardware behind `mem::ExpertStore`, and the Engram table.

- `ExpertDisk`: one group of three direct reads per expert. All groups ring one `io::Bell`, so `next` sleeps until any of them finishes; `wake` rings it too.
- `ExpertGpu`: a thread copies experts to staging memory and submits them on the transfer queue. Fences are one ascending list shared by copies and `note`d compute tickets. A compute submission that reads slots waits for `visible()`.
- `EngramReader`: packed rows in an 8-way RAM cache, reads merged by sector.

Never open a model file through the Windows cache while the engine runs: Windows may then serve direct reads of that file one at a time (384 Engram rows took 220 ms instead of 5). The GGUF header reader bypasses the cache for this reason.

Measured by `memio_bench` (30 December 2026, six runs):

| | measured | goal |
|---|---|---|
| experts from the SSD, 8 in flight | 2.5 GB/s | 90 % of `eng_io` alone |
| copies to VRAM | 6.66 GB/s | 5.5 GB/s |
| `copy` call | 0.2 to 0.4 us | 5 us |
| 384 new Engram rows | 4.9 to 5.3 ms | 5 ms |
| 384 Engram rows in RAM | 0.21 ms | 0.1 ms, missed: decoding takes most of it |

Additions to the frozen interface: `visible`, `buffer_of`, `offset_of`; `io::Bell` in `eng_io`.
