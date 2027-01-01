# Kroll Engine

**Run mixture-of-experts models much larger than the video memory, on a single PC.**

[Français](README.md) (main version) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Cite](#citation)

Kroll Engine is an inference engine written in C++20 and Rust, with Vulkan compute on the graphics card and AVX2 / AVX-512 on the processor. It embeds no other engine and uses neither CUDA nor HIP. It writes one answer at a time and aims at writing speed. The detailed documentation is in French.

| | NemoChonk engine | DeepSeek engine |
|---|---|---|
| Model | NemoChonk Nano 95B-A7B, 55.2 GB | DeepSeek-V4.1-Flash, 103.8 GB plus a 110.6 GB table |
| Status | **In daily use** | **Development stopped** on 31 December 2026, below its goal of 20 tokens/s |
| Experts kept in | VRAM and RAM | VRAM, RAM and SSD |
| Draft model | DFlash 2 | DSpark |
| Measured writing | about 30 tokens/s in real use, 35 to 43 in benchmarks | 16 to 16.5 tokens/s in fast mode, 7 to 9 in exact mode |
| Measured reading | 182 tokens/s on 256 tokens, 643 on 4,096 | at most 8 tokens per pass |

Measured on one machine, the only configuration tried: Xeon W-2123 (4 cores, AVX-512), 64 GB of RAM, Radeon RX 7600 XT 16 GB, Windows 11.

## How it works

- The parts of the model used by every token stay on the card, with the experts most used at the moment. This choice follows the conversation.
- The processor computes the other experts in RAM, while the card works.
- A small draft model proposes several tokens, checked in one pass. The acceptance rule keeps the distribution of the large model.
- For NemoChonk, the output matrix uses [CASPEeR](https://github.com/MalphasXIII/CASPEeR): a 2-bit screen, then a rescore with the real weights.

## Build and run

Windows 11, Visual Studio Build Tools 2022, CMake 3.28+, Ninja, Rust 1.101 and the Vulkan SDK 1.4 are needed. Models are not included.

```powershell
$env:VULKAN_SDK = "C:\VulkanSDK\1.4.370.0"
.\install\kroll.ps1 -Action Build -Engine nemochonk
.\install\kroll.ps1 -Action Install -Engine nemochonk
.\dist\kroll-engine.exe init --model C:\Models\NemoChonk\model-00001-of-00002.gguf
.\install\kroll.ps1 -Action Launch
```

Before launching, set `draft` and `"default_mode": "exact"` in `dist\config\engine.json`; see [engine.json(5)](docs/man/engine.json.5.md). The server speaks the OpenAI chat format on `http://127.0.0.1:8080`.

## Load and unload the engine

The model stays in memory while `kroll-engine.exe serve` runs. Run these lines from the repository folder to create two Desktop icons, with no extra program:

```powershell
$exe = (Resolve-Path .\dist\kroll-engine.exe).Path
$shell = New-Object -ComObject WScript.Shell
$desktop = [Environment]::GetFolderPath('Desktop')

$load = $shell.CreateShortcut("$desktop\Load Kroll Engine.lnk")
$load.TargetPath = "$env:SystemRoot\System32\conhost.exe"
$load.Arguments = "`"$exe`" serve"
$load.WorkingDirectory = Split-Path $exe
$load.WindowStyle = 7
$load.Save()

$unload = $shell.CreateShortcut("$desktop\Unload Kroll Engine.lnk")
$unload.TargetPath = "$env:SystemRoot\System32\taskkill.exe"
$unload.Arguments = '/F /IM kroll-engine.exe'
$unload.WindowStyle = 7
$unload.Save()
```

- **Load** starts the server in a minimized window. Closing that window stops the engine. A second server will not start with the same configuration. NemoChonk takes about 40 seconds to be ready on the test machine.
- **Unload** immediately stops every running `kroll-engine.exe` and frees the memory. **An answer being written is cut off.** For a clean stop, press Ctrl+C in the server window.

`(Invoke-RestMethod http://127.0.0.1:8080/health).status` returns `ok` when the engine is ready; `loading` or an error means it is still loading or stopped.

These shortcuts were tried on a copy of the program without a model, not yet with the real NemoChonk.

## Status

This repository joins four working copies. **The whole has not been rebuilt in this layout yet.** The choice between two engines in one application was tested with a fake engine only.

## Citation

If you use this engine, its code or its measurements, **please cite it**:

> G. Biesse (2027). *Kroll Engine: inference of large mixture-of-experts models on one PC, with a Xeon and Vulkan*. https://github.com/MalphasXIII/Engine

See [CITATION.cff](CITATION.cff).

## License

[MIT](LICENSE). Citation is a request, not a condition. Third-party elements and models keep their own licenses: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
