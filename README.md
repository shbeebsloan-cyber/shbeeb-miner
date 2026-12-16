# Shbeeb Miner

A desktop controller for ShbeebHash v1. Start mining intentionally with a mainnet shb1 payout address. No wallet keys or node are needed. The address and choices are stored locally. Workers send the address, mode and a worker name to https://shbeebpool.com/coin over HTTPS. The worker name is the optional name you enter (letters, digits, _ and -, up to 16), or "miner" if left empty, followed by the device, such as miner-opencl0. The computer's name is not sent. Closing the window or stopping ends the local workers. There is no automatic startup.

## Run

- Apple silicon macOS 14 or newer. Open the included Shbeeb Miner.app from the Mac archive. This is a local ad hoc build without Apple notarization.
- Windows x64. Unzip the Windows archive and open Shbeeb Miner.exe from its folder. Source users need Python 3.12 and Shbeeb Miner.cmd.
- Linux x86-64. Extract the tar.gz and run the Shbeeb Miner executable in its folder. For source builds install Python 3.12 with venv, Qt desktop system dependencies and your GPU driver. Run `sh "Shbeeb Miner.sh"` in the extracted directory.
- From source on macOS, use `python3.12 bootstrap.py`.

The first source launch downloads the dependencies into .desktop-env. The packaged app contains the required mining kernels. On Linux the Qt xcb plugin needs libxcb-cursor0 and related X11 libraries. AMD and Intel GPUs need a vendor OpenCL driver. NVIDIA cards need drivers compatible with CUDA 12.8. Reopen the app after changing hardware or drivers.

## Using the dashboard

1. Enter your own SHBC payout address. The app checks its Bech32 or Bech32m checksum locally.
2. Choose Public for shared rewards or Solo for rewards when your worker finds a block. Both modes use Shbeeb Pool.
3. Enable the devices to run. The GPU is selected by default when available. Each switch can start or stop its own worker during a session. The last enabled device turning off ends the session.
4. Start mining. Wait for each worker's self-test and connection. Open Activity log for diagnostics. Stop before changing the payout or mode. Device rates are measured locally, and shares and blocks are session totals. A session can consume considerable power and generate heat.

The device row estimates the average time per share from the pool target and recent local hashrate. Individual waits can be much longer. The activity log shows target changes and individual pool replies. Accepted includes block-winning shares. Rejected includes stale submissions. Stopping preserves these counts until you start another session.

## Engines and hardware

- NVIDIA GeForce RTX 30, 40 and 50 series use precompiled Turbo v6 kernels on CUDA SM 86, 89 and 120. The driver must support CUDA 12.8. The worker validates both CUDA streams before accepting pool work. To regenerate the cubins, install nvidia-cuda-nvrtc-cu12==12.8.93 on Windows x64 or Linux x86-64 and run compile_kernels.py.
- Other GPUs use the standard OpenCL miner. Your GPU vendor's OpenCL runtime is required.
- CPU mining uses NumPy float32 matrix multiplication with the ShbeebHash reference self-test. Linux and Windows enumerate CPU packages where affinity is exposed. The OS can limit visible cores, including Windows processor-group limits. macOS uses the available CPU as one multi-threaded device.
- Each worker has its own process, device index and pool worker name. The app does not control remote servers.

## Build and test

Run `python3.12 bootstrap.py --build` or `py -3.12 bootstrap.py --build` on the target OS. Distribute the entire output directory in dist or the macOS app bundle. A manually triggered GitHub Actions workflow is included. No releases are automatically published.

Run `.desktop-env/bin/python test_desktop.py` (Windows uses .desktop-env/Scripts/python.exe). The test uses a loopback test pool, a synthetic address and real local hashing. It exercises public and solo modes, device switching, status and shutdown. It makes no live submissions.

The stock and Turbo engines were adapted from shbeebsloan-cyber/shbeeb-turbo-miner commit 3d4ccc0b48b6f0f5b585577ebe3eafa334149736. Changes include live statistics, CPU thread selection and a small CUDA driver backend. See LICENSE.

## Monitoring tabs

Miner shows this computer's measured speed. Network reads network and pool statistics from Shbeeb Pool. My Miners sends the valid address in Miner to the pool's public lookup API, even when local mining is stopped. It combines Public and Solo workers with shares over the last ten minutes. Pool estimates can differ from local measurements. Workers that use identical names and modes may appear as a single entry.

Matching local worker names use detected hardware. The pool supplies no hardware inventory, so other device labels are estimates based on worker names. Unknown means the name did not identify a supported type.

Each chart starts collecting when its tab is first opened, refreshes every 30 seconds, and keeps up to 15 minutes in memory. Changing the address clears the previous address history. During an outage the last successful snapshot remains visible with its update time.

Run .venv/bin/python test_dashboards.py with dependencies installed for a read-only live integration check using a public address from the pool statistics.
