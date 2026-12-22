# Inky release checks

## Release targets

**Build, test, scan and export the Docker hub only for x86-64 (`linux/amd64`).** Use the same target for Dokploy and local Docker checks. On Apple Silicon, use an amd64 builder or emulation. Skip ARM Docker images entirely.

For hub-only changes, reuse the signed Pi packages in `backend/pi`. When the display software, installer or shared protocol changes, [build both Pi packages](../README.md#building-a-new-pi-release) and test each against the same amd64 hub. The installer selects the package by Pi OS architecture.

| Target | Build | Checked here |
| --- | --- | --- |
| Docker hub on Intel or AMD server | `linux/amd64` | Built, exported, loaded and run with x86-64 emulation |
| Original Zero / Zero W, 32-bit Pi OS | armhf, ARMv6 with VFP | ARM1176 emulation, Bookworm and Trixie Python environments, 26 simulated display variants on each |
| Zero 2 W or newer, 32-bit Pi OS | same armhf package | ARMv6 baseline exercised. No physical 32-bit board tested |
| Zero 2 W or newer, 64-bit Pi OS | arm64 | ARM64 Linux, verified worker imports on Trixie, live SSH and manual installers |

## Check the dashboard locally

After building the frontend, run `node tests/browser/consistency.cjs` from the repository root with `playwright-core` available to Node. Set `CHROMIUM` to a local Chromium executable if needed. The test intercepts all requests and exercises two displays at 320, 390, 768 and 1280 pixels in both themes. Set `SCREENSHOTS` to an output directory to keep the results. `FRONTEND_DIST_DIR` can point to an alternate frontend build.

Run `python -m tests.browser.library` for the separate 5,000-photo journey through the local gateway and simulated Pi. This checks that the confirmed preview survives failed refreshes and that scheduling, cropping and photo comparison still work.

## Try a display on this Mac

1. Open [the local dashboard](http://127.0.0.1:18501). The temporary Compose project starts with an empty library. Automatic tagging on upload is off for this test so a first photo won't trigger a large model download.
2. On trusted, isolated Wi-Fi, open `dist/Connect Pi.command` in Finder. This optional launcher opens a temporary HTTP port on the Mac's private address for device traffic only. Leave its Terminal window open during testing. The dashboard stays on loopback. Photos and device credentials travel in cleartext on this test link. Use HTTPS for a permanent installation.
3. With the Pi powered off, attach the panel. In Raspberry Pi Imager choose OS Lite Bookworm or Trixie. When uncertain which Zero you have, **32-bit** covers both Zero generations. Set Wi-Fi, username, password and SSH. Write the card, boot and wait for the network.
4. Choose **Displays → Add Display → Hub address and manual SSH option**. Paste the address printed by the launcher into **Hub address reachable from the Pi**. Use **Get setup command** and run it once over SSH on the Pi. Keep the command private. Guided SSH is also available if Docker can reach the Pi by private IPv4. See [Pi setup](PI_SETUP.md).
5. After the automatic restart, check the panel name and resolution. Select **Manage display → More → Show info card**, then send a landscape photo from the Library and try a portrait crop. Confirm that the physical image matches the crop, orientation and expected palette. Check **Send history** and compare the confirmed preview. A driver return cannot establish real colour accuracy.
6. Schedule the same image twice. The second scheduled delivery should say **Unchanged** and the panel should stay still. A deliberate manual repeat should refresh. Close the bridge with Control-C, queue two photos, then reopen it. The newest should appear when the Pi reconnects. Keep the same hub address on subsequent tests.

To stop the whole local test VM, close the bridge, then run `LIMA_HOME=/tmp/inky-dev/vm /tmp/inky-dev/lima/bin/limactl stop inky` when you have finished testing. The temporary VM and bridge are local testing conveniences. If the VM stops or its temporary files disappear, the Docker archive below remains usable. Use a fresh pairing for a different hub. The bridge does not enable remote update or reboot.

## Load a saved image on another Docker host

Copy only `inkydocker-amd64.tar.gz` and `SHA256SUMS` to a fresh directory on the x86-64 host. Verify the entry for that archive even if an older checksum file lists other images. Export a strong `INKY_DASHBOARD_PASSWORD` in your shell before running these commands. A missing password prevents startup.

```sh
awk '$2 == "inkydocker-amd64.tar.gz"' SHA256SUMS | shasum -a 256 -c -
docker load -i inkydocker-amd64.tar.gz
docker run --platform linux/amd64 -d --name inky-test --restart unless-stopped \
  -p 127.0.0.1:5001:5001 \
  -v inky-test-data:/app/data -v inky-test-images:/app/images \
  -e SECRET_KEY="$(openssl rand -hex 32)" \
  -e INKY_DASHBOARD_USER=owner -e INKY_DASHBOARD_PASSWORD \
  -e AUTO_TAG_ON_UPLOAD=false inkydocker:rust-amd64
```

Use an HTTPS reverse proxy on the same host to reach port 5001, with the [device paths and streaming settings](NODE_PROTOCOL.md). For Docker Compose builds from the checkout, follow the [README](../README.md). The release signing key stays on the build machine. The Pi and Docker host only need the bundled public files.

## Software evidence from 12 December 2026

The tests below used Pi release `b1887db94d38df917022d95e774de7becfa284a0d5b2a64c2f87d650bd6e4e12`. That run also included an experimental ARM64 hub image. Future releases use only the amd64 hub target above.

- 100 hub Python tests, 52 Pi Python tests, 2 installer tests and 12 Rust tests passed. Rust formatting and strict Clippy passed. Both production UI builds and the container health checks passed.
- Trivy 0.77.0 reported zero critical or high findings on both CPU images. Each retained 27 medium, 12 low and 6 unclassified entries in Debian packages. The scan had no fixed version for those entries. Scans can miss bundled libraries and software compiled from source. The [image benchmark](../benchmarks/README.md) includes CPU time, quality metrics and limitations.
- The browser fixture used the packaged UI, real gateway and agent, and a simulated worker. It checked a 5,000-photo library, bounded initial load, paging, reconnect, filtering, off-page crop and rotation, confirmed preview, repeated frames and failed refresh on desktop and mobile layouts.
- Before the dependency refresh, guided SSH exercised host identity verification, password authentication, sudo and the signed package over an isolated Docker network. Manual installation used the generated command under an unprivileged user. Both installed the locked wheels and ran the agent as the service user. Raspberry Pi configuration, systemd, reboot and the physical panel were simulated.
- The table shows p95 milliseconds from the hub queue timestamp to recorded confirmation over HTTPS and WSS through an isolated reverse proxy. Each cell represents 100 sends. The ARM64 agent ran on Linux and the armhf agent used QEMU ARM1176 with Raspberry Pi OS libraries. Both used a simulated 800 × 480 worker with no panel delay. The idle worker did not time out during the burst.

| Worker mode | ARM64 agent | ARMv6 agent under emulation |
| --- | ---: | ---: |
| Warm | 29.0 | 22.2 |
| Idle timeout | 22.0 | 22.4 |
| On demand | 102.8 | 103.8 |

The table uses the second run. In the first run, while other checks were active, warm p95 reached 51.4 ms on ARM64 and 42.3 ms on ARMv6. Timing varies with VM load. These measurements do not establish a speedup over the previous build.

Each run checked an extra scheduled repeat with no refresh and a failed display operation that preserved the previous preview. Another 100 sends passed against the emulated amd64 hub. These measurements exclude real Wi-Fi, physical panel time and browser rendering. Keep the warm default until the hardware comparison.

A 130-second idle check with an installed simulated display showed no change in SQLite or its write-ahead log. A Docker restart reconnected without a duplicate refresh. Separate tests cover a lost confirmation, gateway restart during refresh, interrupted activation, bad signatures and rollback. Machine-readable evidence and screenshots are in the local `dist/qa` directory.

## Checks still requiring equipment or time

- Verify clean cold boot and systemd service operation on the board, real GPIO and SPI, panel detection, refresh, colours, a network outage and a failed-update recovery. Run the normal HTTPS proxy and signed maintenance on the target network.
- Compare matched 24-hour runs with an external meter using the same board, panel, wireless network, supply and 12 distinct photos plus scheduled repeats. Record Wh/day and repeat before estimating savings.
- Run the mixed 48-hour soak with hub restart, sync and network loss. Measure physical refresh time, queue delay and visible browser confirmation separately. A short simulation cannot verify battery life or long-term stability.
