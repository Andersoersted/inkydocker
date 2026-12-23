# Add a Raspberry Pi display to InkyDocker

Use a normal Raspberry Pi OS card. Once Raspberry Pi Imager finishes writing it, put the card straight into the Pi. **You do not need to open the card in Finder, copy files or use Terminal for the guided setup.**

You'll need a Raspberry Pi running 32-bit or 64-bit Pi OS, a compatible Pimoroni Inky display, a microSD card, a power supply, internet access and a running [InkyDocker hub](../README.md#quick-start-docker). Attach the display with the Pi powered off.

For the guided installation, the computer running the hub must be able to connect to the Pi over your network. Open the hub over HTTPS or on the hub computer at localhost. If your hub runs elsewhere and cannot reach your home Wi-Fi, see [Install from a Mac](#install-from-a-mac).

## 1. Prepare the Pi

If your Pi already runs Raspberry Pi OS Bookworm or Trixie and accepts password logins over SSH, skip to step 2.

1. Install [Raspberry Pi Imager](https://www.raspberrypi.com/software/) and insert the microSD card into your computer.
2. Select your Pi model, then choose **Raspberry Pi OS Lite**. Use **32-bit** for the original Zero or Zero W. For a Zero 2 W choose **64-bit** or **32-bit**. If unsure, 32-bit is compatible with both Zero generations. The installer selects the matching binary automatically. Look under **Raspberry Pi OS (other)** if needed. Choose the correct card. **Writing it erases everything on that card.**
3. In the customisation screens, set a unique hostname such as `frame`, a username such as `alex`, and a strong password. Remember all three. Use a different hostname for every Pi.
4. Choose your country, Wi-Fi name and Wi-Fi password. You can also use Ethernet.
5. Under **Remote Access**, enable **SSH** and select **Use password authentication**. This lets InkyDocker sign in once to install the display software. [Raspberry Pi’s SSH instructions](https://www.raspberrypi.com/documentation/computers/remote-access.html#enable-the-ssh-server) show the options.
6. Write the card and wait for verification. Eject it, put it into the Pi and switch on the power. Give the Pi a few minutes to start and join the network.

## 2. Find the Pi in InkyDocker

Open **Displays → Add Display**.

- **Display name** is the label you want to see in InkyDocker, such as **Living room**.
- **Pi address** is your hostname with `.local` added. If you named the Pi `frame`, enter `frame.local`. You can also enter its IP address.

Choose **Find my Pi**. If the hostname fails, open your router’s app or web page, find **Connected devices**, look for the hostname you chose and enter its IP address. Docker networks often cannot resolve names ending in `.local`.

![Find the Pi using a display name and its network address](pi-setup/find.png)

## 3. Sign in once

Check that the IP address belongs to your Pi. The fingerprint identifies its SSH key. The screenshot uses an example. If you have a known fingerprint, compare it. Stop if the address or identity is unexpected.

Enter the **Pi username** and **Pi password** from step 1. These are separate from the Wi-Fi password and the hub login. Select **Trust Pi and install**. The hub checks the SSH identity again before signing in. It uses the password during this installation and does not save it in its database.

![Confirm the address and enter the Raspberry Pi login](pi-setup/login.png)

Keep the Pi plugged in. The wizard follows installation, reboot, panel detection and the connection to the hub. Installation leaves the panel unchanged until you send something. Installation needs internet access and may take several minutes. Return to **Displays** in the same browser if you reload the page.

When **Your display is ready** appears, choose **Manage display**.

![A paired display with its detected model and resolution](pi-setup/ready.png)

## 4. Show the first photo

1. Open **Library** and upload or choose a photo. Select your new display.
2. Adjust the crop and send it. The hub crops the original before reducing it to the panel resolution. The hub offers the photo immediately over the live connection. Allow time for the physical refresh. The screen may flash several times.
3. Check **Displays → Manage → Send history**. Look for **Displayed** after the Pi confirms the refresh. Compare orientation, framing and colours with the actual panel. A scheduled repeat should show **Unchanged** without flashing the panel.
4. To rotate an album for one day, open the album in Library and choose **Rotate whole album**. To show single photos instead, tick them and choose **Schedule these**. For a repeating rule, open **Schedule → Advanced schedules → New Schedule → Photo Rotation**. Choose photos or a subscribed Immich album, a time window and the interval. Outside planned blocks the display keeps its last image.

## Where to see status and make changes

- **InkyDocker** manages photos, orientation, schedules and updates. Displays enrolled over HTTPS check for the hub’s tested app and driver release on Sundays at 03:00 in the hub time zone. Adjust this under **Displays → Manage → Pi & updates → Automatic display updates**. **Update now** requests the release immediately. Debian security updates run separately on the Pi.
- **The Pi’s own web page** shows the last image, connection, display model, resolution, driver and system usage. Choose **Open local status page** under **Pi & updates** or **View Pi** in InkyDocker, or visit `http://frame.local` using your hostname or IP. This page is read-only. People on the same network can see the photo. Keep it on a trusted network.
- **After installation** the Pi contacts the hub on its own. You can disable SSH if you no longer use it. No router port forwarding is required. If the network goes down, the last image stays on the screen. On reconnection the Pi requests the latest pending image.

## Troubleshooting

| What you see | What to try |
| --- | --- |
| Find my Pi cannot connect | Allow a few minutes for first boot. Try the IP from your router. Check that the hub computer can reach the same private network and that SSH is enabled. Guest Wi-Fi often isolates devices. |
| The login fails | Use the username and password from Imager. Check keyboard layout and Caps Lock. The user needs administrator privileges through sudo. |
| The SSH identity changed | A reflash can change the key. Verify the device in your router first. Go back and select **Find my Pi** again. |
| The hub is open at localhost | Expand **Hub address and manual SSH option**. Give the Pi a hub address it can reach, such as the hub computer’s LAN address with port 5001 or its HTTPS domain. Localhost on the Pi refers to the Pi itself. |
| Waiting for the Pi after installation | Check that the Pi can reach the hub and the internet. A proxy login must allow the authenticated device route described below. An unused setup key expires after 24 hours. **Start over** cancels the pending key. |
| The display cannot be detected | Switch off power. Check the connector, ribbon cable and panel model, then power on again. |
| The photo stays queued | Check the Pi’s local status page. Wait for the refresh to finish and the Pi to reconnect. A more recent photo takes priority over an older pending one. |

## Install from a Mac

Use this fallback if the hub runs outside your home network or you use SSH keys. You still do not need to copy anything to the card.

1. In **Displays → Add Display**, enter a display name. Expand **Hub address and manual SSH option**. Check the address and select **Get setup command**.
2. On the Mac, open **Terminal**. Type `ssh alex@frame.local`, replacing `alex` and `frame` with the username and hostname from Imager. You may use the Pi’s IP instead. Verify its identity and sign in. Terminal hides the password as you type.
3. Paste the command from InkyDocker into that SSH session and press Return. Keep it private. It contains a single-use setup key. The session disconnects when the Pi restarts.
4. Follow progress on the same InkyDocker page. The connection to the hub and day-to-day control work the same way after installation.

## Notes for self-hosters

Protect the dashboard with a login and HTTPS. The guided SSH installer connects only to a private IPv4 address on TCP port 22, with a specific host key confirmed by the operator. It checks the Pi OS userspace and Raspberry Pi configuration tools. The installer uses a temporary systemd unit, enables SPI and I²C, installs the tested Pimoroni driver, enables unattended security updates and reboots once. Use a fresh card and a new hub database.

The Pi needs an address it can reach after reboot. Use a stable HTTPS domain. For an isolated test network, the hub can explicitly enable HTTP with `INKY_ALLOW_HTTP=true`. Credentials and photos travel in cleartext in this mode. Remote update and reboot require HTTPS.

At a reverse proxy, pass `POST /device/v1/pair`, WebSocket upgrades at `GET /device/v1/connect` and GET/HEAD downloads under `/device/v1/release/` through to port 5001 without a browser login. Forward `X-Inky-Key` on pairing and WebSocket requests. Protect the rest of the site, including `/api/v1/events`, with a login. Avoid buffering that stream. See the [protocol notes](NODE_PROTOCOL.md).

For diagnostics on the Pi, use `sudo journalctl -u inky-firstboot -u rpiinky -u rpiinky-maintenance --no-pager -n 100`. Avoid adding the same Pi twice.
