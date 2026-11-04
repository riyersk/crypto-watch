# 5-minute archive on the ops instance

The archive job (`streamer/archive.py`) runs on the ops instance every 12 hours via a systemd timer and saves CoinGecko's last 24 hours of 5-minute data to `/var/lib/crypto-watch/archive/bitcoin/<YYYY-MM-DD>.parquet`.

This is a manual setup to start collecting data now. It will be moved into the Ansible playbook for the ops instance in Week 3.

## One-time setup

All commands run on the ops instance (`ssh crypto-ops`).

1. **Install uv**

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. **Give the instance read-only access to the repo** with a deploy key:

   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/crypto-watch-deploy -N "" -C "crypto-watch-ops"
   cat ~/.ssh/crypto-watch-deploy.pub
   ```

   On GitHub: repo → Settings → Deploy keys → Add deploy key, paste the public key, and leave "Allow write access" unchecked. Then tell SSH to use it:

   ```bash
   cat >> ~/.ssh/config <<'CFG'
   Host github.com
     IdentityFile ~/.ssh/crypto-watch-deploy
     IdentitiesOnly yes
   CFG
   ```

3. **Clone the code**

   ```bash
   sudo mkdir -p /opt/crypto-watch && sudo chown ubuntu:ubuntu /opt/crypto-watch
   git clone --branch develop git@github.com:siyer5_ncstate/crypto-watch.git /opt/crypto-watch
   ```

   The job runs from `develop` until code releases are automated, then switches to tagged releases on `main`.

4. **Store the API key** outside the repo, readable only by `ubuntu`:

   ```bash
   sudo mkdir -p /etc/crypto-watch
   sudo install -m 600 -o ubuntu -g ubuntu /dev/null /etc/crypto-watch/archive.env
   nano /etc/crypto-watch/archive.env      # add: COINGECKO_API_KEY=your-key
   ```

5. **Create the data directory**

   ```bash
   sudo mkdir -p /var/lib/crypto-watch/archive
   sudo chown ubuntu:ubuntu /var/lib/crypto-watch/archive
   ```

6. **Install and start the timer**

   ```bash
   sudo cp /opt/crypto-watch/ops/systemd/crypto-watch-archive.* /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now crypto-watch-archive.timer
   ```

7. **Run once now and check it worked**

   ```bash
   sudo systemctl start crypto-watch-archive.service
   journalctl -u crypto-watch-archive.service -n 20 --no-pager
   ls /var/lib/crypto-watch/archive/bitcoin/
   ```

   The log should say `Archived ~288 points (...) into <dates>`.

## Day to day

- **Next scheduled runs:** `systemctl list-timers crypto-watch-archive.timer`
- **Recent runs:** `journalctl -u crypto-watch-archive.service --since "2 days ago"`
- **Update the code:** `cd /opt/crypto-watch && git pull`
