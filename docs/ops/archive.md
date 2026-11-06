# Raw data archive on the ops instance

The archive job (`streamer/archive.py`) runs on the ops instance every 12 hours via a systemd timer. CoinGecko serves 5-minute data only for the last day and hourly data only for the last 90 days, so each run saves the latest 24 hours of 5-minute data and 48 hours of hourly data into the **raw archive**, then copies the archive to S3. Two API calls per run, about 120 per month.

## Layout

```
/var/lib/crypto-watch/raw/                      (local)
s3://crypto-watch-457663127228/raw/             (S3, the source of truth)
└── source=coingecko/
    ├── granularity=1h/coin=bitcoin/date=2026-11-05/data.parquet
    └── granularity=5min/coin=bitcoin/date=2026-11-05/data.parquet
```

Every row has `timestamp` (the time described), `price`, `volume` and `received_at` (when it was fetched). A value that changes between fetches is stored as a new revision, never overwritten, so `streamer.raw.read_raw(..., as_of=...)` and `model.train --as-of ...` can reproduce exactly what was known at any past time.

**This instance is the only writer** of `raw/`. Your Mac and other machines read from S3:

```bash
aws s3 sync s3://crypto-watch-457663127228/raw data/raw --profile crypto-watch
```

## One-time setup

All commands run on the ops instance (`ssh crypto-ops`). This assumes the instance role and AWS CLI from [aws.md](aws.md).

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

5. **Create the archive directory**

   ```bash
   sudo mkdir -p /var/lib/crypto-watch/raw
   sudo chown ubuntu:ubuntu /var/lib/crypto-watch/raw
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
   aws s3 ls s3://crypto-watch-457663127228/raw/ --recursive | tail
   ```

   The log should show about 287 `5min` points and 47 `1h` points (the newest point of each fetch is skipped; see `drop_live_point`).

## Day to day

- **Next scheduled runs:** `systemctl list-timers crypto-watch-archive.timer`
- **Recent runs:** `journalctl -u crypto-watch-archive.service --since "2 days ago"`
- **Update the code:** `cd /opt/crypto-watch && git pull`, then reinstall the unit files if `ops/systemd/` changed (step 6)

## Migrating from the earlier layout

Earlier versions wrote `archive/<granularity>/bitcoin/<date>.parquet` without `received_at`, and the 90-day backfill lived only in DVC. Move both into the raw archive once. `received_at` is set to each file's last-modified time for archive files, and to the backfill's fetch time for the backfill: possibly later than the real fetch, never earlier.

```bash
# On your Mac: copy the backfill to the instance
scp data/raw/bitcoin_hourly_90d.parquet crypto-ops:/tmp/

# On the instance
ssh crypto-ops
cd /opt/crypto-watch && git pull
sudo mkdir -p /var/lib/crypto-watch/raw && sudo chown ubuntu:ubuntu /var/lib/crypto-watch/raw
~/.local/bin/uv run --frozen --no-dev python -m streamer.migrate_raw \
    --root /var/lib/crypto-watch/raw \
    --old-archive /var/lib/crypto-watch/archive \
    --backfill /tmp/bitcoin_hourly_90d.parquet --backfill-received-at 2026-11-04T18:40:00Z
sudo cp ops/systemd/crypto-watch-archive.* /etc/systemd/system/ && sudo systemctl daemon-reload
sudo systemctl start crypto-watch-archive.service      # archives and syncs to S3
aws s3 ls s3://crypto-watch-457663127228/raw/ --recursive | head
```

Once the S3 listing looks right, the old `/var/lib/crypto-watch/archive` directory can be removed.
