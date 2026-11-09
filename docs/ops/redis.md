# Redis online store on the ops instance

Redis on the ops instance holds two things:

- **The latest feature window per coin.** The live streamer writes it after each completed hour, and the API reads it for `POST /predict` with no body. It's derived data: if it's lost, the next streamer run (within 5 minutes) writes it again.
- **Shadow test records** from staging ([below](#shadow-test-records)): both models' predictions for each live hour, the evidence for promoting a candidate. They're deleted once the candidate is promoted or blocked, but losing them earlier would restart its shadow window, so Redis writes an append-only file (AOF) to survive a restart.

## Setup

All commands run on the ops instance (`ssh crypto-ops`).

1. **Install Redis**

   ```bash
   sudo apt-get update && sudo apt-get install -y redis-server
   ```

2. **Require a password and turn on the append-only file.** Snapshots stay off (`save ""`); the AOF alone is enough. Redis listens only on localhost by default (`bind 127.0.0.1 -::1`); keep it that way for now.

   ```bash
   REDIS_PASSWORD=$(openssl rand -hex 24)
   sudo tee /etc/redis/redis.conf.d-crypto-watch >/dev/null <<CONF
   requirepass $REDIS_PASSWORD
   save ""
   appendonly yes
   maxmemory 64mb
   maxmemory-policy noeviction
   CONF
   echo "include /etc/redis/redis.conf.d-crypto-watch" | sudo tee -a /etc/redis/redis.conf
   sudo chown redis:redis /etc/redis/redis.conf.d-crypto-watch
   sudo chmod 640 /etc/redis/redis.conf.d-crypto-watch
   sudo systemctl restart redis-server
   ```

3. **Give the streamer the URL.** It goes in the same file as the CoinGecko key (readable only by `ubuntu`):

   ```bash
   echo "REDIS_URL=redis://:$REDIS_PASSWORD@127.0.0.1:6379/0" >> /etc/crypto-watch/archive.env
   unset REDIS_PASSWORD
   ```

4. **Check.** After the next streamer run (every 5 minutes), the log reports the window, and Redis has the key:

   ```bash
   journalctl -u crypto-watch-streamer.service -n 5 --no-pager   # "online store: stored window ending ..."
   sudo systemctl start crypto-watch-streamer.service             # or run one now
   set -a; . /etc/crypto-watch/archive.env; set +a
   PW=${REDIS_URL#redis://:}; PW=${PW%@*}
   redis-cli --no-auth-warning -a "$PW" exists crypto-watch:features:window:bitcoin   # 1
   unset PW
   ```

   (`redis-cli -u` with a URL that has no username fails with WRONGPASS on some versions, so the password is passed with `-a`. The Python client reads the URL correctly.)

## Access from staging and production

The API on the staging and production hosts reads this Redis over the VPC ([hosts.md](hosts.md)):

- Redis also listens on the ops instance's private IP (`bind 127.0.0.1 -::1 <private IP>` in `/etc/redis/redis.conf.d-crypto-watch`), and keeps requiring the password.
- The ops security group allows TCP 6379 **only from the staging and production security groups**, never from `0.0.0.0/0`.
- The hosts get `REDIS_URL=redis://:<password>@<ops private IP>:6379/0` through their environment (Ansible, #63), not the image.

## Turning on the append-only file (setups from before #68)

Setups that followed the earlier version of step 2 have `appendonly no`. Turn it on without a restart, so staging and production keep their features. On the ops instance:

```bash
set -a; . /etc/crypto-watch/archive.env; set +a
PW=${REDIS_URL#redis://:}; PW=${PW%@*}
redis-cli --no-auth-warning -a "$PW" config set appendonly yes
sudo sed -i 's/^appendonly no$/appendonly yes/' /etc/redis/redis.conf.d-crypto-watch
sudo grep appendonly /etc/redis/redis.conf.d-crypto-watch
redis-cli --no-auth-warning -a "$PW" info persistence | grep -E 'aof_enabled|aof_rewrite_in_progress|aof_last_bgrewrite_status'
unset PW
```

The `config set` takes effect immediately (Redis writes the current data to a new AOF in the background); the `sed` keeps it on after a restart. Expect `appendonly yes` from `grep`, then `aof_enabled:1`, `aof_rewrite_in_progress:0` and `aof_last_bgrewrite_status:ok`.

## Shadow test records

Staging records the shadow test here (`app/shadow.py`). Once an hour, the candidate (`@staging`, the challenger) and the production model (`@production`, the champion) score the same window, and staging appends one entry with both models' probabilities, latencies and any errors. Keys, for `bitcoin`:

| Key | Type | Holds |
|---|---|---|
| `crypto-watch:shadow:bitcoin:crypto-watch-regime/<version>` | stream | One entry per hour for that challenger version; the entry ID is the hour |
| `crypto-watch:shadow:bitcoin:series` | hash | Each challenger version with records → its first hour |
| `crypto-watch:shadow:bitcoin:decided` | set | Versions already promoted or blocked; never recorded again |
| `crypto-watch:chaos:active` | string, expiring | Set by the chaos suite while it disturbs staging; hours recorded meanwhile are marked `disturbed` and left out of the evaluation |

- **Each hour once.** Redis only accepts an entry ID newer than the stream's last one, so the blue and green slots (and restarts) can't record an hour twice.
- **A new candidate starts a new stream** by itself, since the key has its version.
- **Deleted after the decision.** The promotion pipeline (#69) deletes the version's stream and adds it to `decided`, so a slot still holding that version can't start it again. Nothing is kept: the models are in MLflow and their inputs can be rebuilt from the raw archive, so any comparison can be run again offline.
- **Size.** About 1 KB per hour, so a 72-hour window is under 100 KB.

To look at them on the ops instance (with `PW` set as above):

```bash
redis-cli --no-auth-warning -a "$PW" hgetall crypto-watch:shadow:bitcoin:series
redis-cli --no-auth-warning -a "$PW" xlen crypto-watch:shadow:bitcoin:crypto-watch-regime/7
redis-cli --no-auth-warning -a "$PW" xrevrange crypto-watch:shadow:bitcoin:crypto-watch-regime/7 + - count 1
```
