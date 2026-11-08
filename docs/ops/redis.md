# Redis online store on the ops instance

Redis holds the latest feature window per coin. The live streamer writes it after each completed hour, and the API reads it for `POST /predict` with no body. It holds only derived data: if it's lost or restarted empty, the next streamer run (within 5 minutes) writes the window again, so no persistence is configured.

## Setup

All commands run on the ops instance (`ssh crypto-ops`).

1. **Install Redis**

   ```bash
   sudo apt-get update && sudo apt-get install -y redis-server
   ```

2. **Require a password and turn off persistence.** Redis listens only on localhost by default (`bind 127.0.0.1 -::1`); keep it that way for now.

   ```bash
   REDIS_PASSWORD=$(openssl rand -hex 24)
   sudo tee /etc/redis/redis.conf.d-crypto-watch >/dev/null <<CONF
   requirepass $REDIS_PASSWORD
   save ""
   appendonly no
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
