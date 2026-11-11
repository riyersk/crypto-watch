# Public entry point: CloudFront

People outside the project reach the page and the API through a CloudFront distribution in front of production, at `https://<distribution>.cloudfront.net`. Production's port 80 accepts only CloudFront's addresses, the CI runner, the ops instance and your IP; it is never open to the whole internet.

| | |
|---|---|
| Plan | CloudFront flat-rate **Free**: $0 a month, 1M requests and 100 GB a month, no overage charges (sustained excess can mean slower delivery, not a bill) |
| Included | HTTPS, always-on DDoS protection, AWS WAF (5 rules), IP-based rate limiting |
| Not included | Access logs and WAF request logs (Pro, $15 a month), an uptime SLA |
| Origin | Production's public DNS name, HTTP on port 80 (Nginx, then the live slot) |
| Caching | The API sends `Cache-Control: no-store`, the page `public, max-age=60`, so forecasts are never served stale |

**Why this and not opening port 80 or a load balancer.** Opening port 80 to everyone would leave the API on plain HTTP with no protection against one client hammering it. A load balancer with AWS WAF costs about $30-35 a month (the load balancer ~$16, its public IPv4 addresses ~$7, WAF ~$5 plus $1 per rule and $0.60 per million requests) and adds no redundancy with one instance. CloudFront's Free plan gives HTTPS, WAF and rate limiting for $0. It doesn't protect against everything (no bot management or advanced DDoS rules below the $200 Business plan), which the report notes.

**What doesn't change.** Deploys, the chaos suite and monitoring all run inside the VPC and don't go through CloudFront. `/metrics` stays refused: Nginx allows it only from the VPC, and CloudFront's addresses aren't in it. `/reload` still needs its token.

**Request budget.** The page asks for 4 things a minute, about 173,000 requests a month for a tab left open around the clock, so 1M requests is roughly six tabs always open, far more than a class project needs. AWS emails at 50%, 80% and 100% of the allowance.

## Setup

Sign in as your admin user, not root. If choosing the plan says you're not authorized, IAM users don't have billing access yet: as root, Account → **IAM user and role access to Billing information** → Activate IAM Access, then continue as the admin user.

1. **Release the caching headers first.** Production must send `Cache-Control` (v1.7.0 or later) before CloudFront goes in front of it. Check:

   ```bash
   ssh crypto-prod 'curl -sI localhost/health | grep -i cache-control'   # expect: no-store
   ```

2. **Let CloudFront reach production** (from the repository, with your AWS CLI credentials). It prints the origin domain for the next step:

   ```bash
   bash ops/cloudfront/origin-sg.sh
   ```

3. **Create the distribution** (CloudFront console → Create distribution):
   - Plan: **Free**
   - Origin: a custom origin with the domain printed in step 2 (`ec2-…compute-1.amazonaws.com`), protocol **HTTP only**, port 80
   - Allowed HTTP methods: all (GET, HEAD, OPTIONS, PUT, POST, PATCH, DELETE): `/predict` and `/reload` are POSTs
   - Viewer protocol: redirect HTTP to HTTPS
   - Security: WAF on, with **rate limiting** (the plan's IP-based rate limiting)

   Deploying takes a few minutes; the console shows the `….cloudfront.net` domain.

4. **Test from outside**, for example from your phone on mobile data:

   ```bash
   D=https://<distribution>.cloudfront.net
   curl -s "$D/health" | python3 -m json.tool | head      # status ok
   curl -s -o /dev/null -w "%{http_code}\n" "$D/metrics"  # 403: VPC only
   curl -sI "$D/predictions" | grep -i -E "cache-control|x-cache"
   ```

   Then open `$D/` in a browser. That's the address to share.

## Removing it

1. CloudFront console: disable the distribution, wait until it's deployed, then delete it (and cancel the Free plan if the console keeps it).
2. `bash ops/cloudfront/origin-sg.sh --remove` detaches and deletes the origin security group.

Production is then reachable only from the VPC and your IP again.
