# Staging and production hosts

Two EC2 instances run the API container, one per environment. Both read live features from Redis and models from MLflow on the ops instance; they hold no AWS credentials and nothing in S3 is reachable from them.

| | Staging | Production |
|---|---|---|
| Instance | `crypto-watch-staging`, t3.small (2 GB), Ubuntu 24.04, 20 GB | `crypto-watch-production`, same |
| Serves | `models:/crypto-watch-regime@staging` (plus `@production` as the champion for the shadow test) | `models:/crypto-watch-regime@production` |
| Security group | `crypto-watch-staging` | `crypto-watch-production` |
| SSH alias | `crypto-staging` | `crypto-prod` |
| Cost | ~$15/month + IPv4 ~$3.65 + disk ~$1.60 | same |

Docker, Nginx, the app and its settings are installed by Ansible (#63); this page only creates the machines and the network rules.

## Network

| Port | Staging and production accept it from | Why |
|---|---|---|
| 22 (SSH) | `crypto-watch-ci` security group, your IP | Ansible from CI; you |
| 80 (HTTP) | `crypto-watch-ci` security group, ops security group, your IP | deploy checks and chaos tests from CI; Prometheus on the ops instance scrapes `/metrics` (Week 4); you |
| 80 (HTTP), production only | `crypto-watch-cloudfront-origin` security group: CloudFront's origin-facing addresses (AWS-managed prefix list) | the public entry point, [cloudfront.md](cloudfront.md) |

| Port on the ops instance | Accepted from | Why |
|---|---|---|
| 6379 (Redis) | staging and production security groups | live features |
| 5000 (MLflow) | staging and production security groups | models, with the read-only `reader` account |

Nothing is open to `0.0.0.0/0`. The public reaches production through CloudFront, over HTTPS, with WAF rate limiting ([cloudfront.md](cloudfront.md)).

## Setup

On your Mac from the repo root, in one terminal session:

```bash
aws login --profile crypto-watch
export AWS_PROFILE=crypto-watch AWS_DEFAULT_REGION=us-east-1 AWS_PAGER=""   # no pager: output prints straight through
```

1. **Look up the ops instance and the CI runner's security group:**

   ```bash
   read -r OPS_ID VPC_ID SUBNET_ID OPS_SG OPS_IP < <(
     aws ec2 describe-instances --filters "Name=ip-address,Values=52.207.57.127" \
       --query 'Reservations[0].Instances[0].[InstanceId, VpcId, SubnetId, SecurityGroups[0].GroupId, PrivateIpAddress]' \
       --output text)
   CI_SG=$(aws ec2 describe-security-groups --filters Name=group-name,Values=crypto-watch-ci \
     --query 'SecurityGroups[0].GroupId' --output text)
   KEY=$(aws ec2 describe-instances --instance-ids "$OPS_ID" --query 'Reservations[0].Instances[0].KeyName' --output text)
   MY_IP="$(curl -s https://checkip.amazonaws.com)/32"
   echo "$OPS_ID $VPC_ID $SUBNET_ID $OPS_SG $OPS_IP $CI_SG $KEY $MY_IP"
   ```

2. **Deploy key** for Ansible from CI. It's added to both hosts at first boot, separately from your own key:

   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/crypto-watch-deploy -N "" -C "crypto-watch-deploy"
   ```

   The private key goes into GitHub Environment secrets in #63; don't commit it.

3. **Security groups** for both hosts, and their access to Redis and MLflow on the ops instance:

   ```bash
   for env in staging production; do
     sg=$(aws ec2 create-security-group --group-name "crypto-watch-$env" \
       --description "crypto-watch $env API host" --vpc-id "$VPC_ID" --query GroupId --output text)
     aws ec2 authorize-security-group-ingress --group-id "$sg" --ip-permissions \
       "IpProtocol=tcp,FromPort=22,ToPort=22,UserIdGroupPairs=[{GroupId=$CI_SG,Description=Ansible from CI}],IpRanges=[{CidrIp=$MY_IP,Description=you}]" \
       "IpProtocol=tcp,FromPort=80,ToPort=80,UserIdGroupPairs=[{GroupId=$CI_SG,Description=deploy checks and chaos from CI},{GroupId=$OPS_SG,Description=Prometheus}],IpRanges=[{CidrIp=$MY_IP,Description=you}]"
     aws ec2 authorize-security-group-ingress --group-id "$OPS_SG" --ip-permissions \
       "IpProtocol=tcp,FromPort=6379,ToPort=6379,UserIdGroupPairs=[{GroupId=$sg,Description=Redis from $env}]" \
       "IpProtocol=tcp,FromPort=5000,ToPort=5000,UserIdGroupPairs=[{GroupId=$sg,Description=MLflow from $env}]"
     echo "$env security group: $sg"
   done
   ```

4. **Launch both hosts** with an Elastic IP each:

   ```bash
   AMI=$(aws ssm get-parameter --name /aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id \
     --query Parameter.Value --output text)
   for env in staging production; do
     sg=$(aws ec2 describe-security-groups --filters Name=group-name,Values="crypto-watch-$env" \
       --query 'SecurityGroups[0].GroupId' --output text)
     user_data=$(sed -e "s|__HOSTNAME__|crypto-watch-$env|" \
       -e "s|__DEPLOY_PUBLIC_KEY__|$(cat ~/.ssh/crypto-watch-deploy.pub)|" ops/hosts/user-data.sh)
     id=$(aws ec2 run-instances --image-id "$AMI" --instance-type t3.small --key-name "$KEY" \
       --subnet-id "$SUBNET_ID" --security-group-ids "$sg" --metadata-options HttpTokens=required \
       --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=20,VolumeType=gp3}' \
       --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=crypto-watch-$env},{Key=Project,Value=crypto-watch},{Key=Environment,Value=$env}]" \
       --user-data "$user_data" --query 'Instances[0].InstanceId' --output text)
     aws ec2 wait instance-running --instance-ids "$id"
     alloc=$(aws ec2 allocate-address --domain vpc \
       --tag-specifications "ResourceType=elastic-ip,Tags=[{Key=Name,Value=crypto-watch-$env}]" \
       --query AllocationId --output text)
     aws ec2 associate-address --instance-id "$id" --allocation-id "$alloc" >/dev/null
     ip=$(aws ec2 describe-addresses --allocation-ids "$alloc" --query 'Addresses[0].PublicIp' --output text)
     private=$(aws ec2 describe-instances --instance-ids "$id" \
       --query 'Reservations[0].Instances[0].PrivateIpAddress' --output text)
     echo "$env: instance $id  public $ip  private $private"
   done
   ```

   Save the output. You connect to the public IPs; Ansible on the CI runner connects inside the VPC, so its inventory (#63) uses the **private** IPs.

5. **SSH aliases** in `~/.ssh/config` (your key, the public IPs from step 4):

   ```
   Host crypto-staging
     HostName <staging public IP>
     User ubuntu
     IdentityFile /Users/subramanianiyer/Documents/Courses/NCSU/csc519-devops/aws_key.pem
     IdentitiesOnly yes

   Host crypto-prod
     HostName <production public IP>
     User ubuntu
     IdentityFile /Users/subramanianiyer/Documents/Courses/NCSU/csc519-devops/aws_key.pem
     IdentitiesOnly yes
   ```

   Check both, including that first boot finished (hostname, swap, deploy key):

   ```bash
   for h in crypto-staging crypto-prod; do
     ssh "$h" 'hostname; swapon --show --noheadings; grep -c crypto-watch-deploy ~/.ssh/authorized_keys'
   done
   ```

6. **Let Redis listen on the VPC.** On the ops instance, add its private IP to Redis's `bind` (Redis keeps requiring the password):

   ```bash
   ssh crypto-ops
   ip=$(hostname -I | awk '{print $1}')
   echo "bind 127.0.0.1 -::1 $ip" | sudo tee -a /etc/redis/redis.conf.d-crypto-watch
   sudo systemctl restart redis-server
   ss -ltn | grep 6379        # 127.0.0.1:6379 and <private ip>:6379
   ```

7. **Check access from each host.** From staging (and the same from production), Redis and MLflow on the ops instance should answer, with the ops private IP from step 1:

   ```bash
   ssh crypto-staging "timeout 3 bash -c '</dev/tcp/$OPS_IP/6379' && echo redis ok; curl -s http://$OPS_IP:5000/health; echo"
   ```

   Expect `redis ok` and `OK`. A timeout means a security group rule is missing.

## Tearing down

Terminate the instances, then release the Elastic IPs (they cost money while unattached) and delete the security groups and the ops rules that name them.
