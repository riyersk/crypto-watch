# AWS: S3 bucket and IAM access

One private S3 bucket holds everything that shouldn't live in Git:

| Prefix | Contents |
|---|---|
| `dvc/` | DVC remote (versioned datasets such as the 90-day backfill) |
| `raw/` | Raw data archive (5-minute and hourly), from the archive job |
| `mlflow/` | MLflow artifacts (models), once the MLflow server exists |

Access:
- **Ops instance** (archive job and the GitHub Actions runner): an IAM **role** attached to the instance. No access keys on the server or in GitHub.
- **Your Mac** (`dvc push` during development): a dedicated IAM user limited to this bucket.

Both use the same bucket-scoped policy. Everything below is in region `us-east-1`.

## 1. Bucket

S3 → **Create bucket**:
- **Name:** `crypto-watch-<your 12-digit account id>` (bucket names are global, so the account id keeps it unique)
- **Object Ownership:** ACLs disabled (default)
- **Block all public access:** on (default)
- **Bucket Versioning:** **Enable**, so overwritten or deleted objects can be recovered
- **Default encryption:** SSE-S3 (default)

## 2. Policy

IAM → Policies → **Create policy** → JSON. Replace `BUCKET` with your bucket name and name the policy `crypto-watch-s3-rw`:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "ListBucket",
      "Effect": "Allow",
      "Action": ["s3:ListBucket", "s3:GetBucketLocation"],
      "Resource": "arn:aws:s3:::BUCKET"
    },
    {
      "Sid": "ReadWriteObjects",
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject", "s3:AbortMultipartUpload"],
      "Resource": "arn:aws:s3:::BUCKET/*"
    }
  ]
}
```

There's deliberately no `s3:DeleteObject`: nothing in the pipeline needs to delete, and versioning keeps history if something is overwritten.

## 3. Role for the ops instance

IAM → Roles → **Create role**:
- **Trusted entity:** AWS service → **EC2**
- **Permissions:** `crypto-watch-s3-rw`
- **Name:** `crypto-watch-ops`

Attach it: EC2 → the ops instance → **Actions → Security → Modify IAM role** → `crypto-watch-ops` → Update.

Check from the instance (installs the AWS CLI once):

```bash
ssh crypto-ops
sudo snap install aws-cli --classic
aws sts get-caller-identity          # should show assumed-role/crypto-watch-ops/...
aws s3 ls s3://BUCKET                # empty output, no error
```

Because the GitHub Actions runner runs on this instance, CI jobs get the same access automatically.

## 4. User for local development

IAM → Users → **Create user**:
- **Name:** `crypto-watch-dev`, no console access
- **Permissions:** attach `crypto-watch-s3-rw` directly
- Then **Security credentials → Create access key → Command Line Interface (CLI)**

On your Mac, store it in a named profile (never in the repo):

```bash
brew install awscli
aws configure --profile crypto-watch      # paste the key; region us-east-1; output json
aws s3 ls s3://BUCKET --profile crypto-watch
```

## 5. DVC

The repo's `.dvc/config` points the default remote at `s3://BUCKET/dvc`. Tell DVC to use the profile on your Mac only (this writes to the git-ignored `.dvc/config.local`):

```bash
uv run dvc remote modify --local s3 profile crypto-watch
uv run dvc push
```

On the ops instance and in CI, no profile is set, so DVC uses the instance role.
