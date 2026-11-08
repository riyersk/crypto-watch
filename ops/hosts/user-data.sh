#!/bin/bash
# First-boot script for the staging and production hosts (placeholders filled
# in when launching; see docs/ops/hosts.md). Everything else is configured by
# Ansible (#63).
set -euxo pipefail

hostnamectl set-hostname "__HOSTNAME__"

# The deploy key lets CI (Ansible) log in as ubuntu. It's separate from your
# own key, so it can be rotated or revoked on its own.
install -d -m 700 -o ubuntu -g ubuntu /home/ubuntu/.ssh
echo "__DEPLOY_PUBLIC_KEY__" >> /home/ubuntu/.ssh/authorized_keys
chown ubuntu:ubuntu /home/ubuntu/.ssh/authorized_keys
chmod 600 /home/ubuntu/.ssh/authorized_keys

# 2 GB of memory holds two API containers during a blue/green switch; swap
# absorbs the peak.
fallocate -l 2G /swapfile
chmod 600 /swapfile
mkswap /swapfile
swapon /swapfile
echo '/swapfile none swap sw 0 0' >> /etc/fstab
