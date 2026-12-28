#!/bin/bash
# what RunPod's own base image did for us: let our ssh key in, start sshd, stay alive
mkdir -p /root/.ssh && chmod 700 /root/.ssh
[ -n "$PUBLIC_KEY" ] && echo "$PUBLIC_KEY" >> /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys
ssh-keygen -A >/dev/null 2>&1
mkdir -p /run/sshd && /usr/sbin/sshd
sleep infinity
