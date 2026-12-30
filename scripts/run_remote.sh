#!/usr/bin/env bash
# Run a GPU job on the EC2 instance from the laptop, copy its results back, then stop the instance.
#
# The job runs under nohup on the instance, so a dropped SSH connection does not kill it; this
# script polls for a done-marker, copies the result folder and the log, and stops the instance.
# The stop runs on every exit once the instance is up, including a failed job, a failed copy, or
# Ctrl-C, so a mistake never leaves the instance running. Stop keeps the disk, so a failed job's
# results and log stay on the instance for a retry.
#
# Usage:
#   HOST=ubuntu@1.2.3.4 KEY=~/.ssh/cmu_llm_11967.pem scripts/run_remote.sh lora_qwen3_4b \
#     "uv run --group hw12 python trial_eligibility_evaluator/finetune_lora.py --epochs 3 --out data/hw12/lora_qwen3_4b" \
#     data/hw12/lora_qwen3_4b
#
# Arguments: NAME (log name), JOB (command run inside ~/aitx-agent), RESULT_DIR (relative to ~/aitx-agent).
# Environment: KEY (ssh key file), INSTANCE (default g6e), REGION (default us-east-1), USER_NAME (default ubuntu),
#              LOCAL_DIR (default data/hw12), POLL (seconds between checks, default 60),
#              HF_TOKEN (optional; passed to the job for gated Hugging Face models such as Llama),
#              SELF_STOP (default 1: the instance shuts itself down GRACE seconds after the job ends),
#              GRACE (default 600).
# The instance is started first, retrying every 15 seconds while AWS reports no capacity, and its
# address is read from AWS, so HOST need not be given; set HOST=user@address to skip the start.
# Set ATTACH=1 (with HOST) to skip starting the job and only poll, copy and stop, for a job
# that is already running on the instance.
set -euo pipefail

NAME=${1:?name}; JOB=${2:?job command}; RESULT_DIR=${3:?result dir on the instance}
KEY=${KEY:?set KEY=path/to/key.pem}
INSTANCE=${INSTANCE:-i-03256ddf79df2a182}; REGION=${REGION:-us-east-1}; USER_NAME=${USER_NAME:-ubuntu}
LOCAL_DIR=${LOCAL_DIR:-data/hw12}; POLL=${POLL:-60}
# After the job ends, the instance also shuts itself down, GRACE seconds later, so it stops even
# if this watcher is asleep or dead. GRACE gives the watcher time to copy the results first; the
# results stay on the disk either way. Set SELF_STOP=0 to turn this off.
SELF_STOP=${SELF_STOP:-1}; GRACE=${GRACE:-600}

# Stop the instance on any exit after it is known to be up. STOP_ON_EXIT stays 0 while the
# start is still being retried, so an interrupted wait does not try to stop a stopped instance.
STOP_ON_EXIT=0
stop_instance() {
  if [ "$STOP_ON_EXIT" = 1 ]; then
    aws ec2 stop-instances --instance-ids "$INSTANCE" --region "$REGION" >/dev/null 2>&1 \
      && echo "$(date +%H:%M:%S) stop requested for $INSTANCE" \
      || echo "$(date +%H:%M:%S) could not request a stop for $INSTANCE; stop it in the console"
  fi
}
trap stop_instance EXIT

if [ -z "${HOST:-}" ]; then
  until aws ec2 start-instances --instance-ids "$INSTANCE" --region "$REGION" >/dev/null 2>/tmp/start_err.txt; do
    if grep -q "InsufficientInstanceCapacity" /tmp/start_err.txt; then
      echo "$(date +%H:%M:%S) no capacity yet, retrying in 15 s"
      sleep 15
    else
      echo "start refused for another reason:"; cat /tmp/start_err.txt; exit 1
    fi
  done
  echo "$(date +%H:%M:%S) start accepted, waiting for the instance to run"
  aws ec2 wait instance-running --instance-ids "$INSTANCE" --region "$REGION"
  ADDRESS=$(aws ec2 describe-instances --instance-ids "$INSTANCE" --region "$REGION" \
    --query "Reservations[0].Instances[0].PublicIpAddress" --output text)
  HOST="$USER_NAME@$ADDRESS"
  STOP_ON_EXIT=1
  echo "$(date +%H:%M:%S) instance running at $ADDRESS; waiting for ssh"
  until ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 "$HOST" true 2>/dev/null; do sleep 10; done
fi
SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 "$HOST")
STOP_ON_EXIT=1   # HOST given or found: the instance is up either way

echo "$(date +%H:%M:%S) starting $NAME on $HOST"
# A non-interactive shell skips .bashrc, so uv and the NCBI key are not there by default:
# put uv's install dirs on the PATH and import the key line from .bashrc before the job.
SETUP='export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"; eval "$(grep -E "^export NCBI_API_KEY=" ~/.bashrc 2>/dev/null)"; cd ~/aitx-agent'
# A Hugging Face token given on the laptop is exported inside the job, so gated models download;
# it travels only in the ssh command and is never written to the log.
if [ -n "${HF_TOKEN:-}" ]; then SETUP="export HF_TOKEN=$HF_TOKEN; $SETUP"; fi
if [ -z "${ATTACH:-}" ]; then
  # setsid detaches the job from the ssh session and </dev/null closes its input. ssh -f puts
  # ssh itself in the background as soon as it has connected, so this script goes on to the
  # polling loop even when the remote side keeps the connection open (it did, twice).
  AFTER=""; if [ "$SELF_STOP" = 1 ]; then AFTER="; sleep $GRACE; sudo shutdown -h now"; fi
  ssh -f -i "$KEY" -o StrictHostKeyChecking=accept-new "$HOST" "$SETUP && mkdir -p logs && rm -f logs/$NAME.done && \
    setsid nohup bash -c '$SETUP; $JOB; echo \$? > logs/$NAME.done$AFTER' > logs/$NAME.log 2>&1 < /dev/null &"
  sleep 5
else
  echo "$(date +%H:%M:%S) ATTACH set: not starting the job, polling for logs/$NAME.done"
fi

while ! "${SSH[@]}" "test -f ~/aitx-agent/logs/$NAME.done" 2>/dev/null; do
  echo "$(date +%H:%M:%S) running... $("${SSH[@]}" "tail -n 1 ~/aitx-agent/logs/$NAME.log" 2>/dev/null | cut -c1-110)"
  sleep "$POLL"
done
EXIT=$("${SSH[@]}" "cat ~/aitx-agent/logs/$NAME.done")
echo "$(date +%H:%M:%S) job finished with exit code $EXIT"

mkdir -p "$LOCAL_DIR"
scp -i "$KEY" -r "$HOST:~/aitx-agent/$RESULT_DIR" "$LOCAL_DIR/"
scp -i "$KEY" "$HOST:~/aitx-agent/logs/$NAME.log" "$LOCAL_DIR/"
echo "$(date +%H:%M:%S) copied $RESULT_DIR and logs/$NAME.log to $LOCAL_DIR/"

if [ "$EXIT" != "0" ]; then
  echo "$(date +%H:%M:%S) job failed (exit $EXIT); its results and log stay on the instance's disk. Last log lines:"
  tail -n 5 "$LOCAL_DIR/$NAME.log"
fi
exit "$EXIT"   # the EXIT trap stops the instance
