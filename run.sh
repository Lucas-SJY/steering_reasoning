#!/usr/bin/env bash
# Run the verification locally or as a one-GPU Job on NRP.
#
#   ./run.sh local [args]   run the pipeline here (conda env steering_repre), args go to steer_verify
#   ./run.sh image          docker login + build + push the image
#   ./run.sh secrets        (re)create the pull Secret and the HF_TOKEN Secret
#   ./run.sh submit         (re)submit the Job
#   ./run.sh logs           wait for the pod, then follow its logs
#   ./run.sh status         job, pods, recent events
#   ./run.sh fetch          copy the run's results from the PVC to runs/<RUN_NAME>/results
#   ./run.sh clean          delete the Job
#   ./run.sh render         print the rendered Job manifest
#   ./run.sh cluster        image + secrets + submit + logs
#
# Cluster access, registry token and HF token are read from ../train/.env (TRAIN_ENV overrides
# the path); nothing secret is stored in this directory. Settings for this project, all
# overridable from the environment:
#   STEER_MODEL   Qwen/Qwen3-8B             STEER_RUN    qwen3-8b_plain_last
#   STEER_ARGS    extra steer_verify flags  STEER_JOB    steering-repre
#   STEER_IMAGE   <registry path of IMAGE>/steering-repre:latest
#   STEER_PVC     PVC_NAME from ../train/.env; results go to /data/steering_repre/<STEER_RUN>
#   STEER_HF_HOME /scratch/hf (node-local; /data/hf = the PVC's cache, slow far from UCSD)
#   STEER_GPU_KEY nvidia.com/gpu            STEER_GPU_PRODUCTS JSON list of gpu.product labels
#                                           (default: bf16-capable cards with 23G+, see k8s/job.yaml)
set -euo pipefail
cd "$(dirname "$0")"

TRAIN_ENV="${TRAIN_ENV:-../train/.env}"
PYTHON_BIN="${PYTHON_BIN:-/opt/anaconda3/envs/steering_repre/bin/python}"

load_env() {
  [ -f "${TRAIN_ENV}" ] || { echo "error: ${TRAIN_ENV} not found" >&2; exit 1; }
  set -a
  # shellcheck disable=SC1090
  . "${TRAIN_ENV}"
  set +a
  : "${K8S_NAMESPACE:?set K8S_NAMESPACE in ${TRAIN_ENV}}"
  : "${IMAGE:?set IMAGE in ${TRAIN_ENV}}"
  STEER_IMAGE="${STEER_IMAGE:-${IMAGE%/*}/steering-repre:latest}"
  STEER_JOB="${STEER_JOB:-steering-repre}"
  STEER_MODEL="${STEER_MODEL:-Qwen/Qwen3-8B}"
  STEER_RUN="${STEER_RUN:-qwen3-8b_plain_last}"
  STEER_ARGS="${STEER_ARGS:-}"
  STEER_PVC="${STEER_PVC:-${PVC_NAME:-qwen-sft-data-2}}"
  STEER_GPU_KEY="${STEER_GPU_KEY:-nvidia.com/gpu}"
  STEER_HF_HOME="${STEER_HF_HOME:-/scratch/hf}"
  STEER_GPU_PRODUCTS="${STEER_GPU_PRODUCTS:-[\"NVIDIA-L40\",\"NVIDIA-L40S\",\"NVIDIA-A10\",\"NVIDIA-GeForce-RTX-3090\",\"NVIDIA-GeForce-RTX-4090\",\"NVIDIA-L4\",\"NVIDIA-RTX-A5000\",\"NVIDIA-RTX-5000-Ada-Generation\"]}"
  REGISTRY="${STEER_IMAGE%%/*}"
  REGISTRY_USER="${NRP_REGISTRY_USER:-$(echo "${STEER_IMAGE}" | cut -d/ -f2)}"
  KUBECTL=(kubectl --namespace "${K8S_NAMESPACE}")
}

log() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }

render() {  # substitute ${VAR} placeholders of a manifest
  sed -e "s|\${IMAGE}|${STEER_IMAGE}|g" -e "s|\${JOB_NAME}|${STEER_JOB}|g" \
      -e "s|\${MODEL}|${STEER_MODEL}|g" -e "s|\${RUN_NAME}|${STEER_RUN}|g" \
      -e "s|\${EXTRA_ARGS}|${STEER_ARGS}|g" -e "s|\${PVC_NAME}|${STEER_PVC}|g" \
      -e "s|\${HF_HOME}|${STEER_HF_HOME}|g" -e "s|\${GPU_KEY}|${STEER_GPU_KEY}|g" -e "s|\${GPU_PRODUCTS}|${STEER_GPU_PRODUCTS}|g" "$1"
}

step_local() {
  "${PYTHON_BIN}" -m steer_verify all "$@"
}

step_image() {
  : "${NRP_REGISTRY_TOKEN:?set NRP_REGISTRY_TOKEN in ${TRAIN_ENV}}"
  log "docker login ${REGISTRY} as ${REGISTRY_USER}"
  printf '%s' "${NRP_REGISTRY_TOKEN}" |
    docker login "${REGISTRY}" --username "${REGISTRY_USER}" --password-stdin
  log "Building ${STEER_IMAGE}"
  docker build --platform linux/amd64 -t "${STEER_IMAGE}" .
  log "Pushing ${STEER_IMAGE}"
  docker push "${STEER_IMAGE}"
}

step_secrets() {
  : "${NRP_REGISTRY_TOKEN:?set NRP_REGISTRY_TOKEN in ${TRAIN_ENV}}"
  log "Refreshing Secret steering-repre-registry (image pull)"
  "${KUBECTL[@]}" delete secret steering-repre-registry --ignore-not-found
  "${KUBECTL[@]}" create secret docker-registry steering-repre-registry \
    --docker-server="${REGISTRY}" --docker-username="${REGISTRY_USER}" \
    --docker-password="${NRP_REGISTRY_TOKEN}"
  log "Refreshing Secret steering-repre-env (HF_TOKEN)"
  "${KUBECTL[@]}" delete secret steering-repre-env --ignore-not-found
  "${KUBECTL[@]}" create secret generic steering-repre-env \
    --from-literal=HF_TOKEN="${HF_TOKEN:-}"
}

step_submit() {
  log "Submitting Job ${STEER_JOB}: model ${STEER_MODEL}, run ${STEER_RUN}, PVC ${STEER_PVC}, GPU ${STEER_GPU_KEY} ${STEER_GPU_PRODUCTS}"
  "${KUBECTL[@]}" delete job "${STEER_JOB}" --ignore-not-found
  render k8s/job.yaml | "${KUBECTL[@]}" apply -f -
}

job_pod() {
  "${KUBECTL[@]}" get pods -l "job-name=${STEER_JOB}" \
    -o jsonpath='{.items[-1:].metadata.name}' 2>/dev/null || true
}

step_logs() {
  log "Waiting for the ${STEER_JOB} pod"
  local pod="" phase="" last="" msg reason
  for i in $(seq 1 240); do
    pod="$(job_pod)"
    if [ -n "${pod}" ]; then
      phase="$("${KUBECTL[@]}" get pod "${pod}" -o jsonpath='{.status.phase}' 2>/dev/null || true)"
      case "${phase}" in Running | Succeeded | Failed) break ;; esac
      reason="$("${KUBECTL[@]}" get pod "${pod}" \
        -o jsonpath='{.status.conditions[?(@.type=="PodScheduled")].message}' 2>/dev/null || true)"
      msg="${phase}: $(printf '%s' "${reason:-${phase}}" | cut -c1-150)"
      if [ "${msg}" != "${last}" ]; then printf '\n  [%3ds] %s\n' "$((i * 5))" "${msg}"; last="${msg}"
      else printf '.'; fi
    fi
    sleep 5
  done
  echo
  [ -n "${pod}" ] || { echo "no pod; see ./run.sh status" >&2; exit 1; }
  if [ "${phase}" = "Pending" ]; then
    "${KUBECTL[@]}" describe pod "${pod}" | sed -n '/Events:/,$p' >&2
    exit 1
  fi
  "${KUBECTL[@]}" logs -f "${pod}"
}

step_status() {
  "${KUBECTL[@]}" get job "${STEER_JOB}" || true
  "${KUBECTL[@]}" get pods -l "job-name=${STEER_JOB}" -o wide || true
  "${KUBECTL[@]}" get events --sort-by=.lastTimestamp | grep -E "${STEER_JOB}|steering-repre" | tail -15 || true
}

step_fetch() {
  local active
  active="$("${KUBECTL[@]}" get job "${STEER_JOB}" -o jsonpath='{.status.active}' 2>/dev/null || true)"
  if [ -n "${active}" ] && [ "${active}" != "0" ]; then
    echo "Job ${STEER_JOB} is still running; the RWO PVC cannot be mounted twice. Fetch later." >&2
    exit 1
  fi
  log "Starting steering-repre-fetch on PVC ${STEER_PVC}"
  "${KUBECTL[@]}" delete pod steering-repre-fetch --ignore-not-found
  render k8s/fetch-shell.yaml | "${KUBECTL[@]}" apply -f -
  trap '"${KUBECTL[@]}" delete pod steering-repre-fetch --ignore-not-found --wait=false' EXIT
  "${KUBECTL[@]}" wait --for=condition=Ready pod/steering-repre-fetch --timeout=600s
  local dest="runs/${STEER_RUN}/results"
  mkdir -p "${dest}"
  log "Copying /data/steering_repre/${STEER_RUN} -> ${dest}"
  "${KUBECTL[@]}" cp "steering-repre-fetch:/data/steering_repre/${STEER_RUN}" "${dest}"
  ls -la "${dest}"
}

step_clean() {
  log "Deleting Job ${STEER_JOB}"
  "${KUBECTL[@]}" delete job "${STEER_JOB}" --ignore-not-found
}

stage="${1:-}"
shift || true
case "${stage}" in
  local) step_local "$@" ;;
  image) load_env; step_image ;;
  secrets) load_env; step_secrets ;;
  submit) load_env; step_submit ;;
  logs) load_env; step_logs ;;
  status) load_env; step_status ;;
  fetch) load_env; step_fetch ;;
  clean) load_env; step_clean ;;
  render) load_env; render k8s/job.yaml ;;
  cluster) load_env; step_image; step_secrets; step_submit; step_logs ;;
  *) sed -n '2,20p' "$0"; exit 1 ;;
esac
