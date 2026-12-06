# Same base as ../train, so its layers are already local and already in the registry
# (the push mounts them from the context-comp-sft repository instead of uploading them).
FROM pytorch/pytorch:2.9.1-cuda12.6-cudnn9-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /workspace

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# The label files (~110MB) are baked into the image; the SFT jsonl copy is not needed.
COPY dataset/corrected_sft_v9/ dataset/corrected_sft_v9/
COPY steer_verify/ steer_verify/

CMD ["python", "-m", "steer_verify", "all"]
