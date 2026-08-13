# lecore deepseek-v4-flash — full stack (vLLM + gateway + HRR) in one image.
# The 156GB model is NOT baked in; it is served from $MODEL_PATH (a network
# volume mounted at runtime). Boot: start.sh → vLLM (8001) + HRR (7090) + gateway (8000).
FROM vllm/vllm-openai:v0.25.0

# Paths are relative to the REPO ROOT: RunPod's GitHub builder uses the repo
# root as build context regardless of where the Dockerfile lives. Bare
# "COPY app.py" silently picked up the root copy and then died on start.sh,
# which only exists under runpod/.
WORKDIR /app
COPY runpod/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY runpod/app.py .
COPY runpod/hrr-context ./hrr-context
COPY runpod/start.sh ./start.sh
RUN chmod +x start.sh

EXPOSE 8000
# The vllm/vllm-openai base sets ENTRYPOINT ["vllm", "serve"], so a bare CMD is
# appended as ARGUMENTS to it — the container ran `vllm serve /app/start.sh`
# and died with "config file at '/app/start.sh' is not a valid JSON file".
# Clearing the entrypoint is what makes start.sh actually run.
ENTRYPOINT []
CMD ["/app/start.sh"]
