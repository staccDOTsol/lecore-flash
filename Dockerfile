# lecore deepseek-v4-flash — full stack (vLLM + gateway + HRR) in one image.
# The 156GB model is NOT baked in; it is served from $MODEL_PATH (a network
# volume mounted at runtime). Boot: start.sh → vLLM (8001) + HRR (7090) + gateway (8000).
FROM vllm/vllm-openai:v0.25.0

# Everything lives at the repo root now. The old runpod/ subtree kept a second
# copy of app.py that drifted from the root one — the image shipped a gateway
# missing GATEWAY_API_KEYS and the X-Client-Authorization fallback while the
# root copy had both. One copy, one source of truth.
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY hrr-context ./hrr-context
COPY start-runpod.sh ./start.sh
RUN chmod +x start.sh

EXPOSE 8000
# The vllm/vllm-openai base sets ENTRYPOINT ["vllm", "serve"], so a bare CMD is
# appended as ARGUMENTS to it — the container ran `vllm serve /app/start.sh`
# and died with "config file at '/app/start.sh' is not a valid JSON file".
# Clearing the entrypoint is what makes start.sh actually run.
ENTRYPOINT []
CMD ["/app/start.sh"]
