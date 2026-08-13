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
COPY vendor/lecore /app/lecore
COPY start-runpod.sh ./start.sh
ENV LECORE_PATH=/app/lecore
ENV PYTHONPATH=/app/lecore
RUN chmod +x start.sh

EXPOSE 8000
# The base sets ENTRYPOINT ["vllm","serve"] (confirmed from its image config),
# so a bare CMD became an ARGUMENT: the container ran `vllm serve /app/start.sh`
# and died parsing a shell script as config.json.
#
# ENTRYPOINT [] + CMD did not fix it either — the container then exited in ~17s
# with NO container-log output at all, which is what you get when the runtime
# supplies its own (empty) command override and the entrypoint is empty: there
# is nothing left to execute.
#
# Putting the script in ENTRYPOINT survives a CMD override, and invoking it via
# bash explicitly removes any dependence on the exec bit or the shebang.
ENTRYPOINT ["/bin/bash", "/app/start.sh"]
CMD []
