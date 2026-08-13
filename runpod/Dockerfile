# lecore deepseek-v4-flash — full stack (vLLM + gateway + HRR) in one image.
# The 156GB model is NOT baked in; it is served from $MODEL_PATH (a network
# volume mounted at runtime). Boot: start.sh → vLLM (8001) + HRR (7090) + gateway (8000).
FROM vllm/vllm-openai:v0.25.0

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY hrr-context ./hrr-context
COPY start.sh ./start.sh
RUN chmod +x start.sh

EXPOSE 8000
CMD ["/app/start.sh"]
