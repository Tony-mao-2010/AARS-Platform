FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . /app
RUN mkdir -p /data
EXPOSE 8765
CMD ["sh", "-c", "python run_api.py --db \"${AARS_DB:-/data/mil3_market.sqlite}\" --host \"${AARS_HOST:-127.0.0.1}\" --port \"${AARS_PORT:-8765}\""]
