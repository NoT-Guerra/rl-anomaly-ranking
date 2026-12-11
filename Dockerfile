FROM python:3.12-slim

WORKDIR /app

# CPU-only PyTorch keeps the image small
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Without a CSV in data/, generate a synthetic dataset at build time
RUN if [ ! -f data/uber.csv ]; then python scripts/generate_synthetic_data.py --out data/uber.csv; fi

ENV HOST=0.0.0.0 PORT=5000
EXPOSE 5000
CMD ["python", "app.py"]
