FROM python:3.10-slim

WORKDIR /app

# Install minimal system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy project source
COPY . .

# Create runtime directories
RUN mkdir -p data/raw data/processed models artifacts

# Default port 7860 works natively with Hugging Face Spaces (and can be overridden by $PORT)
EXPOSE 7860

CMD ["sh", "-c", "streamlit run dashboard/app.py --server.port=${PORT:-7860} --server.address=0.0.0.0 --server.headless=true"]
