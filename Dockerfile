FROM python:3.12-slim

# XGBoost needs this system library, which the slim image leaves out.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install packages before copying code, so code changes don't reinstall them.
COPY requirements/api.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY model/ model/

# Don't run the service as root.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
