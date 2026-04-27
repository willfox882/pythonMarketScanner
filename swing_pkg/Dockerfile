FROM python:3.11-slim

WORKDIR /app
COPY swing_pkg/ /app/swing_pkg/
COPY swing_scanner.py /app/swing_scanner.py

RUN pip install --no-cache-dir -r /app/swing_pkg/requirements.txt

ENV PYTHONUNBUFFERED=1
CMD ["python", "/app/swing_scanner.py"]
