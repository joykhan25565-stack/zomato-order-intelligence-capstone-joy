FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY models/ ./models/
COPY data/restaurants.csv ./data/restaurants.csv
COPY data/customers.csv ./data/customers.csv
COPY data/train_imputed.csv ./data/train_imputed.csv

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]