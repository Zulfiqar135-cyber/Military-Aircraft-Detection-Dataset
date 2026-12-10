FROM python:3.12-slim

WORKDIR /app

ENV AIRCRAFT_IMAGES_DIR=/app/images
ENV AIRCRAFT_MODEL_PATH=/app/models/aircraft.pt

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY Military.py labels_with_split.csv ./
COPY .streamlit ./.streamlit

EXPOSE 8501

CMD ["streamlit", "run", "Military.py", "--server.address=0.0.0.0", "--server.port=8501"]
