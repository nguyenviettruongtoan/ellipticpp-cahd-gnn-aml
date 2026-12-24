FROM python:3.11-slim
WORKDIR /aml
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl && rm -rf /var/lib/apt/lists/*
COPY requirements.txt install.sh ./
RUN ./install.sh
COPY . .
CMD ["python","-m","pytest","-q"]
