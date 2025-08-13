FROM python:3.10

WORKDIR /app

COPY . /app

ENV NLTK_DATA=/app/nltk_data
RUN pip install --upgrade pip
RUN pip install -r requirements.txt
RUN python -m nltk.downloader -d /app/nltk_data \
    punkt stopwords wordnet words \
    averaged_perceptron_tagger averaged_perceptron_tagger_eng \
    omw-1.4 maxent_ne_chunker



CMD ["python", "phenoBert-zy/phenobert/utils/gui.py"]
